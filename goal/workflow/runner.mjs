// One Clawo owner per run. Only the inherited channel can start or resume it.
import { once } from 'node:events';
import { createServer, Socket } from 'node:net';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';

const [pkg, runId, fd] = process.argv.slice(2);
const load = name => import(pathToFileURL(join(pkg, 'dist/src', name + '.js')));
const control = new Socket({ fd: Number(fd), readable: true, writable: true, allowHalfOpen: true });
const terminal = new Set(['completed', 'failed', 'cancelled']);
const limit = 16 * 1024 * 1024;
process.umask(0o077);
process.env.CLAWO_WF_DIR = join(process.cwd(), 'clawo');

async function receive(socket) {
  const parts = [];
  let size = 0;
  socket.setTimeout(10000, () => socket.destroy(new Error('Clawo request timed out')));
  socket.on('data', chunk => {
    size += chunk.length;
    if (size > limit) return socket.destroy(new Error('oversize Clawo request'));
    parts.push(chunk);
  });
  await once(socket, 'end');
  socket.setTimeout(0);
  const request = JSON.parse(Buffer.concat(parts));
  if (request.runId !== runId) throw Error('wrong run ID');
  return request;
}

function reply(socket, result) {
  socket.end(JSON.stringify({ runId, ...result }));
}

async function main() {
  if (process.versions.node.split('.')[0] !== '22') throw Error('requires Node.js 22');
  const request = await receive(control);
  const { loadRun, readEvents, runIsDetached, runDir } = await load('kernel/store');
  const { readEvidence } = await load('verify/evidence');
  let manager;
  function query({ op, evidenceId, text }) {
    if (op === 'state') {
      const run = manager ? manager.workflowStatus(runId) : loadRun(runId);
      if (!run) throw Error('Clawo run not found');
      return { run, detached: runIsDetached(run) };
    }
    if (op === 'evidence' && typeof evidenceId === 'string' && /^[A-Za-z0-9_-][A-Za-z0-9._-]*$/.test(evidenceId)) {
      const evidence = readEvidence(runDir(runId), evidenceId);
      if (!evidence) throw Error('missing Clawo evidence');
      return { evidence };
    }
    if (manager && op === 'steer' && typeof text === 'string' && text.trim()) {
      // Handoffs name their stage and evidence in the text. Clawo can replay a
      // committed event after an owner restart or a lost socket reply.
      const committed = () => readEvents(runId).some(event => event.type === 'steer' && event.text === text);
      if (committed()) return { steered: true };
      manager.workflowSteer(runId, text);
      return { steered: committed() };
    }
    if (manager && op === 'cancel') return manager.workflowCancel(runId);
    throw Error('unsupported Clawo operation');
  }

  if (['state', 'evidence'].includes(request.op)) {
    reply(control, query(request));
    return;
  }
  const { SessionManager } = await load('session-manager');
  manager = new SessionManager();
  const server = createServer({ allowHalfOpen: true }, async socket => {
    socket.on('error', () => socket.destroy());
    try {
      reply(socket, query(await receive(socket)));
    } catch (error) {
      reply(socket, { error: error.message });
    }
  });
  let stopping;
  function stop() {
    stopping ??= manager.shutdown();
    return stopping;
  }
  try {
    if (request.op === 'cancel') {
      if (!query({ op: 'state' }).detached) throw Error('live owner unavailable');
      reply(control, query(request));
      return;
    }
    if (!['start', 'resume'].includes(request.op)) throw Error('invalid launch operation');
    if (request.op === 'resume' && !query({ op: 'state' }).detached) throw Error('run is not detached');
    // Relative to the protected run directory, including when its absolute path is long.
    server.listen('runner.sock');
    await once(server, 'listening');
    const run = request.op === 'start'
      ? await manager.workflowStart(request.spec, { cwd: request.cwd, runId })
      : await manager.workflowResume(runId);
    if (run.runId !== runId || run.resumes?.at(-1)?.contractDrift) throw Error('Clawo binding drift');
    process.once('SIGTERM', stop);
    process.once('SIGINT', stop);
    reply(control, { state: run.state, pid: process.pid });
    while (!stopping && !terminal.has(manager.workflowStatus(runId).state)) await delay(100);
  } finally {
    if (server.listening) server.close();
    await stop();
  }
}

// Losing the start acknowledgement must not cancel an already running workflow.
control.on('error', error => console.error(error.message));
main().catch(error => {
  console.error(error);
  if (control.writable) reply(control, { error: error.message });
  process.exitCode = 1;
});
