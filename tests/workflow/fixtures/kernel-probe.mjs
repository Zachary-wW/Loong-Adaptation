// CPU-only Clawo 8.6.0 probe. Keep the built-in Goal executor, fake the engine session.
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';

assert(process.env.WORKFLOW_CLAWO_PACKAGE, 'Set WORKFLOW_CLAWO_PACKAGE to the pinned package');
const pkg = resolve(process.env.WORKFLOW_CLAWO_PACKAGE);
assert.equal(JSON.parse(readFileSync(join(pkg, 'package.json'))).version, '8.6.0');

const command = code => ({ checks: [{ id: 'check', required: true,
  spec: { type: 'command', cmd: process.execPath, args: ['-e', code] } }] });

async function probe(SessionManager, cwd, steer) {
  const runId = steer ? 'with-steer' : 'without-steer';
  const manager = new SessionManager();
  const observer = new SessionManager();
  const threads = [];
  const objectives = [];
  const message = 'Read the updated handoff';
  manager.startSession = async config => threads.push(config.resumeSessionId);
  manager.stopSession = async () => {};
  manager.goalSession = () => Object.assign(new EventEmitter(), {
    codexThreadId: 'fixture-thread',
    async clearGoal() {},
    async setGoal({ objective }) {
      objectives.push(objective);
      if (objective.includes(message)) writeFileSync(join(cwd, runId), 'fixed');
      return { objective, status: 'complete', tokensUsed: 0, timeUsedSeconds: 0 };
    },
  });
  const check = command(`require('fs').accessSync('${runId}')`);
  const spec = {
    name: runId, maxNodeVisits: 3, contract: check,
    nodes: [
      { id: 'draft', kind: 'goal', engine: 'codex', objective: 'Prepare a draft', next: 'gate' },
      { id: 'gate', kind: 'verifier', contract: check, onFailure: 'continue', next: 'route' },
      { id: 'route', kind: 'router', routes: [
        { when: { type: 'node_succeeded', node: 'gate' }, to: 'final' },
      ], default: 'repair' },
      { id: 'repair', kind: 'verifier', contract: command('process.exit(0)'), next: 'draft' },
      { id: 'final', kind: 'verifier', contract: 'run' },
    ],
  };
  let queued = false;
  let observerQueued;
  const unsubscribe = manager.onWorkflowEvent(({ event }) => {
    if (steer && event.type === 'node_state' && event.node === 'repair' && event.state === 'running') {
      queueMicrotask(() => {
        observerQueued = observer.workflowSteer(runId, message).steered;
        queued = manager.workflowSteer(runId, message).steered;
      });
    }
  });
  try {
    await manager.workflowStart(spec, { cwd, runId });
    const deadline = Date.now() + 10000;
    let run;
    do {
      await delay(25);
      run = manager.workflowStatus(runId);
      assert(Date.now() < deadline, 'workflow did not terminate');
    } while (!['completed', 'failed', 'cancelled'].includes(run.state));
    console.log({ runId, state: run.state, visits: run.nodes.draft.visits,
      turns: objectives.length, queued, observerQueued });
    assert.equal(queued, steer);
    assert.equal(run.state, steer ? 'completed' : 'failed', run.error);
    assert.equal(run.nodes.draft.visits, steer ? 2 : spec.maxNodeVisits + 1);
    assert.equal(objectives.length, steer ? 2 : 1);
    if (steer) {
      assert.equal(observerQueued, false);
      assert.deepEqual(threads, [undefined, 'fixture-thread']);
      assert.equal(run.outcome, 'verified');
      assert.equal(run.runContractVerdict.passed, true);
      assert(manager.workflowEvidence(runId, run.runContractVerdict.evidenceId));
    } else {
      assert.match(run.nodes.draft.error, /visit limit/);
    }
  } finally {
    unsubscribe();
    await Promise.all([manager.shutdown(), observer.shutdown()]);
  }
}

const home = mkdtempSync(join(tmpdir(), 'loong-kernel-probe-'));
try {
  process.env.HOME = home;
  process.env.CLAWO_WF_DIR = join(home, 'runs');
  const { SessionManager } = await import(pathToFileURL(join(pkg, 'dist/src/session-manager.js')));
  const cwd = mkdtempSync(join(home, 'candidate-'));
  await probe(SessionManager, cwd, false);
  await probe(SessionManager, cwd, true);
} finally {
  rmSync(home, { recursive: true, force: true });
}
