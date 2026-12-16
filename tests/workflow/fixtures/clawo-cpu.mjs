// CPU repro only. Preload in the actual runner. No test hooks in the production entry.
import { readFileSync, appendFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { Server } from 'node:net';

// Fail the fixture if Clawo or the runner ever reintroduces a TCP listener.
const listen = Server.prototype.listen;
Server.prototype.listen = function (address, ...args) {
  if (address !== 'runner.sock' && address?.path !== 'runner.sock') {
    throw Error('the staged Workflow may only listen on its private Unix socket');
  }
  return listen.call(this, address, ...args);
};

const pkg = process.argv[2];
const { SessionManager } = await import(pathToFileURL(join(pkg, 'dist/src/session-manager.js')));
if (!process.env.MODELADAPTER_TEST_MANAGED) await import('./crash.mjs');
for (const method of ['workflowStart', 'workflowResume']) {
  const original = SessionManager.prototype[method];
  SessionManager.prototype[method] = function (...args) {
    writeFileSync('owner.pid', String(process.pid));
    this.kernel.setExecutor('goal', draft);
    return original.apply(this, args);
  };
}

async function draft(spec, ctx) {
  const directory = process.cwd();
  const file = join(directory, 'goals.jsonl');
  appendFileSync(file, `${JSON.stringify(spec.id)}\n`);
  const scenario = process.env.MODELADAPTER_TEST_MANAGED;
  if (scenario) {
    const handoff = JSON.parse(readFileSync(join(directory, 'handoff.json')));
    if (handoff.repair_hint) {
      appendFileSync(join(directory, 'hints.jsonl'), JSON.stringify(handoff.repair_hint) + '\n');
    }
    const stage = spec.id.replace(/-goal$/, '');
    if (stage !== handoff.stage) return { ok: false, error: 'incorrect stage in trusted handoff' };
    const path = join(ctx.cwd, 'model', 'recipe.json');
    const recipe = JSON.parse(readFileSync(path));
    if (stage === 'adaptation') {
      recipe.builder = 'native';
      recipe.sampler = 'stride';
      if (ctx.record.nodes[spec.id].visits > 1 && handoff.checks.data?.status !== 'FAIL') {
        return { ok: false, error: 'missing Data FAIL in adaptation handoff' };
      }
    } else if (scenario === 'data-regression') {
      delete recipe.delta;
      if (ctx.record.nodes[spec.id].visits === 1) recipe.builder = 'fallback';
    } else if (handoff.checks.numerics?.status === 'FAIL') {
      delete recipe.delta;
    }
    writeFileSync(path, JSON.stringify(recipe));
    return { ok: true, output: 'CPU candidate draft ready' };
  }
  const plan = JSON.parse(readFileSync(join(directory, 'plan.json')));
  if (plan.pause) await new Promise(resolve => setTimeout(resolve, 1500));
  if (plan.candidate_probe && spec.id === 'adaptation-goal') {
    const [script, output, ...targets] = plan.candidate_probe;
    const probe = spawnSync(process.execPath, ['--permission', `--allow-fs-read=${script}`,
      `--allow-fs-write=${output}`, script, output, ...targets], { cwd: ctx.cwd, env: {} });
    if (probe.status !== 0) return { ok: false, error: probe.stderr.toString() };
  }
  const visits = ctx.record.nodes[spec.id].visits;
  if (visits > 1 && plan.repair_candidate) {
    // This stub is the trusted candidate binder, not the candidate process.
    const [python, driver] = plan.binder;
    const binding = spawnSync(python, ['-I', '-B', driver, 'select', directory, plan.repair_candidate]);
    if (binding.status !== 0) return { ok: false, error: binding.stderr.toString() };
  }
  return { ok: true, output: 'CPU Goal fixture completed' };
}
