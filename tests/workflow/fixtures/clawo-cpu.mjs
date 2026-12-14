// CPU repro only. Use Clawo's server, storage, router, and verifier unchanged.
import { readFileSync, appendFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';

const [pkg, port, fixture] = process.argv.slice(2);
const version = JSON.parse(readFileSync(join(pkg, 'package.json'))).version;
if (version !== '8.6.0') throw Error(`expected Clawo 8.6.0, got ${version}`);
const load = (file) => import(pathToFileURL(join(pkg, 'dist/src', `${file}.js`)));
const { EmbeddedServer } = await load('embedded-server');
const { SessionManager } = await load('session-manager');
const manager = new SessionManager();
manager.kernel.setExecutor('goal', async (spec, ctx) => {
  const directory = join(fixture, 'runs', ctx.runId);
  const file = join(directory, 'goals.jsonl');
  appendFileSync(file, `${JSON.stringify(spec.id)}\n`);
  const scenario = process.env.MODELADAPTER_TEST_MANAGED;
  if (scenario) {
    const handoff = JSON.parse(readFileSync(join(directory, 'handoff.json')));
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
});
const server = new EmbeddedServer(manager, Number(port), '127.0.0.1');
await server.start();
console.log(`READY Clawo ${version}`);
