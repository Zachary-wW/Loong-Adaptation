// Test-only setup and precision turns. Placement repair runs the native Clawo Goal.
import assert from 'node:assert/strict';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { Server } from 'node:net';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const load = name => import(pathToFileURL(join(process.argv[2], 'dist/src', name + '.js')));
const { SessionManager } = await load('session-manager');
const { executeGoalNode } = await load('kernel/nodes/goal');
const listen = Server.prototype.listen;
Server.prototype.listen = function (path, ...args) {
  assert.equal(path, 'runner.sock');
  return listen.call(this, path, ...args);
};

const start = SessionManager.prototype.workflowStart;
SessionManager.prototype.workflowStart = function (...args) {
  this.kernel.setExecutor('goal', async (node, ctx) => {
    const handoff = JSON.parse(readFileSync('handoff.json', 'utf8'));
    assert.equal(node.id, handoff.stage + '-goal');
    const visit = ctx.record.nodes[node.id].visits;
    appendFileSync('goal-visits.jsonl', JSON.stringify({ node: node.id, visit }) + '\n');
    if (node.id === 'precision-goal') {
      assert.equal(visit, 1);
      return { ok: true };
    }
    if (visit === 1) {
      assert.equal(handoff.target, 'unbound');
      writeFileSync(join(ctx.cwd, 'data/wrong.py'), 'class GigaBrainPolicy:\n    pass\n', { flag: 'wx' });
      return { ok: true };
    }
    assert.equal(visit, 2);
    assert.equal(handoff.placement.signal, 'misplaced_model');
    assert.equal(handoff.placement.path, 'data/wrong.py');
    assert.equal(handoff.repairs_remaining, 0);
    return executeGoalNode({
      ...node,
      objective: node.objective + '\n\n' + [
        'This is a bounded CPU smoke with a stub BASE and TARGET.',
        'Use the placement diagnostic in the read-only handoff and the frozen placement roles.',
        'Correct the reported model placement. Preserve implementation bytes and other files.',
        'Do not run training, install anything, or access the network.',
        'Complete the Codex Goal immediately after the move.',
      ].join(' '),
    }, ctx);
  });
  return start.apply(this, args);
};
