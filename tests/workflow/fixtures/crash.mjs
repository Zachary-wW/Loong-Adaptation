// Inject a pause around the actual Judge subprocess without changing the Clawo spec.
import childProcess from 'node:child_process';
import { readFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const spawn = childProcess.spawn;
const entry = fileURLToPath(new URL('../../../goal/workflow/__main__.py', import.meta.url));
const driver = fileURLToPath(new URL('./driver.py', import.meta.url));
childProcess.spawn = function (cmd, args, options) {
  if (args?.[2] === entry && args[3] === 'dispatch') {
    const [, , , , root, runId, , operation, check] = args;
    if (['verify', 'accept'].includes(operation)) {
      const plan = JSON.parse(readFileSync(join(root, 'runs', runId, 'plan.json')));
      if (plan.interrupt_receipt === check) {
        args = ['-I', '-B', driver, 'dispatch', ...args.slice(2)];
      }
    }
  }
  return spawn.call(this, cmd, args, options);
};
syncBuiltinESMExports();
