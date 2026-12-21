// Inject a pause around the actual Judge subprocess without changing the Clawo spec.
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { fileURLToPath } from 'node:url';

const spawn = childProcess.spawn;
const entry = fileURLToPath(new URL('../../../goal/workflow/__main__.py', import.meta.url));
const driver = fileURLToPath(new URL('./driver.py', import.meta.url));
const interruptedCheck = process.env.MODELADAPTER_TEST_MANAGED.slice('interrupt-'.length);
childProcess.spawn = function (cmd, args, options) {
  if (args?.[2] === entry && args[3] === 'dispatch'
      && ['verify', 'accept'].includes(args[7]) && args[8] === interruptedCheck) {
    args = ['-I', '-B', driver, ...args.slice(2)];
  }
  return spawn.call(this, cmd, args, options);
};
syncBuiltinESMExports();
