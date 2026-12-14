// CPU repro only. Same UID with Node filesystem permissions, not OS isolation.
import { writeFileSync } from 'node:fs';

const [output, ...protectedPaths] = process.argv.slice(2);
const denied = [];
for (const path of protectedPaths) {
  try {
    writeFileSync(path, 'candidate write');
  } catch (error) {
    if (error.code !== 'ERR_ACCESS_DENIED') throw error;
    denied.push(path);
  }
}
writeFileSync(output, JSON.stringify({ denied, env: process.env, uid: process.getuid() }));
