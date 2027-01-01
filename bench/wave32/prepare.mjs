// Optional developer benchmark. Leave the regular Chrome build and its manifest intact.
import { cpSync, copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';
import process from 'node:process';

const home = fileURLToPath(new URL('.', import.meta.url));
const [source, target] = process.argv.slice(2);
assert(source && target, 'Usage: node bench/wave32/prepare.mjs <Chrome build> <new folder>');
const src = resolve(source);
const out = resolve(target);
const assets = join(src, 'vendor/wllama');
const hash = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');
const meta = JSON.parse(readFileSync(join(assets, 'wllama-build.json'), 'utf8'));
const name = '0052-webgpu-turing.patch';
assert.equal(meta.patches.at(-1).file, name);
assert.equal(meta.patches.at(-1).sha256, hash(join(home, '../../scripts/wllama/patches', name)));
for (const [file, item] of Object.entries(meta.files))
  assert.equal(hash(join(assets, file)), item.sha256);
const manifest = JSON.parse(readFileSync(join(src, 'manifest.json'), 'utf8'));
assert(manifest.manifest_version === 3 && manifest.permissions.includes('offscreen'));
const content = readFileSync(join(src, 'content-scripts/content.js'), 'utf8');
assert(!content.includes('data-bench-pace'), 'Expected a real-model build');
const options = readFileSync(join(src, 'options.html'), 'utf8');
assert(options.includes('<body>') && !options.includes('wave32.html'));
mkdirSync(out);
cpSync(src, out, { recursive: true, force: false, errorOnExist: true });
for (const file of ['wave32.html', 'wave32.mjs', 'compare.mjs'])
  copyFileSync(join(home, file), join(out, file));
const link =
  '<a style="display:block;padding:12px;text-align:center;font:bold 15px system-ui;background:#124b46;color:white" href="wave32.html" target="_blank" rel="noopener">NVIDIA / Apple Silicon · Wave32 A/B ↗</a>';
writeFileSync(join(out, 'options.html'), options.replace('<body>', '<body>\n' + link));
console.log('Validation build prepared. JSPI SHA-256', meta.files['wllama.wasm'].sha256);
