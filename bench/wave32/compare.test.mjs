import { test } from 'node:test';
import assert from 'node:assert/strict';
import { checkSession, profileFor, summarize, targetFor } from './compare.mjs';

function sample(architecture) {
  return {
    engineSource: 'in-browser',
    model: { id: 'test', state: 'loaded' },
    threads: 1,
    parallel: 16,
    backend: 'webgpu',
    plamoReady: true,
    gpuDiagnostic: {
      vendor: 'nvidia',
      architecture,
      subgroupMinSize: 32,
      subgroupMaxSize: 32,
      nvidiaWave32: true,
      appleWave32: false,
    },
  };
}
test('accepts a confirmed decision without assuming architecture names', () => {
  for (const arch of ['turing', 'ampere', 'ada', 'blackwell', null]) {
    const status = sample(arch);
    const env = checkSession(status, 'B');
    assert.throws(() => checkSession(status, 'A'));
    status.gpuDiagnostic.nvidiaWave32 = false;
    assert.deepEqual(checkSession(status, 'A', env), env);
  }
});
test('selects the real adapter and can only disable its own specialization', () => {
  const status = sample('ampere');
  assert.equal(targetFor(status.gpuDiagnostic), 'nvidia');
  assert.throws(() => targetFor(status.gpuDiagnostic, 'apple'));
  assert.equal(profileFor('nvidia', 'A'), 'nvidia-wave32-off');
  assert.equal(profileFor('nvidia', 'B'), 'off');
  assert.equal(profileFor('apple', 'A'), 'apple-wave32-off');
  assert.equal(profileFor('apple', 'B'), 'off');
  assert.throws(() => profileFor('amd', 'A'));
  for (const architecture of ['apple-8', 'apple-9', 'apple-10', null]) {
    const gpu = status.gpuDiagnostic;
    Object.assign(gpu, { vendor: 'apple', architecture, nvidiaWave32: false, appleWave32: false });
    assert.equal(targetFor(gpu), 'apple');
    const environment = checkSession(status, 'A', undefined, 'apple');
    assert.throws(() => checkSession(status, 'B', environment));
    gpu.appleWave32 = true;
    assert.deepEqual(checkSession(status, 'B', environment, 'apple'), environment);
    assert.throws(() => checkSession(status, 'B', environment, 'nvidia'));
    gpu.nvidiaWave32 = true;
    assert.throws(() => checkSession(status, 'B', environment));
    gpu.nvidiaWave32 = false;
    gpu.appleWave32 = null;
    assert.throws(() => checkSession(status, 'A', environment));
  }
});
test('rejects a changed GPU, a fallback, unknown selection or variable width', () => {
  for (const change of [
    { vendor: 'amd' },
    { vendor: 'apple' },
    { subgroupMinSize: 16 },
    { subgroupMaxSize: 64 },
    { subgroupMaxSize: null },
    { nvidiaWave32: null },
  ]) {
    const status = sample('a');
    Object.assign(status.gpuDiagnostic, change);
    assert.throws(() => checkSession(status, 'B'));
  }
  const status = sample('a');
  for (const change of [
    { backend: 'cpu-wasm' },
    { gpuFallback: true },
    { modelFallback: true },
    { engineSource: 'local-server' },
    { parallel: 4 },
  ]) {
    assert.throws(() => checkSession({ ...status, ...change }, 'B', checkSession(status, 'B')));
  }
});
test('only summarizes complete, balanced trials with the requested branch', () => {
  const rows = [...'ABBA'].map((mode, i) => ({
    mode,
    wave32: mode === 'B',
    completed: 32,
    firstMs: 10,
    allMs: [100, 80, 100, 140][i],
  }));
  assert.deepEqual(summarize(rows, 'ABBA').allMs, { a: 120, b: 90, gainPct: 25 });
  assert.throws(() => summarize(rows.slice(1), 'ABBA'));
  assert.throws(() => summarize(rows, 'ABBABAABABBA'));
  const detail = 'ABBABAABABBA';
  const all = [...detail].map((mode) => ({ ...rows[0], mode, wave32: mode === 'B' }));
  assert.equal(summarize(all, detail).allMs.gainPct, 0);
  rows[1].completed = 31;
  assert.throws(() => summarize(rows, 'ABBA'));
});
