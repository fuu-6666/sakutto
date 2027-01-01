import { describe, expect, it } from 'vitest';
import type { BackendSelection } from '@sakutto/core/engine/in-browser/backend';
import { DEFAULT_MODEL_ID } from '@sakutto/models/catalog';
import { useApplePageOrder } from '@/engine/in-browser/apple-order';

const selection: BackendSelection = {
  backend: 'webgpu',
  tier: 'g',
  nThreads: 1,
  nParallel: 4,
  nGpuLayers: 99999,
  nCtx: 4096,
};
const gpu = { vendor: 'apple', subgroupMinSize: 32, subgroupMaxSize: 32 };

describe('Apple page order eligibility', () => {
  it('requires the standard model and verified Apple subgroup size', () => {
    expect(useApplePageOrder(DEFAULT_MODEL_ID, selection, gpu)).toBe(true);
    expect(useApplePageOrder(undefined, selection, gpu)).toBe(false);
    expect(useApplePageOrder('plamo-3-translate-2b-q4_k_m', selection, gpu)).toBe(false);
    expect(useApplePageOrder(DEFAULT_MODEL_ID, selection, undefined)).toBe(false);
    for (const change of [
      { vendor: 'intel' },
      { subgroupMinSize: 16 },
      { subgroupMaxSize: 64 },
      { subgroupMinSize: null },
    ]) {
      expect(useApplePageOrder(DEFAULT_MODEL_ID, selection, { ...gpu, ...change })).toBe(false);
    }
  });
  it('keeps CPU, other parallelism and recovery settings untouched', () => {
    const alternatives: Partial<BackendSelection>[] = [
      { backend: 'cpu-wasm' },
      { backend: 'local-server' },
      { nThreads: 2 },
      { nGpuLayers: 0 },
      { nParallel: 1 },
      { nParallel: 16 },
    ];
    for (const alternative of alternatives) {
      expect(useApplePageOrder(DEFAULT_MODEL_ID, { ...selection, ...alternative }, gpu)).toBe(
        false,
      );
    }
  });
});
