import { afterEach, expect, it, vi } from 'vitest';
import {
  EMPTY_GPU_DIAGNOSTIC,
  resetWebGpuDebugProfile,
  setWebGpuDebugProfile,
} from '@/shared/gpu-diagnostic';
import { webGpuAdapterFingerprint } from '@/engine/in-browser/runtime';

const adapter = vi.hoisted(() => ({
  vendor: 'nvidia',
  architecture: 'ampere',
  subgroupMinSize: 32,
  subgroupMaxSize: 32,
  present: true,
}));
vi.mock('@/shared/capabilities', () => ({
  lastWebGpuAdapterInfo: () => (adapter.present ? { diagnostic: adapter } : null),
}));
afterEach(() => {
  resetWebGpuDebugProfile();
  adapter.vendor = 'nvidia';
  adapter.architecture = 'ampere';
  adapter.present = true;
  adapter.subgroupMinSize = 32;
});

it('separates the wave32 and control warm-up caches even for the same device', () => {
  const automatic = webGpuAdapterFingerprint();
  expect(automatic).not.toBe('nvidia|ampere');
  setWebGpuDebugProfile('nvidia-wave32-off');
  expect(webGpuAdapterFingerprint()).not.toBe(automatic);
  resetWebGpuDebugProfile();
  adapter.subgroupMinSize = 16;
  expect(webGpuAdapterFingerprint()).not.toBe(automatic);
});
it('retains the session key when the probe resets immediately before load', () => {
  const automatic = webGpuAdapterFingerprint();
  const session = { ...EMPTY_GPU_DIAGNOSTIC, ...adapter };
  adapter.present = false;
  expect(webGpuAdapterFingerprint(session)).toBe(automatic);
  setWebGpuDebugProfile('nvidia-wave32-off');
  expect(webGpuAdapterFingerprint(session)).not.toBe(automatic);
});
it('isolates Apple Silicon with no reliance on an M-series chip name', () => {
  adapter.vendor = 'apple';
  adapter.architecture = 'apple-8';
  const automatic = webGpuAdapterFingerprint();
  setWebGpuDebugProfile('nvidia-wave32-off');
  expect(webGpuAdapterFingerprint()).toBe(automatic);
  setWebGpuDebugProfile('apple-wave32-off');
  expect(webGpuAdapterFingerprint()).not.toBe(automatic);
});
it('leaves other vendors alone', () => {
  adapter.vendor = 'amd';
  adapter.architecture = 'rdna3';
  setWebGpuDebugProfile('apple-wave32-off');
  expect(webGpuAdapterFingerprint()).toBe('amd|rdna3');
});
