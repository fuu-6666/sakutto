import { loadWllamaRuntime } from '@sakutto/runtime-wllama/runtime';
import type { BackendSelection } from '@sakutto/core/engine/in-browser/backend';
import { StartupHistory } from './startup-history';
import { lastWebGpuAdapterInfo } from '@/shared/capabilities';
import { webGpuDebugProfile, type GpuDiagnostic } from '@/shared/gpu-diagnostic';
import { createWllama } from '../wllama';

export type { CompletionRequest, CompletionResult, LlamaRuntime } from '@sakutto/core';
export { forwardCompletionToken } from '@sakutto/core/runtime';
export {
  clearCachedWebGpuProbe,
  CompletionGate,
  gpuEvidence,
  isRuntimeDead,
  lastWebGpuLoadLog,
  loadModelWithTimeout,
  WEBGPU_LOAD_MAX_MS,
  WEBGPU_LOAD_TIMEOUT_MS,
  WEBGPU_PROBE_CACHE_TTL_MS,
} from '@sakutto/runtime-wllama/runtime';

export function webGpuAdapterFingerprint(sessionGpu?: GpuDiagnostic | null): string {
  const diagnostic =
    lastWebGpuAdapterInfo()?.diagnostic ??
    (sessionGpu?.vendor === 'nvidia' || sessionGpu?.vendor === 'apple' ? sessionGpu : null);
  if (!diagnostic) return '';
  const identity = [
    diagnostic.vendor,
    diagnostic.architecture,
    diagnostic.device,
    diagnostic.description,
  ]
    .filter((part): part is string => typeof part === 'string' && part.length > 0)
    .join('|');
  // The generic control and specialized kernels must each pass their own warm-up.
  if (diagnostic.vendor !== 'nvidia' && diagnostic.vendor !== 'apple') return identity;
  const mode = webGpuDebugProfile() === `${diagnostic.vendor}-wave32-off` ? 'control' : 'auto';
  return `${identity}|wave32-v1:${mode}:${diagnostic.subgroupMinSize}:${diagnostic.subgroupMaxSize}`;
}

export async function createWllamaRuntime(
  file: Blob,
  selection: BackendSelection,
  separateStartup = false,
  sessionGpu?: GpuDiagnostic,
) {
  const history = separateStartup ? new StartupHistory() : undefined;
  const runtime = await loadWllamaRuntime(
    file,
    selection,
    history ? async (config) => history.wrap(await createWllama(config)) : createWllama,
    { adapterKey: selection.backend === 'webgpu' ? webGpuAdapterFingerprint(sessionGpu) : '' },
  );
  history?.attach(runtime);
  return runtime;
}
