import { loadWllamaRuntime } from '@sakutto/runtime-wllama/runtime';
import type { BackendSelection } from '@sakutto/core/engine/in-browser/backend';
import { StartupHistory } from './startup-history';
import { lastWebGpuAdapterInfo } from '@/shared/capabilities';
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

export function webGpuAdapterFingerprint(): string {
  const diagnostic = lastWebGpuAdapterInfo()?.diagnostic;
  if (!diagnostic) return '';
  return [diagnostic.vendor, diagnostic.architecture, diagnostic.device, diagnostic.description]
    .filter((part): part is string => typeof part === 'string' && part.length > 0)
    .join('|');
}

export async function createWllamaRuntime(
  file: Blob,
  selection: BackendSelection,
  separateStartup = false,
) {
  const history = separateStartup ? new StartupHistory() : undefined;
  const runtime = await loadWllamaRuntime(
    file,
    selection,
    history ? async (config) => history.wrap(await createWllama(config)) : createWllama,
    { adapterKey: selection.backend === 'webgpu' ? webGpuAdapterFingerprint() : '' },
  );
  history?.attach(runtime);
  return runtime;
}
