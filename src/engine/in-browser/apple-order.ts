import type { BackendSelection } from '@sakutto/core/engine/in-browser/backend';
import { DEFAULT_MODEL_ID, type ModelId } from '@sakutto/models/catalog';
import type { GpuDiagnostic } from '@/shared/gpu-diagnostic';

/** Restrict this experiment to the measured model and four-slot Apple WebGPU path. */
export function useApplePageOrder(
  id: ModelId | undefined,
  selection: BackendSelection,
  gpu: Pick<GpuDiagnostic, 'vendor' | 'subgroupMinSize' | 'subgroupMaxSize'> | undefined,
): boolean {
  return (
    id === DEFAULT_MODEL_ID &&
    selection.backend === 'webgpu' &&
    selection.nThreads === 1 &&
    selection.nParallel === 4 &&
    selection.nGpuLayers > 0 &&
    gpu?.vendor === 'apple' &&
    gpu.subgroupMinSize === 32 &&
    gpu.subgroupMaxSize === 32
  );
}
