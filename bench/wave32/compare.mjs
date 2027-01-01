// Keep the shareable report separate from the local text review.
export function targetFor(gpu, requested = 'auto') {
  if (
    !['nvidia', 'apple'].includes(gpu?.vendor) ||
    gpu.subgroupMinSize !== 32 ||
    gpu.subgroupMaxSize !== 32
  )
    throw Error(
      '固定32レーンの NVIDIA または Apple GPU が必要です。設定の GPU 診断を確認してください。',
    );
  if (requested !== 'auto' && requested !== gpu.vendor)
    throw Error(
      '選択した対象と実際の GPU が違います。自動判定を選ぶか、対象の実機で試してください。',
    );
  return gpu.vendor;
}

export function profileFor(target, mode) {
  if (!['nvidia', 'apple'].includes(target) || !['A', 'B'].includes(mode))
    throw Error('不明な試行条件です。');
  return mode === 'A' ? target + '-wave32-off' : 'off';
}

export function checkSession(status, mode, reference, requested = 'auto') {
  if (
    !status ||
    status.engineSource !== 'in-browser' ||
    !status.plamoReady ||
    status.modelFallback ||
    status.model.state !== 'loaded'
  )
    throw Error('ブラウザー内の選択モデルを読み込めません。設定を確認してください。');
  const gpu = status.gpuDiagnostic;
  if (status.backend !== 'webgpu' || status.gpuFallback)
    throw Error('WebGPU が使われていません。設定の GPU 診断を確認してください。');
  const vendor = targetFor(gpu, requested);
  const [active, other] =
    vendor === 'apple' ? [gpu.appleWave32, gpu.nvidiaWave32] : [gpu.nvidiaWave32, gpu.appleWave32];
  if (active !== (mode === 'B') || other !== false)
    throw Error(
      'WASM の Wave32 判定が試行条件と一致しません。検証版の再読み込みと GPU 診断を確認してください。',
    );
  const info = {
    model: status.model.id,
    backend: status.backend,
    threads: status.threads,
    parallel: status.parallel,
    vendor: gpu.vendor,
    architecture: gpu.architecture,
    min: gpu.subgroupMinSize,
    max: gpu.subgroupMaxSize,
  };
  if (reference && JSON.stringify(info) !== JSON.stringify(reference))
    throw Error('試行中にモデル、GPU、または並列条件が変化しました。');
  return info;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  return (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.floor(sorted.length / 2)]) / 2;
}

export function summarize(runs, plan) {
  if (
    !['ABBA', 'ABBABAABABBA'].includes(plan) ||
    runs.map((x) => x.mode).join('') !== plan ||
    runs.some(
      (x) =>
        x.completed !== 32 ||
        x.wave32 !== (x.mode === 'B') ||
        !(x.firstMs > 0 && x.allMs >= x.firstMs && Number.isFinite(x.allMs)),
    )
  )
    throw Error('有効な試行が揃いませんでした。');
  const metric = (name) => {
    const time = (mode) => median(runs.filter((r) => r.mode === mode).map((r) => r[name]));
    const a = time('A'),
      b = time('B');
    return { a, b, gainPct: Number((100 * (1 - b / a)).toFixed(2)) };
  };
  return { firstMs: metric('firstMs'), allMs: metric('allMs') };
}
