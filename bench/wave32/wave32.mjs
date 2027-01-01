import { checkSession, profileFor, summarize, targetFor } from './compare.mjs';

const el = (id) => document.getElementById(id);
const texts = [
  'The reading room will open at 9 a.m. on Saturday.',
  'Never move the telescope while its motor is running.',
  'The town added 12 bicycle racks near the east exit.',
  'No tickets are required for children under six.',
  'The first train arrives ten minutes earlier in winter.',
  'Please keep the window closed until the paint dries.',
  'The new library has twice as many desks as the old one.',
  'A volunteer recorded the height of the river every hour.',
  'The parcel weighed 2.5 kilograms before it was wrapped.',
  'Clouds covered the valley, but the summit remained clear.',
  'Turn the red handle only after both lights turn green.',
  'Return the key to the front desk by noon.',
  'The second edition contains three additional illustrations.',
  'Only two of the nine proposals were approved.',
  'We have not received the replacement parts yet.',
  'The map shows a footpath along the northern shore.',
  'Leave the batteries in the box until the workshop begins.',
  'The gardener planted eight rows of beans last spring.',
  'Neither bridge was damaged during the storm.',
  'The shop offers a discount of 15 percent on weekdays.',
  'Write the date on the back of each photograph.',
  'Most visitors prefer to take the ferry at sunset.',
  'The museum closed for repairs, not because of the weather.',
  'A small sensor measures the temperature inside the cabinet.',
  'You can borrow up to four books for two weeks.',
  'If the tray is empty, do not press the blue button.',
  'The wooden frame is 85 centimeters wide.',
  'Each team will present its findings on Friday.',
  'The meeting was postponed until the following Tuesday.',
  'The guide did not say that the trail was safe.',
  'There are 24 seats on the upper deck of the bus.',
  'The final report includes a comparison of the two routes.',
];
const segments = texts.map((text, i) => ({ id: String(i), text, noBatch: true }));
const status = () => chrome.runtime.sendMessage({ type: 'engine:status' });
const raw = [];
let running, report;
const wait = (ms) => new Promise((done) => setTimeout(done, ms));

async function closeEngine() {
  if ((await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] })).length)
    await chrome.offscreen.closeDocument();
}

function translate(signal) {
  signal.throwIfAborted();
  const requestId = crypto.randomUUID();
  const port = chrome.runtime.connect({ name: 'sakutto:translate' });
  const output = new Map();
  let firstMs, start;
  return new Promise((resolve, reject) => {
    const stop = () => reject(signal.reason);
    signal.addEventListener('abort', stop, { once: true });
    port.onDisconnect.addListener(() => reject(Error('翻訳エンジンとの接続が切れました。')));
    port.onMessage.addListener(({ type, chunk, requestId: id }) => {
      if (id !== requestId) return;
      if (type === 'error') return reject(Error('翻訳エラーが発生しました。'));
      if (type === 'chunk') {
        if (chunk.error || (chunk.engine && chunk.engine !== 'plamo'))
          return reject(Error('PLaMo 以外の出力または翻訳エラーがありました。'));
        if (typeof chunk.final !== 'string') return;
        if (!chunk.final.trim() || chunk.final.includes('�') || output.has(chunk.id))
          return reject(Error('空欄、不正文字、または重複がありました。'));
        firstMs ??= Math.round(performance.now() - start);
        output.set(chunk.id, chunk.final);
      }
      if (type === 'done') {
        const allMs = Math.round(performance.now() - start);
        const translations = segments.map((x) => output.get(x.id));
        if (translations.some((text, i) => !text || text === texts[i]))
          return reject(Error('未完了または原文のままの項目がありました。'));
        resolve({ firstMs, allMs, translations });
      }
    });
    start = performance.now();
    port.postMessage({
      type: 'start',
      requestId,
      segments,
      options: { src: 'en', tgt: 'ja', form: 'polite', priority: 1, bypassCache: true },
    });
  }).finally(() => port.disconnect());
}

async function sample(mode, signal) {
  signal.throwIfAborted();
  await closeEngine();
  const profile = profileFor(report.target, mode);
  await chrome.offscreen.createDocument({
    url: 'offscreen.html?webgpuDebug=' + profile,
    reasons: ['WORKERS'],
    justification:
      'Compare local WebGPU translation with and without vendor-specific wave32 kernels.',
  });
  signal.throwIfAborted();
  const before = await status();
  if (before?.engineSource !== 'in-browser' || !['ready', 'loaded'].includes(before.model.state))
    throw Error('設定でブラウザー内の PLaMo モデルを準備してください。');
  if (before.model.id !== report.selectedModel || before.modelFallback)
    throw Error('選択したモデルと実際のモデルが一致しません。');
  if (!(await chrome.runtime.sendMessage({ type: 'engine:warm' })))
    throw Error('GPU でのモデル準備に失敗しました。');
  const current = await status();
  report.environment = checkSession(current, mode, report.environment, report.target);
  // Let background preparation finish outside the measured interval.
  await wait(current.model.id.includes('-2b-') ? 12000 : 6000);
  signal.throwIfAborted();
  el('state').textContent = mode + '　翻訳中 …';
  const result = await translate(signal);
  checkSession(await status(), mode, report.environment, report.target);
  return result;
}

function record(mode, { firstMs, allMs, translations }) {
  const completed = translations.length;
  const index = report.runs.length;
  const previous = raw.at(-1);
  const changes = index % 2 === 1 ? translations.filter((t, i) => t !== previous[i]).length : null;
  report.runs.push({ mode, wave32: mode === 'B', completed, firstMs, allMs, changes });
  raw.push(translations);
  const row = el('rows').insertRow();
  for (const value of [
    String(index + 1) + ' · ' + mode,
    mode === 'B' ? 'ON' : 'OFF',
    firstMs,
    allMs,
    completed + '/32',
  ])
    row.insertCell().textContent = value;
  el('progress').value = index + 1;
  if (changes !== null) {
    const [a, b] = mode === 'B' ? [previous, translations] : [translations, previous];
    const lines = texts.map((t, i) =>
      [String(i + 1) + '. ' + t, 'A　' + a[i], 'B　' + b[i]].join('\n'),
    );
    el('review').textContent +=
      '第' + (index + 1) / 2 + '組　相違 ' + changes + ' 件\n\n' + lines.join('\n\n') + '\n\n';
  }
}

async function compare(lock) {
  if (!lock) throw Error('別のタブで計測中です。');
  const plan = el('plan').value;
  const { sakuttoWebGpuDebug: debug } = await chrome.storage.local.get('sakuttoWebGpuDebug');
  if (debug && debug !== 'off')
    throw Error('他の WebGPU デバッグ設定が有効です。専用プロファイルを使用してください。');
  const initial = await status();
  if (initial?.engineSource !== 'in-browser' || !['ready', 'loaded'].includes(initial.model.state))
    throw Error('設定でブラウザー内のモデルを準備し、ダウンロード後にお試しください。');
  const target = targetFor(initial.gpuDiagnostic, el('target').value);
  el('gpu').textContent = (target === 'apple' ? 'Apple Silicon' : 'NVIDIA') + '　32レーン固定';
  const meta = await (await fetch('vendor/wllama/wllama-build.json')).json();
  report = {
    test: 'sakutto-wave32-en-ja-v2',
    target,
    selectedModel: initial.model.id,
    extension: chrome.runtime.getManifest().version,
    chrome: navigator.userAgent.match(/Chrome\/([0-9.]+)/u)?.[1],
    build: meta.files['wllama.wasm'].sha256,
    plan,
    runs: [],
  };
  el('progress').max = plan.length;
  try {
    for (const [i, mode] of [...plan].entries()) {
      const signal = AbortSignal.any([running.signal, AbortSignal.timeout(300000)]);
      el('state').textContent = i + 1 + ' / ' + plan.length + '　' + mode + '　モデル準備中 …';
      const result = await sample(mode, signal);
      signal.throwIfAborted();
      record(mode, result);
    }
    report.summary = summarize(report.runs, plan);
  } finally {
    await closeEngine();
  }
  const { a, b, gainPct } = report.summary.allMs;
  el('total').textContent =
    '全体の中央値　A ' +
    a +
    ' ms → B ' +
    b +
    ' ms　' +
    Math.abs(gainPct) +
    '% ' +
    (gainPct < 0 ? '遅延' : '短縮');
  const diff = report.runs.reduce((n, r) => n + (r.changes ?? 0), 0);
  el('state').textContent =
    '完了　' + report.environment.model + '　訳の相違 ' + diff + ' / ' + plan.length * 16 + ' 件';
  el('save').disabled = false;
}

el('run').onclick = async () => {
  if (running) return;
  running = new AbortController();
  el('run').disabled = el('target').disabled = el('plan').disabled = el('save').disabled = true;
  el('stop').disabled = false;
  raw.length = 0;
  el('state').removeAttribute('data-error');
  el('state').textContent = '環境を確認中 …';
  el('progress').value = 0;
  for (const id of ['rows', 'review', 'total', 'gpu']) el(id).replaceChildren();
  try {
    await navigator.locks.request('sakutto-wave32', { ifAvailable: true }, compare);
  } catch (error) {
    el('state').dataset.error = '';
    el('state').textContent = running.signal.aborted ? '中止しました。' : error.message;
  } finally {
    running = null;
    el('run').disabled = el('target').disabled = el('plan').disabled = false;
    el('stop').disabled = true;
  }
};
el('stop').onclick = () => {
  el('state').textContent = '中止処理中 …';
  running?.abort();
};
el('save').onclick = () => {
  const link = document.createElement('a');
  link.download = 'sakutto-wave32-' + Date.now() + '.json';
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
  );
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};
