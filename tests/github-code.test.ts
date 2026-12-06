// @vitest-environment happy-dom
// @vitest-environment-options {"url":"https://github.com/example/repo/blob/main/priming.cfg"}
import { beforeEach, expect, it } from 'vitest';
import { listTranslatableBlocks } from '@/dom/blocks';
import { applyTranslation, paintPlain, restoreSegment } from '@/dom/render';
import { buildSegment } from '@/dom/segment';
import { PageSession, preferencesFor } from '@/dom/session';
import { createDefaultSettings } from '@/shared/settings';
import { flowLabels } from './support/page-flow';

const file = '/example/repo/blob/main/priming.cfg';

beforeEach(() => {
  history.replaceState(null, '', file);
  document.body.innerHTML = `
    <main>
      <p id="description">Repository description</p>
      <div>
        <textarea readonly>G90     ; absolute positioning</textarea>
        <div class="react-file-line" data-testid="code-cell" inert id="command">CHIP_PURGE</div>
        <div class="react-file-line" data-testid="code-cell" inert id="inline">G90     <span class="pl-c" id="inline-comment"><span class="pl-c">;</span> absolute positioning  </span></div>
        <div class="react-file-line" data-testid="code-cell" inert><span class="pl-c" id="block-comment">/** Block comment */</span></div>
        <div class="react-file-line" data-testid="code-cell" inert><span class="pl-c">#####</span></div>
      </div>
      <textarea id="draft">A new issue draft</textarea>
      <p id="other"><span class="pl-c">Regular page copy</span></p>
    </main>
  `;
});

it('collects GitHub comment spans once and keeps page prose in the normal flow', () => {
  const blocks = listTranslatableBlocks(document);
  expect(blocks.map((block) => block.id)).toEqual([
    'description',
    'inline-comment',
    'block-comment',
    'other',
  ]);
  expect(blocks.map((block) => buildSegment(block)?.source)).toEqual([
    'Repository description',
    'absolute positioning',
    'Block comment',
    '<i1>Regular page copy</i1>',
  ]);
});

it('applies the preset when the layout walker descends through a container with its own text', () => {
  const container = document.querySelector('#command')!.parentElement!;
  container.style.display = 'flex';
  container.prepend('File contents');

  const blocks = listTranslatableBlocks(document);
  expect(blocks.map((block) => block.id)).toContain('inline-comment');
  expect(blocks.map((block) => block.id)).not.toContain('command');
});

it('keeps commands, delimiters and whitespace through partial paint, final paint and restore', () => {
  const inline = document.querySelector('#inline')!;
  const block = document.querySelector('#block-comment')!;
  const inlineModel = buildSegment(document.querySelector('#inline-comment')!)!;
  const blockModel = buildSegment(block)!;
  const beforeInline = inline.innerHTML;
  const beforeBlock = block.innerHTML;
  const inlineCreated: Text[] = [];
  const blockCreated: Text[] = [];

  paintPlain(inlineModel, '絶対', inlineCreated);
  expect(inline.textContent).toBe('G90     ; 絶対  ');
  applyTranslation(inlineModel, '絶対\n位置指定', inlineCreated);
  applyTranslation(blockModel, 'ブロックコメント', blockCreated);
  expect(inline.textContent).toBe('G90     ; 絶対 位置指定  ');
  expect(block.textContent).toBe('/** ブロックコメント */');
  expect(document.querySelector('#command')?.textContent).toBe('CHIP_PURGE');
  expect(document.querySelector('textarea')?.value).toBe('G90     ; absolute positioning');
  expect(document.querySelector<HTMLTextAreaElement>('#draft')?.value).toBe('A new issue draft');

  restoreSegment(inlineModel, inlineCreated);
  restoreSegment(blockModel, blockCreated);
  expect(inline.innerHTML).toBe(beforeInline);
  expect(block.innerHTML).toBe(beforeBlock);
});

it('uses the regular page rules outside file-view URLs', () => {
  history.replaceState(null, '', '/example/repo/issues/1');
  const blocks = listTranslatableBlocks(document);
  expect(blocks.some((block) => block.id === 'command')).toBe(true);
  expect(buildSegment(document.querySelector('#inline-comment')!)?.source).toContain(';');
});

it('switches an active file between comment-only and regular page translation', async () => {
  const requests: string[] = [];
  const settings = createDefaultSettings('ja');
  const rule = { host: 'github.com', auto: 'ask' } as const;
  const preferences = preferencesFor(settings, rule, rule.host);
  const session = new PageSession(document, {
    engine: {
      async *translate(segments) {
        for (const segment of segments) {
          requests.push(segment.text);
          const final = segment.text.startsWith('<i1>') ? '<i1>翻訳結果</i1>' : '翻訳結果';
          yield { id: segment.id, final, engine: 'plamo' };
        }
      },
    },
    labels: flowLabels,
    preferences,
    scheduleFrame: (callback) => callback(),
  });

  try {
    await session.translate();
    await session.whenIdle();
    expect(requests.toSorted()).toEqual(
      [
        'Repository description',
        'absolute positioning',
        'Block comment',
        'Regular page copy',
      ].toSorted(),
    );
    expect(document.querySelector('#inline')?.textContent).toBe('G90     ; 翻訳結果  ');
    expect(document.querySelector('#command')?.textContent).toBe('CHIP_PURGE');

    requests.length = 0;
    session.setPreferences(
      preferencesFor({ ...settings, githubCodeCommentsOnly: false }, rule, rule.host),
    );
    await session.whenIdle();
    expect(requests).toContain('CHIP_PURGE');
    expect(requests.some((request) => request.includes('G90'))).toBe(true);
    expect(document.querySelector('#command')?.textContent).toBe('翻訳結果');

    requests.length = 0;
    session.setPreferences(preferences);
    await session.whenIdle();
    expect(requests).toContain('absolute positioning');
    expect(
      requests.some((request) => request.includes('G90') || request.includes('CHIP_PURGE')),
    ).toBe(false);
    expect(document.querySelector('#inline')?.textContent).toBe('G90     ; 翻訳結果  ');
    expect(document.querySelector('#command')?.textContent).toBe('CHIP_PURGE');
  } finally {
    session.dispose();
  }
});
