import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { LlamaRuntime } from '@sakutto/core';
import { StartupHistory, startupScheduler } from '@/engine/in-browser/startup-history';
import type { Wllama } from '@/engine/wllama';

function model() {
  const complete = vi.fn<Wllama['createCompletion']>().mockResolvedValue(undefined);
  const original: Wllama = {
    loadModel: () => Promise.resolve(),
    isModelLoaded: () => true,
    createCompletion: complete,
    exit: () => Promise.resolve(),
  };
  const runtime: LlamaRuntime = {
    parallel: 4,
    threads: 1,
    backend: 'webgpu',
    complete: () => Promise.resolve(),
    dispose: () => Promise.resolve(),
  };
  const history = new StartupHistory();
  const client = history.wrap(original);
  expect(startupScheduler(runtime)).toBeUndefined();
  history.attach(runtime);
  const scheduler = startupScheduler(runtime);
  if (!scheduler) throw new Error('no scheduler');
  const controller = new AbortController();
  const request = {
    prompt: 'test',
    stream: true as const,
    abortSignal: controller.signal,
    cache_prompt: false,
    onData: vi.fn(),
  };
  const submit = () => client.createCompletion(request);
  const enqueue = (priority: number, preempt = false) =>
    scheduler.schedule({ priority, preempt, run: submit });
  return { complete, controller, original, submit, enqueue, request, scheduler, runtime };
}

describe('startup requests and native slot history', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });
  it('marks model checks and early cache work only and preserves request parameters', async () => {
    const m = model();
    await m.submit();
    m.enqueue(99);
    await vi.runAllTimersAsync();
    for (const [params] of m.complete.mock.calls) {
      expect(params).toEqual({ ...m.request, sakutto_startup: true });
    }
    expect(m.request).not.toHaveProperty('sakutto_startup');
    expect(m.complete).toHaveBeenCalledTimes(2);
    m.enqueue(10);
    await vi.runAllTimersAsync();
    m.enqueue(99);
    await vi.runAllTimersAsync();
    expect(m.complete).toHaveBeenCalledTimes(4);
    expect(m.complete.mock.calls[2]?.[0]).toBe(m.request);
    expect(m.complete.mock.calls[3]?.[0]).toBe(m.request);
    expect(m.complete.mock.contexts.every((x) => x === m.original)).toBe(true);
    expect(m.scheduler.concurrency).toBe(4);
  });
  it('uses native history for selection even when the priority is otherwise reserved', async () => {
    const m = model();
    m.enqueue(99, true);
    await vi.runAllTimersAsync();
    expect(m.complete.mock.calls[0]?.[0]).toBe(m.request);
  });
  it('does not count a cancelled queued task as a start', async () => {
    const m = model();
    m.enqueue(10).cancel();
    await vi.runAllTimersAsync();
    expect(m.complete).not.toHaveBeenCalled();
    await m.submit();
    expect(m.complete).toHaveBeenCalledWith({ ...m.request, sakutto_startup: true });
  });
  it('passes through native cancellation, failure and retry', async () => {
    const m = model();
    const d = Promise.withResolvers<void>();
    m.complete.mockReturnValueOnce(d.promise);
    const p = m.submit();
    expect(p).toBe(d.promise);
    m.controller.abort();
    expect(m.complete.mock.calls[0]?.[0].abortSignal?.aborted).toBe(true);
    d.reject(new Error('cancelled'));
    await expect(p).rejects.toThrow('cancelled');
    m.enqueue(30);
    await vi.runAllTimersAsync();
    expect(m.complete.mock.calls[1]?.[0]).toBe(m.request);
  });
  it('does not carry startup state into a new model instance', async () => {
    const a = model();
    a.enqueue(0, true);
    await vi.runAllTimersAsync();
    const b = model();
    await b.submit();
    expect(a.complete.mock.calls[0]?.[0]).toBe(a.request);
    expect(b.complete.mock.calls[0]?.[0]).toEqual({ ...b.request, sakutto_startup: true });
  });
});
