import type { LlamaRuntime } from '@sakutto/core';
import {
  JobScheduler,
  type ScheduledHandle,
  type SchedulerJob,
} from '@sakutto/core/engine/queue/scheduler';
import type { Wllama } from '../wllama';

const startup = new WeakMap<LlamaRuntime, StartupHistory>();

/**
 * Keep the time needed for startup out of the first user's slot history.
 * No ID is requested. Once real work starts, all submissions use normal LRU.
 * Lifetime is that of this runtime, not that of the tab or the extension.
 */
export class StartupHistory {
  private preparing = true;

  wrap(client: Wllama): Wllama {
    const complete = client.createCompletion.bind(client);
    client.createCompletion = (params) => {
      if (!this.preparing) return complete(params);
      const initial = { ...params, sakutto_startup: true };
      return complete(initial);
    };
    return client;
  }

  attach(runtime: LlamaRuntime): void {
    startup.set(runtime, this);
  }

  started(): void {
    this.preparing = false;
  }
}

class StartupScheduler extends JobScheduler {
  private pending: StartupHistory | undefined;

  constructor(history: StartupHistory) {
    super(4, 'wave');
    this.pending = history;
  }

  override schedule(job: SchedulerJob): ScheduledHandle {
    // Wait for the job to actually start. A queued job can still be cancelled.
    if (!this.pending || (job.priority === 99 && !job.preempt)) return super.schedule(job);
    return super.schedule({
      ...job,
      run: (producing) => {
        this.pending?.started();
        this.pending = undefined;
        return job.run(producing);
      },
    });
  }
}

export function startupScheduler(runtime: LlamaRuntime): JobScheduler | undefined {
  const history = startup.get(runtime);
  return history && new StartupScheduler(history);
}
