"""Bounded, asynchronous FR5 diagnostics. Never wait for disk in the sampler."""
import json
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
import time


class RpcTiming:
    def __init__(self, folder, mode):
        self.path = Path(folder) / f'fr5_feedback_{mode}_{time.time_ns()}.jsonl'
        self.queue = Queue(maxsize=1024)
        self.done = Event()
        self.dropped = 0
        self.failures = self.peak = self.clears = self.removed = 0
        self.writer = Thread(target=self.write, daemon=True)
        self.writer.start()

    def event(self, kind, **data):
        if self.done.is_set():
            return
        try:
            self.queue.put_nowait(dict(event=kind, time_ns=time.time_ns(),
                                       dropped=self.dropped, **data))
        except Full:
            self.dropped += 1

    def sample(self, start, elapsed, durations, outcome, cleared=0, error=None):
        if outcome == 'ok':
            self.failures = 0
        else:
            self.failures += 1
            self.peak = max(self.peak, self.failures)
            self.clears += 1
            self.removed += cleared
        self.event('sample', start_ros_ns=start, total_ms=elapsed, rpc_ms=durations,
                   outcome=outcome, error=error, consecutive_failures=self.failures,
                   max_consecutive_failures=self.peak, clear_count=self.clears,
                   frames_removed=cleared, total_frames_removed=self.removed)

    def write(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('x', encoding='utf-8', buffering=1) as stream:
                print(f'FR5 피드백 기록 | {self.path}', flush=True)
                while not self.done.is_set() or not self.queue.empty():
                    try:
                        row = self.queue.get(timeout=.1)
                    except Empty:
                        continue
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        except OSError as exc:
            self.done.set()
            print(f'FR5 피드백 기록 실패 | {exc}', flush=True)

    def close(self):
        self.done.set()
        self.writer.join(timeout=1)
        if self.dropped or self.writer.is_alive():
            print(f'FR5 피드백 기록 누락 {self.dropped}건 · 대기 {self.queue.qsize()}건', flush=True)
