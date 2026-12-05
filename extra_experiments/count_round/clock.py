"""Wall-clock limits for one Slurm allocation."""

import time

from count_round.plan import CHECKPOINT_HOURS, STOP_NEW_TRIALS_HOURS


class Clock:
    def __init__(self):
        self.start = time.time()
        self.reason = None

    def hours(self):
        return (time.time() - self.start) / 3600.0

    def request_stop(self, reason):
        self.reason = reason

    def stop_now(self):
        return self.reason is not None or self.hours() >= CHECKPOINT_HOURS

    def allow_new_trial(self):
        return self.reason is None and self.hours() < STOP_NEW_TRIALS_HOURS
