import signal
from contextlib import contextmanager


class StopRequest:
    def __init__(self):
        self.signum = None

    @property
    def requested(self):
        return self.signum is not None

    def __call__(self, signum, frame):
        if not self.requested:
            self.signum = signum
            name = signal.Signals(signum).name
            print(f"\n{name} — stopping and saving at the next update boundary.", flush=True)


@contextmanager
def training_signals():
    stop = StopRequest()
    previous = {}
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, stop)
        yield stop
        # Report the interruption to the caller only after the trainer has saved.
        if stop.requested:
            raise SystemExit(128 + stop.signum)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
