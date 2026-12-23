import logging
import threading
import time

log = logging.getLogger("lekiwi")


class Worker(threading.Thread):
    """Runs work() on the newest observation, skipping any it is too slow for."""

    def __init__(self, link):
        super().__init__(daemon=True)
        self.link, self.on, self.error, self.ms = link, True, None, 0.0

    def setup(self):
        pass

    def idle(self):
        pass

    def run(self):
        try:
            self.setup()
        except Exception as e:
            log.exception("%s failed to start", type(self).__name__)
            self.error = str(e)
            return
        seq = 0
        while True:
            seq, frames, odom = self.link.wait(seq)
            if not self.on:
                self.idle()
                continue
            t = time.monotonic()
            try:
                self.work(frames, odom)
                self.error = None
            except Exception as e:
                if self.error != str(e):
                    log.exception("%s failed on a frame", type(self).__name__)
                self.error = str(e)
            self.ms = 0.9 * self.ms + 0.1 * (time.monotonic() - t) * 1e3
