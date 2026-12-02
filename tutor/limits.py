"""Protects the owner's Gemini quota when the app is public: a per-visitor and a whole-server limit.

When a limit is reached Mentora falls back to search-only answers for a while; nothing breaks."""
import time


class Budget:
    def __init__(self, per_session_hour: int = 40, daily: int = 1500, clock=time.time):
        self.per_session_hour, self.daily, self.clock = per_session_hour, daily, clock
        self._day: list = []

    @staticmethod
    def _prune(stamps: list, now: float, window: float) -> None:
        while stamps and now - stamps[0] > window:
            stamps.pop(0)

    def allow(self, session_stamps: list) -> bool:
        now = self.clock()
        self._prune(session_stamps, now, 3600)
        self._prune(self._day, now, 86400)
        return len(session_stamps) < self.per_session_hour and len(self._day) < self.daily

    def record(self, session_stamps: list) -> None:
        now = self.clock()
        session_stamps.append(now)
        self._day.append(now)
