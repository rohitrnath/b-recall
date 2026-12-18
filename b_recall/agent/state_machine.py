"""Agent finite-state machine and confirmation binding (pending actions with 10 s expiry)."""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class State(str, Enum):
    IDLE = "IDLE"
    PROCESSING = "PROCESSING"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    RESPONDING = "RESPONDING"


class SimClock:
    """Deterministic clock for headless demos/tests (clearly a simulation)."""

    def __init__(self, start: float):
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


_ids = itertools.count(1)


@dataclass
class PendingAction:
    action: str
    payload: dict
    commit: Callable[[], str]
    created_at: float
    timeout_s: float
    on_reject: str = "Okay, I won't save that."
    id: int = field(default_factory=lambda: next(_ids))

    def expired(self, now: float) -> bool:
        return now - self.created_at > self.timeout_s


class AgentStateMachine:
    def __init__(self, clock: Callable[[], float] = time.time, timeout_s: float = 10.0, db=None):
        self.clock, self.timeout_s, self.db = clock, timeout_s, db
        self.state = State.IDLE
        self.pending: PendingAction | None = None
        self.history: list[tuple[float, str, str]] = []

    def _to(self, s: State, why: str = ""):
        self.history.append((self.clock(), self.state.value + "->" + s.value, why))
        self.state = s

    def _log(self, p: PendingAction, outcome: str):
        if self.db is not None:
            self.db.log_confirmation(p.action, p.payload, outcome, p.created_at)

    def begin_command(self, is_confirmation: bool) -> str | None:
        """A new (non-confirmation) command cancels any pending action."""
        note = None
        if self.pending and not is_confirmation:
            self._log(self.pending, "cancelled_by_new_command")
            note = f"cancelled pending {self.pending.action}"
            self.pending = None
        self._to(State.PROCESSING, "command")
        return note

    def set_pending(self, action: str, payload: dict, commit: Callable[[], str], on_reject: str | None = None):
        if self.pending:
            self._log(self.pending, "superseded")
        self.pending = PendingAction(action, payload, commit, self.clock(), self.timeout_s,
                                     on_reject or "Okay, I won't change anything.")
        self._to(State.AWAITING_CONFIRMATION, action)

    def prompt_finished(self):
        """Start the live confirmation period after output has drained."""
        if self.pending and self.state == State.AWAITING_CONFIRMATION:
            self.pending.created_at = self.clock()

    def resolve(self, confirmed: bool) -> tuple[str, str]:
        """Returns (outcome, response). Memory is modified ONLY on an unexpired confirmation."""
        p = self.pending
        self.pending = None
        if p is None:
            self._to(State.IDLE, "nothing pending")
            return "no_pending", "There's nothing to confirm right now."
        if p.expired(self.clock()):
            self._log(p, "expired")
            self._to(State.IDLE, "expired")
            return "expired", "That request timed out, so I didn't change anything. Please ask again."
        if not confirmed:
            self._log(p, "rejected")
            self._to(State.IDLE, "rejected")
            return "rejected", p.on_reject
        try:
            msg = p.commit()
        except Exception as e:  # transactional writes roll back
            self._log(p, f"failed:{e!r}")
            self._to(State.IDLE, "commit failed")
            return "failed", "Sorry, I couldn't save that."
        self._log(p, "confirmed")
        self._to(State.IDLE, "confirmed")
        return "confirmed", msg

    def finish(self):
        if self.state != State.AWAITING_CONFIRMATION:
            self._to(State.IDLE, "done")

    def snapshot(self) -> dict[str, Any]:
        return {"state": self.state.value, "pending": self.pending.action if self.pending else None}
