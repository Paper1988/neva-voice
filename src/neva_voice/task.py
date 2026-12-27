from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from threading import Event
from time import monotonic, time
from uuid import uuid4


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class VoiceTask:
    text: str
    output: Path
    instruct: str | None = None

    id: str = field(
        default_factory=lambda: str(uuid4()),
        init=False,
    )

    status: TaskStatus = field(
        default=TaskStatus.PENDING,
        init=False,
    )

    created_at: float = field(
        default_factory=time,
        init=False,
    )

    started_at: float | None = field(
        default=None,
        init=False,
    )

    finished_at: float | None = field(
        default=None,
        init=False,
    )

    error: str | None = field(
        default=None,
        init=False,
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "output": str(self.output),
            "instruct": self.instruct,
            "status": self.status.value,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }


TERMINAL_STATUSES = frozenset(
    {
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
    }
)


@dataclass(slots=True)
class TerminalReceipt:
    """A task's terminal state, retained independently of task history."""

    status: TaskStatus | None = field(default=None, init=False)
    finished_at: float = field(default=0.0, init=False)
    finished: Event = field(default_factory=Event, init=False)

    def mark(self, status: TaskStatus) -> None:
        self.status = status
        self.finished_at = monotonic()
        self.finished.set()
