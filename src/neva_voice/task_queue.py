from collections import deque
from pathlib import Path
from threading import Condition
from time import monotonic, time

from .protocol import ErrorCode, ProtocolError
from .task import TERMINAL_STATUSES, TaskStatus, TerminalReceipt, VoiceTask

DEFAULT_MAX_PENDING = 128
DEFAULT_MAX_HISTORY = 1000
DEFAULT_HISTORY_TTL = 3600


class TaskNotFoundError(KeyError):
    def __init__(self, task_id: str) -> None:
        super().__init__(task_id)
        self.task_id = task_id


class TaskQueue:
    def __init__(
        self,
        *,
        max_pending: int = DEFAULT_MAX_PENDING,
        max_history: int = DEFAULT_MAX_HISTORY,
        history_ttl: float = DEFAULT_HISTORY_TTL,
    ) -> None:
        if max_pending <= 0:
            raise ValueError("max_pending must be positive.")

        if max_history <= 0:
            raise ValueError("max_history must be positive.")

        if not 0 < history_ttl < float("inf"):
            raise ValueError("history_ttl must be positive and finite.")

        self._tasks: dict[str, VoiceTask] = {}
        self._pending: deque[str] = deque()
        self._receipts: dict[str, TerminalReceipt] = {}
        self._history: deque[tuple[str, float]] = deque()

        self._condition = Condition()
        self._closed = False

        self._max_pending = max_pending
        self._max_history = max_history
        self._history_ttl = history_ttl

        self._total = 0
        self._running = 0
        self._completed = 0
        self._failed = 0
        self._cancelled = 0

    def _prune_history(self) -> None:
        now = monotonic()

        while self._history:
            task_id, finished_at = self._history[0]

            expired = now - finished_at >= self._history_ttl

            over_capacity = len(self._history) > self._max_history

            if not expired and not over_capacity:
                break

            self._history.popleft()
            self._tasks.pop(task_id, None)

    def _get_task(self, task_id: str) -> VoiceTask:
        try:
            return self._tasks[task_id]
        except KeyError as exc:
            raise TaskNotFoundError(task_id) from exc

    def _finish(
        self,
        task: VoiceTask,
        status: TaskStatus,
        error: str | None = None,
    ) -> None:
        if task.status == TaskStatus.RUNNING:
            self._running -= 1

        task.status = status
        task.error = error
        task.finished_at = time()

        match status:
            case TaskStatus.COMPLETED:
                self._completed += 1
            case TaskStatus.FAILED:
                self._failed += 1
            case TaskStatus.CANCELLED:
                self._cancelled += 1

        receipt = self._receipts.pop(task.id, None)
        if receipt is not None:
            receipt.mark(status)

        self._history.append((task.id, monotonic()))

        self._prune_history()
        self._condition.notify_all()

    def submit(
        self,
        text: str,
        output: Path,
        instruct: str | None = None,
        *,
        receipt: TerminalReceipt | None = None,
    ) -> dict:
        if not text.strip():
            raise ValueError("Text cannot be empty.")

        output = output.expanduser().resolve()

        if output.suffix.lower() != ".wav":
            raise ValueError("Output must be a WAV file.")

        with self._condition:
            self._prune_history()

            if self._closed:
                raise ProtocolError(
                    ErrorCode.QUEUE_CLOSED,
                    "Task queue is closed.",
                )

            if len(self._pending) >= self._max_pending:
                raise ProtocolError(
                    ErrorCode.QUEUE_FULL,
                    "Task queue is full.",
                )

            task = VoiceTask(
                text=text,
                output=output,
                instruct=instruct,
            )

            self._tasks[task.id] = task
            if receipt is not None:
                self._receipts[task.id] = receipt
            self._pending.append(task.id)
            self._total += 1

            self._condition.notify_all()

            return task.to_dict()

    def get(self, task_id: str) -> dict:
        with self._condition:
            self._prune_history()
            return self._get_task(task_id).to_dict()

    def take(self) -> dict | None:
        with self._condition:
            while not self._pending:
                if self._closed:
                    return None

                self._condition.wait()

            self._prune_history()

            task_id = self._pending.popleft()
            task = self._get_task(task_id)

            task.status = TaskStatus.RUNNING
            task.started_at = time()

            self._running += 1

            return task.to_dict()

    def complete(self, task_id: str) -> None:
        with self._condition:
            task = self._get_task(task_id)

            if task.status != TaskStatus.RUNNING:
                raise RuntimeError("Task is not running.")

            self._finish(
                task,
                TaskStatus.COMPLETED,
            )

    def fail(
        self,
        task_id: str,
        error: str,
    ) -> None:
        with self._condition:
            task = self._get_task(task_id)

            if task.status != TaskStatus.RUNNING:
                raise RuntimeError("Task is not running.")

            self._finish(
                task,
                TaskStatus.FAILED,
                error,
            )

    def cancel(self, task_id: str) -> bool:
        with self._condition:
            self._prune_history()

            task = self._get_task(task_id)

            if task.status != TaskStatus.PENDING:
                return False

            self._pending.remove(task_id)

            self._finish(
                task,
                TaskStatus.CANCELLED,
            )

            return True

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def abort(self, error: str) -> None:
        """Close admission and fail all unfinished tasks after worker loss."""
        with self._condition:
            self._closed = True
            active = [
                task
                for task in self._tasks.values()
                if task.status not in TERMINAL_STATUSES
            ]
            self._pending.clear()

            # _finish may evict terminal history; take a snapshot first.
            for task in active:
                self._finish(task, TaskStatus.FAILED, error)
            self._condition.notify_all()

    def wait(
        self,
        task_id: str,
        timeout: float | None = None,
    ) -> dict:
        with self._condition:
            self._prune_history()

            task = self._get_task(task_id)

            finished = self._condition.wait_for(
                lambda: task.status in TERMINAL_STATUSES,
                timeout=timeout,
            )

            if not finished:
                raise TimeoutError(f"Task {task_id} did not finish in time.")

            return task.to_dict()

    def stats(self) -> dict:
        with self._condition:
            self._prune_history()

            return {
                "closed": self._closed,
                "total": self._total,
                "pending": len(self._pending),
                "running": self._running,
                "completed": self._completed,
                "failed": self._failed,
                "cancelled": self._cancelled,
                "retained": len(self._tasks),
                "history": len(self._history),
                "max_pending": self._max_pending,
                "max_history": self._max_history,
                "history_ttl": self._history_ttl,
            }
