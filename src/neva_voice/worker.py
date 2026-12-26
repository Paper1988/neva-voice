import logging
from collections.abc import Callable
from pathlib import Path
from threading import Event, Thread
from typing import Protocol

from .task_queue import TaskQueue

logger = logging.getLogger(__name__)


class SpeechEngine(Protocol):
    def generate(
        self,
        text: str,
        output: Path,
        instruct: str | None = None,
    ) -> Path: ...


class InferenceWorker:
    def __init__(
        self,
        engine_factory: Callable[[], SpeechEngine],
        queue: TaskQueue,
    ) -> None:
        self._engine_factory = engine_factory
        self._queue = queue

        self._ready = Event()
        self._startup_error: BaseException | None = None

        self._thread = Thread(
            target=self._run,
            name="neva-inference",
            daemon=False,
        )

    def start(self, *, wait: bool = True) -> None:
        self._thread.start()
        if not wait:
            return
        self._ready.wait()

        if self._startup_error is not None:
            self._thread.join()

            raise RuntimeError(
                "Inference worker initialization failed."
            ) from self._startup_error

    def stop(self) -> None:
        self._queue.close()
        self._thread.join()

    @property
    def initialization_finished(self) -> bool:
        return self._ready.is_set()

    @property
    def startup_error(self) -> BaseException | None:
        return self._startup_error if self.initialization_finished else None

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def _run(self) -> None:
        try:
            engine = self._engine_factory()

        except BaseException as exc:
            logger.exception("Inference engine initialization failed.")

            self._startup_error = exc
            self._queue.close()

            return

        finally:
            self._ready.set()

        while True:
            task = self._queue.take()

            if task is None:
                return

            try:
                engine.generate(
                    text=task["text"],
                    output=Path(task["output"]),
                    instruct=task["instruct"],
                )

            except Exception as exc:
                logger.exception(
                    "Inference task %s failed.",
                    task["id"],
                )

                self._queue.fail(
                    task["id"],
                    str(exc),
                )

            else:
                self._queue.complete(task["id"])
