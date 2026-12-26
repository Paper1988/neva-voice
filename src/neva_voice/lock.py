import fcntl
from pathlib import Path
from types import TracebackType
from typing import Self, TextIO


class DaemonLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._file: TextIO | None = None

    def __enter__(self) -> Self:
        self.path.parent.mkdir(
            mode=0o700,
            parents=True,
            exist_ok=True,
        )

        file = self.path.open("a+")

        try:
            fcntl.flock(
                file.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError as exc:
            file.close()

            raise RuntimeError("Another Neva daemon is already running.") from exc

        except BaseException:
            file.close()
            raise

        self._file = file

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
