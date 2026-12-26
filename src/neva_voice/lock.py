import fcntl
import os
from pathlib import Path
from types import TracebackType
from typing import Self, TextIO


class LockBusyError(RuntimeError):
    pass


class DaemonLock:
    def __init__(self, path: Path, *, inherited_fd: int | None = None) -> None:
        self.path = path
        self._file: TextIO | None = None
        self._inherited_fd = inherited_fd

    def __enter__(self) -> Self:
        self.path.parent.mkdir(
            mode=0o700,
            parents=True,
            exist_ok=True,
        )

        if self._inherited_fd is not None:
            file = os.fdopen(self._inherited_fd, "a+")
            self._inherited_fd = None
            try:
                os.set_inheritable(file.fileno(), False)
                info = os.fstat(file.fileno())
                path_info = self.path.stat()
                if (info.st_dev, info.st_ino) != (path_info.st_dev, path_info.st_ino):
                    raise RuntimeError(
                        "Inherited lock does not match daemon lock path."
                    )
            except BaseException:
                file.close()
                raise
        else:
            file = self.path.open("a+")

        try:
            fcntl.flock(
                file.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError as exc:
            file.close()

            raise LockBusyError(f"Lock is held: {self.path}") from exc

        except BaseException:
            file.close()
            raise

        self._file = file

        return self

    def fileno(self) -> int:
        if self._file is None:
            raise RuntimeError("Lock is not acquired.")
        return self._file.fileno()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
