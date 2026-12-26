"""Unix socket path recovery; caller must hold the daemon lifetime lock."""

import socket
import stat
from os import stat_result
from pathlib import Path


def cleanup_stale_socket(socket_path: Path) -> None:
    """Only call while holding the daemon lifetime lock."""
    try:
        info = socket_path.lstat()
    except FileNotFoundError:
        return

    if not stat.S_ISSOCK(info.st_mode):
        raise RuntimeError(f"Refusing to remove non-socket file: {socket_path}")

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        try:
            sock.connect(str(socket_path))
        except ConnectionRefusedError:
            unlink_owned_socket(socket_path, info)
        except FileNotFoundError:
            return
        else:
            raise RuntimeError("Another daemon is already listening.")


def unlink_owned_socket(socket_path: Path, original: stat_result) -> None:
    try:
        current = socket_path.lstat()
    except FileNotFoundError:
        return
    if (
        stat.S_ISSOCK(current.st_mode)
        and (current.st_dev, current.st_ino) == (original.st_dev, original.st_ino)
    ):
        socket_path.unlink()


