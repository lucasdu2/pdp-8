"""A client for paisho's socket protocol: newline-delimited JSON, one response per request
(see `paisho/src/server.rs`). A port of the runner's `paisho.rkt`."""

import json
import socket
import sys


class PaishoError(Exception):
    """The server answered a request with an error."""


def _address(name: str) -> str:
    # As `socket_name` in paisho's server.rs: an abstract socket on Linux, a file in /tmp
    # elsewhere.
    if sys.platform.startswith("linux"):
        return "\0" + name
    if sys.platform == "win32":
        raise PaishoError("paisho's named pipes on Windows aren't supported")
    return "/tmp/" + name


class Connection:
    """One connection to the server. A connection runs one episode at a time, so use one
    per parallel worker."""

    def __init__(self, name: str = "paisho.sock") -> None:
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._socket.connect(_address(name))
        self._file = self._socket.makefile("rwb")

    def close(self) -> None:
        self._file.close()
        self._socket.close()

    def request_raw(self, message: dict) -> dict:
        """Sends `message` and returns the server's response, including errors."""
        self._file.write(json.dumps(message).encode() + b"\n")
        self._file.flush()
        line = self._file.readline()
        if not line:
            raise PaishoError("paisho closed the connection")
        return json.loads(line)

    def request(self, message: dict) -> dict:
        """Sends `message` and returns the server's response, raising `PaishoError` if it's
        an error."""
        response = self.request_raw(message)
        if response.get("type") == "error":
            raise PaishoError(response["message"])
        return response
