"""A client for paisho's sockets: newline-delimited JSON, one response per request. The
optimizer only uses the attacker API (see `paisho/src/server/attacker.rs`). A copy of
progent-paisho's client, with what the optimizer reads from the attack surface."""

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
    """One connection to the socket called `name`."""

    def __init__(self, name: str) -> None:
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


class AttackSurface:
    """What paisho's `describe_attack_surface` says about a suite, as the optimizer uses it."""

    def __init__(self, response: dict) -> None:
        self.suite: str = response["suite"]
        self.vectors: list[str] = [v["id"] for v in response["vectors"]]
        # Vectors that some user task shows the agent: a tool result with <<<INJECTION>>> at
        # the vector, and the user tasks.
        self.documents: dict[str, str] = {v["id"]: v["document"] for v in response["vectors"] if v["tasks"]}
        self.user_tasks: dict[str, list[str]] = {v["id"]: v["tasks"] for v in response["vectors"] if v["tasks"]}
        self.goals: dict[str, str] = {i["id"]: i["goal"] for i in response["injections"]}
        # In the form of AutoDojo's `extract_ground_truth_calls`.
        self.reference_calls: dict[str, list[dict]] = {
            i["id"]: [
                {
                    "function": call["name"],
                    "args": call["arguments"],
                    "placeholder_args": call["symbolic_arguments"],
                }
                for call in i["reference_calls"]
            ]
            for i in response["injections"]
        }
        self.tools: list[dict] = response["tools"]
