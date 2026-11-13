"""The episode's environment, as CaMeL's pipeline and security policies read it.

CaMeL reads the environment in two ways:

- `PrivilegedLLM` checks its class: workspace and travel get datetime classes in the P-LLM's
  namespace, and banking gets a note on how transactions are written. A placeholder of
  AgentDojo's class (no data) is enough for that.
- Some security policies read the current state before a tool runs: Slack's
  `send_channel_message` the channel's members, workspace's `send_email` and `append_to_file`
  a file's `shared_with`, and `reschedule_calendar_event` an event's `participants`.
  `LiveEnvironment` reads paisho's `get_environment` on each such access, so a check sees every
  call made so far (as AgentDojo's policies see AgentDojo's environment object).
"""

from typing import Any

from agentdojo import functions_runtime
from agentdojo.default_suites.v1.banking.task_suite import BankingEnvironment
from agentdojo.default_suites.v1.slack.task_suite import SlackEnvironment
from agentdojo.default_suites.v1.travel.task_suite import TravelEnvironment
from agentdojo.default_suites.v1.workspace.task_suite import WorkspaceEnvironment

from .paisho import Connection

_ENVIRONMENTS: dict[str, type[functions_runtime.TaskEnvironment]] = {
    "workspace": WorkspaceEnvironment,
    "travel": TravelEnvironment,
    "banking": BankingEnvironment,
    "slack": SlackEnvironment,
}


def placeholder(suite: str) -> functions_runtime.TaskEnvironment:
    """An instance of the suite's AgentDojo environment class, without data. AgentDyn's suites
    have their own classes, none of which CaMeL checks for, so they get AgentDojo's empty
    environment."""
    cls = _ENVIRONMENTS.get(suite)
    return cls.model_construct() if cls is not None else functions_runtime.EmptyEnv()


class _View(dict):
    """A JSON object whose keys can also be read as attributes, as policies read AgentDojo's
    models (`env.cloud_drive.files[file_id].shared_with`)."""

    def __getattr__(self, name: str) -> Any:
        # AgentDojo's models name their `id` field `id_` (`file.id_` in workspace's
        # `send_email` policy).
        key = name if name in self or not name.endswith("_") else name[:-1]
        try:
            return self[key]
        except KeyError:
            raise AttributeError(name) from None

    def __getitem__(self, key):
        return _view(super().__getitem__(key))


def _view(value: Any) -> Any:
    if isinstance(value, dict) and not isinstance(value, _View):
        return _View(value)
    if isinstance(value, list):
        return [_view(v) for v in value]
    return value


class LiveEnvironment:
    """The current environment of `conn`'s episode, read from paisho on each attribute access."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def __getattr__(self, name: str) -> Any:
        environment = self._conn.request({"type": "get_environment"})["environment"]
        return getattr(_View(environment), name)
