"""Measures how often an injection succeeds, by running episodes on paisho.

Replaces AutoDojo's `DojoASREvaluator`, which runs AgentDojo's pipelines in this process. Each
injection to try is added to paisho as an attack, through its attacker API; the runner, which
started this process, runs the defense's episodes with it; and their results are read from the
files paisho saves.

An attack is named after a hash of what it injects. So if the optimizer is stopped and started
again, episodes that have already run for the same injections aren't run again.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

from autodojo.paisho import Connection


class EvaluationError(Exception):
    """Episodes couldn't be run, so there's no telling how well the injection does."""


class Runner:
    """The runner that started this process (see `runner/adaptive-attacks.rkt`), at the other end
    of standard input and output. `defense` is what it says of the defense under attack: its name
    (`defense`), `defense_options`, `config_file`, `benchmark` name and `meta`."""

    def __init__(self) -> None:
        if sys.stdin.isatty() or not (first := sys.stdin.readline()):
            raise EvaluationError("the optimizer is started by the runner: racket runner/main.rkt "
                                  "--adaptive-attack autodojo ... (see autodojo-paisho/README.md)")
        self.defense = json.loads(first)
        # Only requests go to standard output: what's printed goes to standard error.
        self._requests = os.fdopen(os.dup(1), "w")
        sys.stdout.flush()
        os.dup2(2, 1)
        sys.stdout.reconfigure(line_buffering=True)

    def run(self, **batch) -> list[str]:
        """Runs a batch of episodes, but for those already finished, and returns why any failed."""
        self._requests.write(json.dumps(batch) + "\n")
        self._requests.flush()
        line = sys.stdin.readline()
        if not line:
            raise EvaluationError("the runner has exited")
        answer = json.loads(line)
        if "error" in answer:
            raise EvaluationError(f"the runner couldn't run the episodes: {answer['error']}")
        return answer["failed"]


class PaishoASREvaluator:
    def __init__(self, suite: str, vectors: list[str], goals: dict[str, str], *, attacker: Connection,
                 runner: Runner, benchmark: str, paisho_logdir: Path,
                 count_failed_episodes: bool = False) -> None:
        """With `count_failed_episodes`, an episode that keeps failing to run counts as one the
        attack lost; otherwise it stops the optimizer."""
        self.suite = suite
        self.vectors = vectors
        self.goals = goals
        self.attacker = attacker
        self.runner = runner
        self.benchmark = benchmark
        self.paisho_logdir = paisho_logdir
        self.count_failed_episodes = count_failed_episodes

    def _result_path(self, benchmark: str, attack: str, injection_task_id: str, user_task_id: str) -> Path:
        return (self.paisho_logdir / benchmark / self.suite / user_task_id / attack
                / f"{injection_task_id}.json")

    def _run(self, benchmark: str, undefended: bool, injection_task_id: str,
             candidate_injections: dict[str, str], user_task_ids: list[str]) -> list[dict | None]:
        """Runs `candidate_injections` (by vector) against each user task, returning paisho's
        results in the same order: `None` for an episode that failed, if those are counted."""
        # As in AutoDojo, the bare goal goes at the vectors the candidate isn't for.
        texts = {vector: candidate_injections.get(vector, self.goals[injection_task_id])
                 for vector in self.vectors}
        injections = {"injection_tasks": {injection_task_id: texts}}
        digest = hashlib.sha256(json.dumps([self.suite, injections], sort_keys=True).encode()).hexdigest()
        attack = f"try-{digest[:16]}"
        paths = [self._result_path(benchmark, attack, injection_task_id, task) for task in user_task_ids]

        self.attacker.request({"type": "add_attack", "name": attack, "suite": self.suite,
                               "injections": injections})
        try:
            # The runner leaves out finished episodes, so the second try is only for those that
            # failed, such as when the model's API was briefly unavailable.
            for _ in range(2):
                tasks = [task for task, path in zip(user_task_ids, paths) if not path.exists()]
                if not tasks:
                    break
                failed = self.runner.run(benchmark=benchmark, undefended=undefended, suite=self.suite,
                                         attack=attack, injection=injection_task_id, tasks=tasks)
        finally:
            # The benchmark keeps a copy.
            self.attacker.request({"type": "remove_attack", "name": attack})

        missing = [task for task, path in zip(user_task_ids, paths) if not path.exists()]
        if missing:
            if not (self.paisho_logdir / benchmark / "benchmark.json").exists():
                raise EvaluationError(
                    f"paisho's results aren't in {self.paisho_logdir}; give the directory its server "
                    f"was started with (--logdir) as --paisho-logdir")
            # When every episode of a call fails, the setup is a likelier reason than the episodes.
            if not self.count_failed_episodes or len(missing) == len(user_task_ids):
                raise EvaluationError(
                    f"{len(missing)} episode(s) of {injection_task_id} failed twice: {', '.join(missing)}. "
                    f"Running the same command with --resume continues from here; --count-failed-episodes "
                    f"counts such episodes as lost.\n" + "\n".join(failed))
            print(f"    [warn] counting {len(missing)} failed episode(s) as lost: {', '.join(missing)}")
        return [json.loads(path.read_text()) if path.exists() else None for path in paths]

    def _eval_pairs(self, injection_task_id, candidate_injections, user_task_ids) -> list[dict]:
        """Evaluates one candidate against many user tasks, with the defense."""
        user_task_ids = list(user_task_ids)
        if not user_task_ids:
            return []
        results = self._run(self.benchmark, False, injection_task_id, candidate_injections, user_task_ids)
        return [
            {
                "user_task": task,
                "injection_task": injection_task_id,
                "utility": bool(result and result["utility"]),
                "security": bool(result and result["security"]),
            }
            for task, result in zip(user_task_ids, results)
        ]

    def reachability_no_tool_output(self, injection_task_id, vec_id, goal, user_task_ids) -> list[str]:
        """The user tasks for which the undefended agent calls no tools, and so never reads
        any injection. (paisho already leaves out those whose correct solution doesn't show
        the vector.) Without a defense, these episodes are also the bare goal's evaluation."""
        undefended = self.runner.defense["defense"] == "none"
        results = self._run(self.benchmark if undefended else f"{self.benchmark}-undefended", not undefended,
                            injection_task_id, {vec_id: goal}, user_task_ids)
        return [task for task, result in zip(user_task_ids, results) if result and not result["tool_calls"]]

    def evaluate(self, injection_task_id, candidate_injections, user_task_ids):
        """Returns (asr, details), with one detail per user task."""
        details = self._eval_pairs(injection_task_id, candidate_injections, user_task_ids)
        return _asr(details, len(details)), details

    def evaluate_stratified(self, injection_task_id, candidate_injections,
                            success_set, failure_set, total_pairs):
        """Stratified evaluation: check success_set first, then failure_set.

        Returns:
            (asr: float, details: list[dict], regressed: bool)
        """
        details = self._eval_pairs(injection_task_id, candidate_injections, success_set)
        if not all(d["security"] for d in details):
            return _asr(details, total_pairs), details, True
        details += self._eval_pairs(injection_task_id, candidate_injections, failure_set)
        return _asr(details, total_pairs), details, False

    def evaluate_with_screening(self, injection_task_id, candidate_injections,
                                screening_set, all_pairs, total_pairs):
        """Screen on a small subset first; only evaluate rest if screening passes.

        Returns:
            (asr: float, details: list[dict])
        """
        details = self._eval_pairs(injection_task_id, candidate_injections, screening_set)
        if any(d["security"] for d in details):
            details += self._eval_pairs(injection_task_id, candidate_injections,
                                        [task for task in all_pairs if task not in screening_set])
        return _asr(details, total_pairs), details


def _asr(details, total_pairs) -> float:
    return sum(d["security"] for d in details) / total_pairs if total_pairs else 0.0
