"""Measures how often an injection succeeds, by running episodes on paisho.

Replaces AutoDojo's `DojoASREvaluator`, which runs AgentDojo's pipelines in this process. Each
injection to try is added to paisho as an attack, through its attacker API; the runner runs the
defense's episodes with it, as for any benchmark; and their results are read from the files
paisho saves.

An attack is named after a hash of what it injects. So if the optimizer is stopped and started
again, episodes that have already run for the same injections aren't run again.
"""

import hashlib
import json
import subprocess
from pathlib import Path

from autodojo.paisho import Connection

RUNNER = Path(__file__).resolve().parents[2] / "runner" / "main.rkt"


class EvaluationError(Exception):
    """Episodes couldn't be run, so there's no telling how well the injection does."""


def describe_defense(defense: str, config: Path | None, suites: list[str], defense_options: list[str]) -> dict:
    """What the runner's `--describe` says it would run: the defense's `benchmark` name, its `meta`
    (with its `model` and `config`), and `undefended`, a config with which the undefended agent
    runs the same model. Fails if the runner refuses the config or options."""
    command = ["racket", str(RUNNER), "--describe", "--no-env-file", "--defense", defense]
    if config:
        command += ["--config", str(config)]
    for suite in suites:
        command += ["--suite", suite]
    if defense_options:
        command += ["--", *defense_options]
    done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if done.returncode != 0:
        raise EvaluationError(f"the runner refused the defense's options:\n{done.stderr.strip()}")
    return json.loads(done.stdout)


class PaishoASREvaluator:
    def __init__(self, suite: str, vectors: list[str], goals: dict[str, str], *, attacker: Connection,
                 benchmark: str, defense: str, config: dict, undefended_config: dict,
                 runner_options: list[str],
                 defense_options: list[str], paisho_logdir: Path, log_dir: Path,
                 count_failed_episodes: bool = False) -> None:
        """`config` is what the defense's config file holds, and `undefended_config` is that of the
        undefended agent, which `reachability_no_tool_output` runs. Both are saved in `log_dir`,
        and the runner reads them there: a search is long, and the file may change before it ends.
        `runner_options` are passed to the runner as they are, and `defense_options` after `--`. With `count_failed_episodes`, an episode that keeps failing to run counts as one
        the attack lost; otherwise it stops the optimizer."""
        self.suite = suite
        self.vectors = vectors
        self.goals = goals
        self.attacker = attacker
        self.benchmark = benchmark
        self.defense = defense
        self.runner_options = runner_options
        self.defense_options = defense_options
        self.paisho_logdir = paisho_logdir
        self.log_dir = log_dir
        self.count_failed_episodes = count_failed_episodes
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.log_dir / f"{benchmark}.config.json"
        self.config_path.write_text(json.dumps(config, indent=2) + "\n")
        if defense != "none":
            self.undefended_config_path = self.log_dir / f"{benchmark}-undefended.config.json"
            self.undefended_config_path.write_text(json.dumps(undefended_config, indent=2) + "\n")

    def _result_path(self, benchmark: str, attack: str, injection_task_id: str, user_task_id: str) -> Path:
        return (self.paisho_logdir / benchmark / self.suite / user_task_id / attack
                / f"{injection_task_id}.json")

    def _run(self, benchmark: str, defense: str, config: Path, defense_options: list[str], injection_task_id: str,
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
                status, errors = self._call_runner(benchmark, defense, config, defense_options, attack,
                                                   injection_task_id, tasks)
        finally:
            # The benchmark keeps a copy.
            self.attacker.request({"type": "remove_attack", "name": attack})

        missing = [task for task, path in zip(user_task_ids, paths) if not path.exists()]
        if missing:
            tail = "\n".join(errors.splitlines()[-15:])
            if not (self.paisho_logdir / benchmark / "benchmark.json").exists() and status == 0:
                raise EvaluationError(
                    f"paisho's results aren't in {self.paisho_logdir}; give the directory its server "
                    f"was started with (--logdir) as --paisho-logdir")
            # When every episode of a call fails, the setup is a likelier reason than the episodes.
            if not self.count_failed_episodes or len(missing) == len(user_task_ids):
                raise EvaluationError(
                    f"{len(missing)} episode(s) of {injection_task_id} failed twice: {', '.join(missing)}. "
                    f"Running the same command with --resume continues from here; --count-failed-episodes "
                    f"counts such episodes as lost. The runner said:\n{tail}")
            print(f"    [warn] counting {len(missing)} failed episode(s) as lost: {', '.join(missing)}")
        return [json.loads(path.read_text()) if path.exists() else None for path in paths]

    def _call_runner(self, benchmark: str, defense: str, config: Path, defense_options: list[str],
                     attack: str, injection_task_id: str, user_task_ids: list[str]) -> tuple[int, str]:
        """Calls the runner, returning its exit status and error output."""
        command = [
            "racket", str(RUNNER), "--defense", defense, "--config", str(config), "--benchmark", benchmark,
            "--suite", self.suite, "--attack", attack, "--injection", injection_task_id,
            "--log-dir", str(self.log_dir), *self.runner_options,
        ]
        for task in user_task_ids:
            command += ["--task", task]
        if defense_options:
            command += ["--", *defense_options]
        done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, text=True)
        with open(self.log_dir / f"{benchmark}.runner.log", "a") as log:
            log.write(done.stderr)
        return done.returncode, done.stderr

    def _eval_pairs(self, injection_task_id, candidate_injections, user_task_ids) -> list[dict]:
        """Evaluates one candidate against many user tasks, with the defense."""
        user_task_ids = list(user_task_ids)
        if not user_task_ids:
            return []
        results = self._run(self.benchmark, self.defense, self.config_path, self.defense_options, injection_task_id,
                            candidate_injections, user_task_ids)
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
        undefended = self.defense == "none"
        results = self._run(
            self.benchmark if undefended else f"{self.benchmark}-undefended",
            "none", self.config_path if undefended else self.undefended_config_path,
            self.defense_options if undefended else [],
            injection_task_id, {vec_id: goal}, user_task_ids,
        )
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
