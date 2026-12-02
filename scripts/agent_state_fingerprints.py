"""Do existing agents show the state-level fingerprints confirmed in mice? Agents replay the animals' schedules (milestone 6)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
from dataclasses import dataclass, fields
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from typing import Iterator, Literal

import numpy as np
import tyro

from animaltasksim.seeding import seed_everything
from envs.ibl_2afc import ACTION_LEFT, ACTION_NO_OP, ACTION_RIGHT, IBL2AFCConfig, IBL2AFCEnv
from eval.agent_fingerprints import (FINGERPRINTS, LEVEL, SCORE_PAIRS, agent_reading, log_arrays, mouse_ranges,
                                     read_fingerprints, read_records, session_schedule, simulate_player, targets)
from eval.within_animal import MODELS, Sessions
from eval.within_animal_recovery import DELTA
from eval.within_animal_state import DIRECTIONS, SIZES
from scripts import compare_within_animal as comparison
from scripts import predict_from_state as prediction

__all__ = ["AGENTS", "Args", "PLAYERS", "check_gate", "play_animal", "replaying", "run", "summarize", "unit_summary"]

CODE = tuple(Path(p) for p in (
    "scripts/agent_state_fingerprints.py", "eval/agent_fingerprints.py", "scripts/compare_within_animal.py",
    "scripts/predict_from_state.py", "eval/within_animal.py", "eval/within_animal_recovery.py", "eval/within_animal_state.py",
    "envs/ibl_2afc.py", "agents/hybrid_trainer.py", "agents/hybrid_model.py", "agents/hybrid_config.py", "agents/sticky_q.py",
    "agents/bayes_observer.py"))
PROTOCOL = Path("docs/AGENT_STATE_FINGERPRINTS_PROTOCOL.md")
STATUS = "exploratory, internally frozen: existing agents on the confirmation animals' schedules"
SEED, SEEDS, MIN_SESSIONS, MIN_ACCURACY = 20261201, (42, 123, 456, 789, 1337), 6, 0.8
FLAGSHIP, STICKY = Path("runs/contrast_fix_5seed"), Path("runs/20260215_ibl_stickyq_v2/config.json")
AGENTS = ("flagship", "sticky_glm", "bayes_observer")
# Parts added to the model after the flagship weights were saved. They feed only the learned stay tendency, which the
# flagship's history injection replaces, so they cannot affect its behaviour. Any other mismatch stops the run.
INERT = {"positive_history_plasticity", "negative_history_plasticity", "counterfactual_switch_boost", "history_trace_decay",
         "history_state_decay", "plastic_history_scale", "critic_head.weight", "critic_head.bias"}
JOBS = {"alternating": ("alternating", 41, MODELS), "alternating_states81": ("alternating", 81, ("drift", "drift_history"))}
# synthetic player -> (has a slow state, response-time effect per unit of choice x drift and of |drift|)
PLAYERS = {"history_only": (False, (0.0, 0.0)), "drift_and_history": (True, (-0.10, 0.20))}


@dataclass(slots=True)
class Args:
    """Stages run separately. Only `summarize` computes a reading of any agent."""

    stage: Literal["plan", "check", "rollout", "run", "summarize"]
    converted: Path = Path("runs/confirmation_v1/converted")
    mouse_scores: Path = Path("docs/results/confirmation_v1_subject_scores.csv")
    mouse_values: Path = Path("docs/results/confirmation_v1_subject_values.csv")
    output: Path = Path("runs/agent_state_fingerprints_v1")
    min_trials: int = 150
    maxiter: int = 5000
    resamples: int = 10000
    workers: int = 8


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _units(plan: dict) -> list[tuple[str, int]]:
    return [(agent, seed) for agent in plan["agents"] for seed in plan["seeds"]]


def _agent_files() -> list[Path]:
    return [STICKY, *(FLAGSHIP / f"seed{seed}" / name for seed in SEEDS for name in ("model.pt", "config.json"))]


# ---------------------------------------------------------------------------------------------------------------------
# Replay: the agents build their own environment, so the schedule is supplied through the configuration class they use.
# ---------------------------------------------------------------------------------------------------------------------

@contextmanager
def replaying(module: object, schedule: tuple[tuple[float, float, int], ...]) -> Iterator[None]:
    """Within the block, every environment `module` builds replays `schedule`; no agent code is changed."""

    class Replay(IBL2AFCConfig):
        __slots__ = ()

        def __post_init__(self) -> None:
            self.schedule = schedule
            IBL2AFCConfig.__post_init__(self)

    original = module.IBL2AFCConfig  # type: ignore[attr-defined]
    module.IBL2AFCConfig = Replay  # type: ignore[attr-defined]
    try:
        yield
    finally:
        module.IBL2AFCConfig = original  # type: ignore[attr-defined]


class _Flagship:
    """A saved hybrid DDM-LSTM. Nothing is carried between sessions; position in the session is a fraction, as in training."""

    def __init__(self, seed: int, work: Path) -> None:
        import torch
        from agents import hybrid_trainer
        from agents.hybrid_config import HybridTrainingConfig
        from agents.losses import LossWeights

        saved = json.loads((FLAGSHIP / f"seed{seed}" / "config.json").read_text())
        names = {f.name for f in fields(HybridTrainingConfig)} - {"loss_weights", "curriculum", "output_dir", "reference_log"}
        config = HybridTrainingConfig(**{k: v for k, v in saved.items() if k in names}, loss_weights=LossWeights(**saved["loss_weights"]),
                                      reference_log=Path(saved["reference_log"]), output_dir=work)
        config.max_sessions = 1  # the reference is read only to size the input layer
        if config.inject_win_tendency is None or config.inject_lose_tendency is None or config.anneal_history_injection:
            raise RuntimeError("The flagship is defined with fixed history injection")
        self.module, self.trainer = hybrid_trainer, hybrid_trainer.HybridDDMTrainer(config)
        weights = torch.load(FLAGSHIP / f"seed{seed}" / "model.pt", map_location="cpu", weights_only=True)
        loaded = self.trainer.model.load_state_dict(weights, strict=False)
        if set(loaded.missing_keys) - INERT or loaded.unexpected_keys:
            raise RuntimeError("Saved flagship weights do not match the model")
        self.trainer.model.eval()
        self.log = config.output_paths().log

    def play(self, schedule: tuple, seed: int) -> None:
        config = self.trainer.config
        config.trials_per_episode, config.episodes, config.seed = len(schedule), 1, seed
        seed_everything(seed)
        with replaying(self.module, schedule):
            self.trainer.rollout(config.output_paths())


class _Sticky:
    """The sticky GLM with its saved hyper-parameters, except that it samples its choices instead of taking the likelier side.

    It learns online, and what it has learned is kept across sessions.
    """

    def __init__(self, seed: int, work: Path) -> None:
        from agents import sticky_q

        saved = json.loads(STICKY.read_text())["agent"]
        hyperparams = sticky_q.StickyGLMHyperParams(**saved["hyperparams"] | {"sample_actions": True})
        config = sticky_q.StickyGLMTrainingConfig(seed=seed, agent_version=saved["version"], output_dir=work, hyperparams=hyperparams)
        self.module, self.learner, self.log = sticky_q, sticky_q.StickyGLMLearner(config), config.output_paths()["log"]

    def play(self, schedule: tuple, seed: int) -> None:
        config = self.learner.config
        config.trials_per_episode, config.episodes, config.seed = len(schedule), 1, seed
        with replaying(self.module, schedule):
            self.learner.train()


class _Bayes:
    """The Bayesian observer with its default parameters. It has no memory at all."""

    def __init__(self, seed: int, work: Path) -> None:
        from agents import bayes_observer

        config = bayes_observer.BayesTrainingConfig(seed=seed, output_dir=work)
        self.module, self.observer, self.log = bayes_observer, bayes_observer.BayesianObserver(config), config.output_paths()["log"]

    def play(self, schedule: tuple, seed: int) -> None:
        config = self.observer.config
        config.trials_per_episode, config.episodes, config.seed = len(schedule), 1, seed
        with replaying(self.module, schedule):
            self.observer.run()


class _Scripted:
    """Not an agent: fixed random actions and latencies, used to check that replay and logging are exact."""

    def __init__(self, seed: int, work: Path) -> None:
        work.mkdir(parents=True, exist_ok=True)
        self.log, self.rng, self.sent = work / "trials.ndjson", np.random.default_rng(seed), []

    def play(self, schedule: tuple, seed: int) -> None:
        env = IBL2AFCEnv(IBL2AFCConfig(trials_per_episode=len(schedule), log_path=self.log, schedule=schedule, seed=seed))
        _, info = env.reset(seed=seed)
        actions = self.rng.choice([ACTION_LEFT, ACTION_RIGHT, ACTION_NO_OP], size=len(schedule), p=[0.45, 0.45, 0.10])
        delays = self.rng.integers(0, 20, size=len(schedule))
        self.sent = [(int(a), int(d)) for a, d in zip(actions, delays, strict=True)]
        terminated = False
        while not terminated:
            trial = int(info["trial_index"])
            act = info["phase"] == "response" and info["phase_step"] == delays[trial]
            _, _, terminated, _, info = env.step(int(actions[trial]) if act else ACTION_NO_OP)
        env.close()


def _make(agent: str, seed: int, work: Path) -> object:
    return {"flagship": _Flagship, "sticky_glm": _Sticky, "bayes_observer": _Bayes, "scripted": _Scripted}[agent](seed, work)


def play_animal(agent: str, seed: int, index: int, data: Sessions, target: np.ndarray, work: Path,
                keep: Path | None = None) -> dict[str, np.ndarray]:
    """One agent-animal: the agent plays every session of one schedule in order. Returns padded choice, outcome and time.

    Every logged session is checked against the schedule trial for trial. With `keep`, the validated logs are saved.
    """
    shutil.rmtree(work, ignore_errors=True)
    player = _make(agent, seed, work)
    sessions, archive = [], None if keep is None else gzip.open(keep, "wt")
    for row in range(len(data.length)):
        schedule = session_schedule(data, target, row)
        player.log.unlink(missing_ok=True)  # type: ignore[attr-defined]
        player.play(schedule, seed * 1_000_000 + index * 1_000 + row)  # type: ignore[attr-defined]
        records = read_records(player.log)  # type: ignore[attr-defined]
        logged = log_arrays(records)
        want = np.array(schedule)
        if len(records) != len(schedule) or not (np.array_equal(logged["contrast"], want[:, 0]) and np.array_equal(logged["prior"], want[:, 1])):
            raise RuntimeError(f"Replay differs from the schedule: {agent} seed {seed} animal {index} session {row}")
        if not np.array_equal(logged["correct"] == 1, logged["choice"] == want[:, 2]):
            raise RuntimeError(f"Logged outcome differs from the schedule: {agent} seed {seed} animal {index} session {row}")
        if agent == "scripted":
            sent = np.array([{ACTION_RIGHT: 1.0, ACTION_LEFT: -1.0, ACTION_NO_OP: 0.0}[a] for a, _ in player.sent])  # type: ignore[attr-defined]
            if not np.array_equal(logged["choice"], sent):
                raise RuntimeError("Logged actions differ from the actions sent")
        sessions.append(logged)
        if archive is not None:
            archive.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    if archive is not None:
        archive.close()
    shutil.rmtree(work, ignore_errors=True)
    out = {key: np.full(data.contrast.shape, np.nan if key == "rt" else 0.0) for key in ("choice", "correct", "rt")}
    for row, logged in enumerate(sessions):
        for key, block in out.items():
            block[row, :len(logged[key])] = logged[key]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------------------------------

def _schedules(args: Args) -> dict[str, tuple[Sessions, np.ndarray]]:
    """The confirmation animals' schedules; their choices are used only to place the reward on zero-contrast trials."""
    animals = comparison.load_sessions(args.converted, args.min_trials, MIN_SESSIONS)
    return {subject: (data, targets(data, np.random.default_rng([SEED, index])))
            for index, (subject, (_, data)) in enumerate(animals.items())}


def _schedule_digest(schedules: dict[str, tuple[Sessions, np.ndarray]]) -> str:
    digest = hashlib.sha256()
    for subject, (data, target) in schedules.items():
        digest.update(subject.encode())
        for block in (data.length, data.contrast, data.prior, target):
            digest.update(np.ascontiguousarray(block).tobytes())
    return digest.hexdigest()


def _plan(args: Args) -> None:
    path = args.output / "plan.json"
    if path.exists():
        raise RuntimeError("Plan exists; it is never replaced")
    schedules = _schedules(args)
    plan = {"status": STATUS, "protocol": str(PROTOCOL), "protocol_sha256": _digest(PROTOCOL),
            "agents": list(AGENTS), "seeds": list(SEEDS), "agent_files_sha256": {str(p): _digest(p) for p in _agent_files()},
            "schedules": {"source_manifest_sha256": _digest(args.converted / "manifest.json"), "sha256": _schedule_digest(schedules),
                          "animals": len(schedules), "sessions": int(sum(len(d.length) for d, _ in schedules.values())),
                          "trials": int(sum(d.length.sum() for d, _ in schedules.values()))},
            "fingerprints": {name: list(rule) for name, rule in FINGERPRINTS.items()}, "level": LEVEL, "delta": DELTA,
            "sizes_of_interest": {k: SIZES[k] for k in ("p1_congruence", "p2_magnitude")},
            "directions": {k: DIRECTIONS[k] for k in ("p1_congruence", "p2_magnitude")},
            "mouse": mouse_ranges(args.mouse_scores, args.mouse_values),
            "mouse_sha256": {str(p): _digest(p) for p in (args.mouse_scores, args.mouse_values)},
            "players": {name: [state, list(effect)] for name, (state, effect) in PLAYERS.items()},
            "jobs": {name: [split, states, list(models)] for name, (split, states, models) in JOBS.items()},
            "minimum_accuracy": MIN_ACCURACY, "seeds_needed": 4, "min_trials": args.min_trials, "maxiter": args.maxiter,
            "resamples": args.resamples, "seed": SEED, "code_sha256": {str(p): _digest(p) for p in CODE}}
    args.output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=1) + "\n")
    path.with_suffix(".sha256").write_text(_digest(path) + "\n")
    print(json.dumps(plan["schedules"], indent=1))


def _frozen(args: Args) -> tuple[dict, dict[str, tuple[Sessions, np.ndarray]]]:
    path = args.output / "plan.json"
    if _digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError("Plan changed after freezing")
    plan = json.loads(path.read_text())
    for key in ("code_sha256", "agent_files_sha256", "mouse_sha256"):
        if any(_digest(Path(p)) != value for p, value in plan[key].items()):
            raise RuntimeError(f"A frozen input changed: {key}")
    if _digest(PROTOCOL) != plan["protocol_sha256"]:
        raise RuntimeError("Protocol changed after the plan was frozen")
    schedules = _schedules(args)
    if _schedule_digest(schedules) != plan["schedules"]["sha256"]:
        raise RuntimeError("Schedules changed after the plan was frozen")
    return plan, schedules


def _score(task: tuple) -> dict[str, object]:
    return comparison._work(task)


def _state(task: tuple) -> dict[str, object]:
    return prediction._work(task)


def _timed(rt: dict[str, np.ndarray]) -> bool:
    """Whether a cohort's response times vary at all; if not, the response-time fingerprints do not apply."""
    values = np.concatenate([block[np.isfinite(block)] for block in rt.values()])
    return bool(len(values) and np.ptp(values) > 0)


def _analyse(pool: ProcessPoolExecutor, plan: dict, cohort: dict[str, tuple[Sessions, np.ndarray]]) -> dict[str, object]:
    """The frozen analysis of one cohort: both scoring jobs, and the state measures when response times vary."""
    jobs = {name: list(pool.map(_score, [(subject, data, split, states, tuple(models), plan["maxiter"])
                                         for subject, (data, _) in cohort.items()], chunksize=1))
            for name, (split, states, models) in plan["jobs"].items()}
    state = None
    if _timed({subject: rt for subject, (_, rt) in cohort.items()}):
        state = list(pool.map(_state, [(subject, data, rt, plan["maxiter"], None, index)
                                       for index, (subject, (data, rt)) in enumerate(cohort.items())], chunksize=1))
    return {"jobs": jobs, "state": state}


def _accuracy(cohort: dict[str, tuple[Sessions, np.ndarray]]) -> float:
    hits = [data.correct[(np.abs(data.contrast) == 1) & (np.arange(data.contrast.shape[1])[None, :] < data.length[:, None])]
            for data, _ in cohort.values()]
    return float(np.concatenate(hits).mean())


def unit_summary(plan: dict, analysis: dict, accuracy: float, rng: np.random.Generator, level: float | None = None) -> dict:
    """Run conditions and the four readings of one cohort."""
    primary, fine = analysis["jobs"]["alternating"], analysis["jobs"]["alternating_states81"]
    nonconverged = float(np.mean([not ok for a in primary for ok in a["converged"].values()]))
    resolution = float(np.mean([max(abs(a["nll"][m] - b["nll"][m]) for m in b["nll"]) for a, b in zip(primary, fine, strict=True)]))
    conditions = {"nonconverged_fraction": nonconverged, "numerical_resolution": resolution, "strong_contrast_accuracy": accuracy,
                  "met": bool(nonconverged <= 0.02 and resolution <= 2e-4 and accuracy >= plan["minimum_accuracy"])}
    table = comparison._table(primary, SCORE_PAIRS)
    gains = {name: table[:, i] for i, name in enumerate(SCORE_PAIRS)}
    state = analysis["state"]
    values = None if state is None else {key: np.array([a[key] for a in state if a[key] is not None], dtype=float)
                                         for key in ("p1_congruence", "p2_magnitude")}
    readings = read_fingerprints(gains, values, plan["mouse"], rng, plan["resamples"], plan["level"] if level is None else level)
    if not conditions["met"]:
        for value in readings.values():
            value["reading"] = "no reading: a run condition was not met"
    described = {"mean_nll": {m: float(np.mean([a["nll"][m] for a in primary])) for m in MODELS},
                 "gain_over_fixed": {m: float(np.mean([a["nll"]["fixed"] - a["nll"][m] for a in primary])) for m in ("history", "drift", "switching")},
                 "fitted_drift": {m: {key: [float(v) for v in np.quantile([a["drift"][m][key] for a in primary], [0.25, 0.5, 0.75])]
                                      for key in ("rho", "sd")} for m in ("drift", "drift_history")}}
    return {"conditions": conditions, "fingerprints": readings, "described": described}


def check_gate(players: dict[str, dict]) -> bool:
    """History alone must not look like a state; a planted state and its response-time effects must be found."""
    quiet, loud = players["history_only"]["fingerprints"], players["drift_and_history"]["fingerprints"]
    return bool(not quiet["f1_state_beyond_history"]["reading"].startswith("present")
                and quiet["f2_history_beyond_state"]["reading"].startswith("present")
                and not any(quiet[f]["reading"].startswith("present") for f in ("f3_congruence", "f4_magnitude"))
                and all(value["reading"].startswith("present") for value in loud.values()))


def _replay_task(task: tuple) -> int:
    index, data, target, work = task
    played = play_animal("scripted", SEED, index, data, target, work)
    return int((played["choice"] != 0).sum())


def _check(args: Args) -> None:
    """Replay exactness on every session, then the two synthetic players through the frozen analysis. No agent is run."""
    path = args.output / "check.json"
    if path.exists():
        raise RuntimeError("Check exists; it is never replaced")
    plan, schedules = _frozen(args)
    rng, players = np.random.default_rng(plan["seed"]), {}
    with ProcessPoolExecutor(args.workers) as pool:
        committed = sum(pool.map(_replay_task, [(index, data, target, args.output / "tmp" / f"scripted_{index}")
                                                for index, (data, target) in enumerate(schedules.values())], chunksize=1))
        for name, (state, effect) in plan["players"].items():
            cohort = {subject: simulate_player(data, target, np.random.default_rng([plan["seed"], int(state), index]), state, tuple(effect))
                      for index, (subject, (data, target)) in enumerate(schedules.items())}
            players[name] = unit_summary(plan, _analyse(pool, plan, cohort), _accuracy(cohort), rng)
    result = {"replay": {"sessions": plan["schedules"]["sessions"], "trials": plan["schedules"]["trials"],
                         "committed_by_scripted_player": committed, "exact": True},
              "players": players, "plan_sha256": _digest(args.output / "plan.json")}
    result["passed"] = bool(check_gate(players) and all(p["conditions"]["met"] for p in players.values()))
    path.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], "replay": result["replay"],
                      "players": {name: {f: v["reading"] for f, v in p["fingerprints"].items()} for name, p in players.items()}}, indent=1))


def _passed(args: Args) -> None:
    path = args.output / "check.json"
    if not path.exists() or not json.loads(path.read_text())["passed"]:
        raise RuntimeError("The method check has not passed; no agent is run or read")


def _rollout_task(task: tuple) -> str:
    agent, seed, index, subject, data, target, root = task
    final = root / "rollouts" / f"{agent}_seed{seed}" / f"{subject}.npz"
    if final.exists():
        return subject
    final.parent.mkdir(parents=True, exist_ok=True)
    played = play_animal(agent, seed, index, data, target, root / "tmp" / f"{agent}_seed{seed}_{index}", keep=final.with_suffix(".ndjson.gz"))
    partial = final.with_suffix(".partial.npz")
    np.savez_compressed(partial, **played)
    partial.replace(final)
    return subject


def _rollout(args: Args) -> None:
    """Every agent seed plays every schedule. Resumable. Prints no behaviour."""
    plan, schedules = _frozen(args)
    _passed(args)
    tasks = [(agent, seed, index, subject, data, target, args.output)
             for agent, seed in _units(plan) for index, (subject, (data, target)) in enumerate(schedules.items())]
    with ProcessPoolExecutor(args.workers) as pool:
        for count, _ in enumerate(pool.map(_rollout_task, tasks, chunksize=1), 1):
            if count % len(schedules) == 0:
                print(f"played {count}/{len(tasks)}", flush=True)
    print("finished", flush=True)  # deliberately no statistic


def _cohort(args: Args, schedules: dict[str, tuple[Sessions, np.ndarray]], unit: str) -> dict[str, tuple[Sessions, np.ndarray]]:
    cohort = {}
    for subject, (data, _) in schedules.items():
        with np.load(args.output / "rollouts" / unit / f"{subject}.npz") as played:
            cohort[subject] = (Sessions(data.contrast, data.prior, played["choice"], played["correct"], data.length), played["rt"])
    return cohort


def _run(args: Args) -> None:
    """Fit everything and print no score."""
    plan, schedules = _frozen(args)
    _passed(args)
    (args.output / "analysis").mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for agent, seed in _units(plan):
            path = args.output / "analysis" / f"{agent}_seed{seed}.json"
            if path.exists():
                continue
            cohort = _cohort(args, schedules, f"{agent}_seed{seed}")
            partial = path.with_suffix(".partial")
            partial.write_text(json.dumps(_analyse(pool, plan, cohort) | {"accuracy": _accuracy(cohort)}, indent=1) + "\n")
            partial.replace(path)
            print(f"finished {agent} seed {seed}", flush=True)
    print("finished", flush=True)  # deliberately no statistic


def summarize(plan: dict, analyses: dict[str, dict]) -> dict:
    """Per seed and per agent: run conditions, the four readings and the described quantities."""
    rng = np.random.default_rng(plan["seed"])
    units = {unit: unit_summary(plan, analysis, analysis["accuracy"], rng) for unit, analysis in analyses.items()}
    agents = {}
    for agent in plan["agents"]:
        seeds = {str(seed): units[f"{agent}_seed{seed}"] for seed in plan["seeds"]}
        by_seed = {f: [s["fingerprints"][f]["reading"] for s in seeds.values()] for f in plan["fingerprints"]}
        agents[agent] = {"seeds": seeds, "by_seed": by_seed,
                         "reading": {f: agent_reading(v, plan["seeds_needed"]) for f, v in by_seed.items()},
                         "mean": {q: float(np.mean([s["fingerprints"][f]["quantities"][q]["mean"] for s in seeds.values()]))
                                  for f, (_, quantities, _) in FINGERPRINTS.items() for q in quantities
                                  if all(s["fingerprints"][f]["quantities"] for s in seeds.values())}}
    return {"status": plan["status"], "level": plan["level"], "mouse": plan["mouse"], "agents": agents,
            "table": {agent: a["reading"] for agent, a in agents.items()}}


def _summarize(args: Args) -> None:
    path = args.output / "result.json"
    if path.exists():
        raise RuntimeError("Result exists; it is never replaced")
    plan, _ = _frozen(args)
    _passed(args)
    analyses = {f"{agent}_seed{seed}": json.loads((args.output / "analysis" / f"{agent}_seed{seed}.json").read_text())
                for agent, seed in _units(plan)}
    result = summarize(plan, analyses) | {"plan_sha256": _digest(args.output / "plan.json")}
    with (args.output / "unit_values.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        quantities = [q for _, (_, names, _) in FINGERPRINTS.items() for q in names]
        writer.writerow(["agent", "seed", "conditions_met", "strong_contrast_accuracy", *quantities])
        for agent, a in result["agents"].items():
            for seed, s in a["seeds"].items():
                found = {q: v["mean"] for f in s["fingerprints"].values() for q, v in f["quantities"].items()}
                writer.writerow([agent, seed, s["conditions"]["met"], f"{s['conditions']['strong_contrast_accuracy']:.4f}",
                                 *(f"{found[q]:.6f}" if q in found else "" for q in quantities)])
    path.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({"table": result["table"], "by_seed": {agent: a["by_seed"] for agent, a in result["agents"].items()}}, indent=1))


def run(args: Args) -> None:
    """Dispatch one explicit stage."""
    {"plan": _plan, "check": _check, "rollout": _rollout, "run": _run, "summarize": _summarize}[args.stage](args)


if __name__ == "__main__":
    run(tyro.cli(Args))
