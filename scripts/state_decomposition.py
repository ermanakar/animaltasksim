"""What the switching gain in agents is made of: two new models, synthetic players and lesioned agents (plan item 7)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import tyro

from eval.state_decomposition import LEVEL, MODELS, PLAYERS, QUANTITIES, READ, identify, read_unit, score, shared, simulate
from eval.within_animal import Sessions
from eval.within_animal_recovery import DELTA
from scripts import agent_state_fingerprints as fingerprints

__all__ = ["Args", "UNITS", "check_gate", "forget", "make", "play_unit", "run", "summarize", "unit_summary"]

CODE = tuple(Path(p) for p in (
    "scripts/state_decomposition.py", "eval/state_decomposition.py", "scripts/agent_state_fingerprints.py",
    "eval/agent_fingerprints.py", "eval/within_animal.py", "eval/within_animal_recovery.py", "envs/ibl_2afc.py",
    "agents/hybrid_trainer.py", "agents/hybrid_model.py", "agents/hybrid_config.py", "agents/sticky_q.py", "agents/bayes_observer.py"))
PROTOCOL = Path("docs/STATE_DECOMPOSITION_PROTOCOL.md")
STATUS = "exploratory, internally frozen: agents and synthetic players only; no mouse data"
SEED, MIN_ACCURACY, TOLERANCE = 20261209, 0.8, 1e-9
# unit -> (agent, the one thing changed); None means the agent as run, whose milestone 6 rollouts are reused
UNITS = {"sticky_glm": ("sticky_glm", None), "sticky_glm_trained_start": ("sticky_glm", "trained_start"),
         "sticky_glm_frozen": ("sticky_glm", "frozen"), "flagship": ("flagship", None),
         "flagship_no_history": ("flagship", "no_history"), "flagship_no_guesses": ("flagship", "no_guesses"),
         "flagship_no_carried_state": ("flagship", "no_carried_state"), "bayes_observer": ("bayes_observer", None)}
NEGATIVE = ("bayes_observer", "sticky_glm_frozen")  # units that must read "no gain" for any reading to be trusted


@dataclass(slots=True)
class Args:
    """Stages run separately. Only `summarize` computes a reading of any agent."""

    stage: Literal["plan", "check", "rollout", "run", "summarize"]
    converted: Path = Path("runs/confirmation_v1/converted")
    reused: Path = Path("runs/agent_state_fingerprints_v1")
    earlier: Path = Path("docs/results/agent_fingerprints_v1.json")
    output: Path = Path("runs/state_decomposition_v1")
    min_trials: int = 150
    maxiter: int = 5000
    resamples: int = 10000
    workers: int = 8


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cells(plan: dict, reused: bool | None = None) -> list[tuple[str, int]]:
    return [(unit, seed) for unit, (_, lesion) in plan["units"].items() for seed in plan["seeds"]
            if reused is None or (lesion is None) == reused]


# ---------------------------------------------------------------------------------------------------------------------
# Lesions: made on the player the milestone 6 runner builds. No agent source file is edited.
# ---------------------------------------------------------------------------------------------------------------------

def forget(trainer: object) -> None:
    """Nothing is carried from trial to trial: the recurrent state restarts and the position in the session is held at one half.

    The network still receives the previous choice and outcome as inputs.
    """
    model, forward, features = trainer.model, trainer.model.forward, trainer._features_from_trial  # type: ignore[attr-defined]
    model.forward = lambda x, state, **kwargs: forward(x, model.init_state(), **kwargs)
    trainer._features_from_trial = lambda coherence, action, reward, correct, position: features(coherence, action, reward, correct, 0.5)  # type: ignore[attr-defined]


def make(unit: str, seed: int, work: Path, build: Callable[[str, int, Path], object]) -> object:
    """The milestone 6 player of the unit's agent, with the unit's one change applied."""
    agent, lesion = UNITS[unit]
    player = build(agent, seed, work)
    if lesion in ("trained_start", "frozen"):
        learner = player.learner  # type: ignore[attr-defined]
        learner.weights = np.array(json.loads(fingerprints.STICKY.read_text())["agent"]["weights"], dtype=np.float64)
        if lesion == "frozen":
            learner.hyper.learning_rate = 0.0
    elif lesion == "no_history":
        config = player.trainer.config  # type: ignore[attr-defined]
        config.inject_win_tendency = config.inject_lose_tendency = 0.0
    elif lesion == "no_guesses":
        player.trainer.config.lapse_rate = 0.0  # type: ignore[attr-defined]
    elif lesion == "no_carried_state":
        forget(player.trainer)  # type: ignore[attr-defined]
    elif lesion is not None:
        raise ValueError(f"Unknown lesion {lesion}")
    return player


def play_unit(unit: str, seed: int, index: int, data: Sessions, target: np.ndarray, work: Path,
              keep: Path | None = None) -> dict[str, np.ndarray]:
    """One agent-animal of a unit, played and validated by the milestone 6 runner."""
    build = fingerprints._make
    fingerprints._make = lambda agent, seed_, work_: make(unit, seed_, work_, build)
    try:
        return fingerprints.play_animal(UNITS[unit][0], seed, index, data, target, work, keep)
    finally:
        fingerprints._make = build


# ---------------------------------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------------------------------

def _rollout_dir(args: Args, plan: dict, unit: str, seed: int) -> Path:
    return (args.reused if plan["units"][unit][1] is None else args.output) / "rollouts" / f"{unit}_seed{seed}"


def _rollout_digest(folder: Path, subjects: list[str]) -> str:
    digest = hashlib.sha256()
    for subject in subjects:
        digest.update(subject.encode() + (folder / f"{subject}.npz").read_bytes())
    return digest.hexdigest()


def _plan(args: Args) -> None:
    path = args.output / "plan.json"
    if path.exists():
        raise RuntimeError("Plan exists; it is never replaced")
    schedules = fingerprints._schedules(args)  # type: ignore[arg-type]
    before = json.loads((args.reused / "plan.json").read_text())
    if fingerprints._schedule_digest(schedules) != before["schedules"]["sha256"]:
        raise RuntimeError("Schedules differ from those the reused rollouts were played on")
    plan = {"status": STATUS, "protocol": str(PROTOCOL), "protocol_sha256": _digest(PROTOCOL),
            "units": {unit: list(spec) for unit, spec in UNITS.items()}, "seeds": list(fingerprints.SEEDS),
            "negative_references": list(NEGATIVE), "models": list(MODELS),
            "quantities": {name: list(pair) for name, pair in QUANTITIES.items()}, "read": list(READ),
            "players": dict(PLAYERS),
            "level": LEVEL, "delta": DELTA, "seeds_needed": 4, "minimum_accuracy": MIN_ACCURACY, "reuse_tolerance": TOLERANCE,
            "min_trials": args.min_trials, "maxiter": args.maxiter, "resamples": args.resamples, "seed": SEED,
            "schedules": before["schedules"], "agent_files_sha256": {str(p): _digest(p) for p in fingerprints._agent_files()},
            "earlier_result_sha256": {str(args.earlier): _digest(args.earlier)},
            "code_sha256": {str(p): _digest(p) for p in CODE}}
    plan["reused_rollouts_sha256"] = {f"{unit}_seed{seed}": _rollout_digest(_rollout_dir(args, plan, unit, seed), list(schedules))
                                      for unit, seed in _cells(plan, reused=True)}
    args.output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=1) + "\n")
    path.with_suffix(".sha256").write_text(_digest(path) + "\n")
    print(json.dumps({"schedules": plan["schedules"], "units": list(plan["units"]), "seeds": plan["seeds"]}, indent=1))


def _frozen(args: Args) -> tuple[dict, dict[str, tuple[Sessions, np.ndarray]]]:
    path = args.output / "plan.json"
    if _digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError("Plan changed after freezing")
    plan = json.loads(path.read_text())
    for key in ("code_sha256", "agent_files_sha256", "earlier_result_sha256"):
        if any(_digest(Path(p)) != value for p, value in plan[key].items()):
            raise RuntimeError(f"A frozen input changed: {key}")
    if _digest(PROTOCOL) != plan["protocol_sha256"]:
        raise RuntimeError("Protocol changed after the plan was frozen")
    schedules = fingerprints._schedules(args)  # type: ignore[arg-type]
    if fingerprints._schedule_digest(schedules) != plan["schedules"]["sha256"]:
        raise RuntimeError("Schedules changed after the plan was frozen")
    return plan, schedules


def _score(task: tuple) -> dict[str, object]:
    subject, data, maxiter, models = task
    return {"subject": subject} | score(data, maxiter, models)


def _analyse(pool: ProcessPoolExecutor, plan: dict, cohort: dict[str, Sessions], models: tuple[str, ...] | None = None) -> dict:
    tasks = [(subject, data, plan["maxiter"], tuple(models or plan["models"])) for subject, data in cohort.items()]
    hits = [data.correct[(np.abs(data.contrast) == 1) & (np.arange(data.contrast.shape[1])[None, :] < data.length[:, None])]
            for data in cohort.values()]
    return {"animals": list(pool.map(_score, tasks, chunksize=1)), "accuracy": float(np.concatenate(hits).mean())}


def _cohort(args: Args, plan: dict, schedules: dict[str, tuple[Sessions, np.ndarray]], unit: str, seed: int) -> dict[str, Sessions]:
    folder, cohort = _rollout_dir(args, plan, unit, seed), {}
    if plan["units"][unit][1] is None and _rollout_digest(folder, list(schedules)) != plan["reused_rollouts_sha256"][f"{unit}_seed{seed}"]:
        raise RuntimeError(f"Reused rollouts changed: {unit} seed {seed}")
    for subject, (data, _) in schedules.items():
        with np.load(folder / f"{subject}.npz") as played:
            cohort[subject] = Sessions(data.contrast, data.prior, played["choice"], played["correct"], data.length)
    return cohort


def unit_summary(plan: dict, analysis: dict, rng: np.random.Generator) -> dict:
    """Run conditions, every quantity and the reading of one cohort."""
    animals = analysis["animals"]
    nonconverged = float(np.mean([not ok for a in animals for ok in a["converged"].values()]))
    conditions = {"nonconverged_fraction": nonconverged, "strong_contrast_accuracy": analysis["accuracy"],
                  "met": bool(nonconverged <= 0.02 and analysis["accuracy"] >= plan["minimum_accuracy"])}
    out = {"conditions": conditions} | read_unit(animals, rng, plan["resamples"], plan["level"])
    if not conditions["met"]:
        out["reading"] = "no reading: a run condition was not met"
    out["described"] = {"mean_nll": {m: float(np.mean([a["nll"][m] for a in animals])) for m in animals[0]["nll"]},
                        "states": {key: float(np.mean([a["states"][key] for a in animals])) for key in animals[0].get("states", {})},
                        "drift_sd_quartiles": [float(v) for v in np.quantile([a["drift"]["sd"] for a in animals], [0.25, 0.5, 0.75])]
                        if "drift" in animals[0] else None}
    return out


def check_gate(players: dict[str, dict], expected: dict[str, str]) -> bool:
    """Each synthetic player must get the reading that matches how it was built."""
    return all(players[name]["reading"] == reading for name, reading in expected.items())


def _exact_task(task: tuple) -> bool:
    unit, seed, index, data, target, work, saved = task
    played = play_unit(unit, seed, index, data, target, work)
    with np.load(saved) as before:
        return all(np.array_equal(played[key], before[key], equal_nan=True) for key in ("choice", "correct", "rt"))


def _check(args: Args) -> None:
    """Synthetic players through every model, then exact reuse of the earlier fits and rollouts. No new fit of any agent."""
    path = args.output / "check.json"
    if path.exists():
        raise RuntimeError("Check exists; it is never replaced")
    plan, schedules = _frozen(args)
    rng, players, earlier = np.random.default_rng(plan["seed"]), {}, json.loads(args.earlier.read_text())["agents"]
    subject, (data, target) = next(iter(schedules.items()))
    with ProcessPoolExecutor(args.workers) as pool:
        exact = {unit: done for unit, done in zip(("sticky_glm", "flagship"), pool.map(_exact_task, [
            (unit, plan["seeds"][0], 0, data, target, args.output / "tmp" / f"exact_{unit}",
             _rollout_dir(args, plan, unit, plan["seeds"][0]) / f"{subject}.npz") for unit in ("sticky_glm", "flagship")]), strict=True)}
        for number, name in enumerate(plan["players"]):
            cohort = {subject: simulate(data, target, np.random.default_rng([plan["seed"], number, index]), name)
                      for index, (subject, (data, target)) in enumerate(schedules.items())}
            players[name] = unit_summary(plan, _analyse(pool, plan, cohort), rng)
        reuse = {}
        for unit, seed in _cells(plan, reused=True):
            animals = _analyse(pool, plan, _cohort(args, plan, schedules, unit, seed), ("history", "switching_history"))["animals"]
            now = float(np.mean([a["nll"]["history"] - a["nll"]["switching_history"] for a in animals]))
            before = earlier[unit]["seeds"][str(seed)]["fingerprints"]["f1_state_beyond_history"]["quantities"]["state_switching"]["mean"]
            reuse[f"{unit}_seed{seed}"] = abs(now - before)
    result = {"players": players, "lesions_off_reproduce_rollout": exact, "reuse_largest_difference": max(reuse.values()),
              "reuse_differences": reuse, "plan_sha256": _digest(args.output / "plan.json")}
    result["passed"] = bool(check_gate(players, plan["players"]) and all(p["conditions"]["met"] for p in players.values())
                            and all(exact.values()) and max(reuse.values()) <= plan["reuse_tolerance"])
    path.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], "lesions_off_reproduce_rollout": exact,
                      "reuse_largest_difference": result["reuse_largest_difference"],
                      "players": {name: p["reading"] for name, p in players.items()}}, indent=1))


def _passed(args: Args) -> None:
    path = args.output / "check.json"
    if not path.exists() or not json.loads(path.read_text())["passed"]:
        raise RuntimeError("The method check has not passed; no agent is fitted or read")


def _rollout_task(task: tuple) -> str:
    unit, seed, index, subject, data, target, root = task
    final = root / "rollouts" / f"{unit}_seed{seed}" / f"{subject}.npz"
    if final.exists():
        return subject
    final.parent.mkdir(parents=True, exist_ok=True)
    played = play_unit(unit, seed, index, data, target, root / "tmp" / f"{unit}_seed{seed}_{index}", keep=final.with_suffix(".ndjson.gz"))
    partial = final.with_suffix(".partial.npz")
    np.savez_compressed(partial, **played)
    partial.replace(final)
    return subject


def _rollout(args: Args) -> None:
    """Every lesioned unit plays every schedule. Resumable. Prints no behaviour."""
    plan, schedules = _frozen(args)
    _passed(args)
    tasks = [(unit, seed, index, subject, data, target, args.output)
             for unit, seed in _cells(plan, reused=False) for index, (subject, (data, target)) in enumerate(schedules.items())]
    with ProcessPoolExecutor(args.workers) as pool:
        for count, _ in enumerate(pool.map(_rollout_task, tasks, chunksize=1), 1):
            if count % len(schedules) == 0:
                print(f"played {count}/{len(tasks)}", flush=True)
    print("finished", flush=True)  # deliberately no statistic


def _run(args: Args) -> None:
    """Fit everything and print no score."""
    plan, schedules = _frozen(args)
    _passed(args)
    (args.output / "analysis").mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for unit, seed in _cells(plan):
            path = args.output / "analysis" / f"{unit}_seed{seed}.json"
            if path.exists():
                continue
            partial = path.with_suffix(".partial")
            partial.write_text(json.dumps(_analyse(pool, plan, _cohort(args, plan, schedules, unit, seed)), indent=1) + "\n")
            partial.replace(path)
            print(f"finished {unit} seed {seed}", flush=True)
    print("finished", flush=True)  # deliberately no statistic


def summarize(plan: dict, analyses: dict[str, dict]) -> dict:
    """Per seed and per unit: conditions, quantities and readings; per agent: whether one lesion removes the gain."""
    rng = np.random.default_rng(plan["seed"])
    cells = {cell: unit_summary(plan, analysis, rng) for cell, analysis in analyses.items()}
    units = {}
    for unit in plan["units"]:
        seeds = {str(seed): cells[f"{unit}_seed{seed}"] for seed in plan["seeds"]}
        by_seed = [s["reading"] for s in seeds.values()]
        units[unit] = {"seeds": seeds, "by_seed": by_seed, "reading": shared(by_seed, plan["seeds_needed"]),
                       "mean": {q: float(np.mean([s["quantities"][q]["mean"] for s in seeds.values()])) for q in plan["quantities"]}}
    table = {unit: u["reading"] for unit, u in units.items()}
    causes = {agent: identify(table[agent], {unit: table[unit] for unit, (owner, lesion) in plan["units"].items()
                                             if owner == agent and lesion is not None})
              for agent in dict.fromkeys(owner for owner, lesion in plan["units"].values() if lesion is not None)}
    failed = [unit for unit in plan["negative_references"] if table[unit] != "no gain"]
    return {"status": plan["status"], "level": plan["level"], "delta": plan["delta"], "units": units, "table": table, "causes": causes,
            "readings_trusted": not failed, "negative_references_not_quiet": failed}


def _summarize(args: Args) -> None:
    path = args.output / "result.json"
    if path.exists():
        raise RuntimeError("Result exists; it is never replaced")
    plan, _ = _frozen(args)
    _passed(args)
    analyses = {f"{unit}_seed{seed}": json.loads((args.output / "analysis" / f"{unit}_seed{seed}.json").read_text())
                for unit, seed in _cells(plan)}
    result = summarize(plan, analyses) | {"plan_sha256": _digest(args.output / "plan.json")}
    with (args.output / "unit_values.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["unit", "seed", "conditions_met", "strong_contrast_accuracy", *plan["quantities"], "reading"])
        for unit, u in result["units"].items():
            for seed, s in u["seeds"].items():
                writer.writerow([unit, seed, s["conditions"]["met"], f"{s['conditions']['strong_contrast_accuracy']:.4f}",
                                 *(f"{s['quantities'][q]['mean']:.6f}" for q in plan["quantities"]), s["reading"]])
    path.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("table", "causes", "readings_trusted")}, indent=1))


def run(args: Args) -> None:
    """Dispatch one explicit stage."""
    {"plan": _plan, "check": _check, "rollout": _rollout, "run": _run, "summarize": _summarize}[args.stage](args)


if __name__ == "__main__":
    run(tyro.cli(Args))
