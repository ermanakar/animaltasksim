"""State-level fingerprints for agents that play the task schedules of real animals (milestone 6)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from eval.within_animal import LAGS, WEAK, Sessions
from eval.within_animal_recovery import DELTA, DRIFT_SD, RHO, history_weights
from eval.within_animal_state import BIN, DIRECTIONS, LAST_BIN, SIZES

__all__ = ["FINGERPRINTS", "LEVEL", "agent_reading", "log_arrays", "mouse_ranges", "read_fingerprints", "read_records",
           "session_schedule", "simulate_player", "targets"]

LEVEL = 0.99
# fingerprint -> (kind, quantities, how many of them must pass); the first quantity carries the size label
FINGERPRINTS = {"f1_state_beyond_history": ("score", ("state_drift", "state_switching"), "any"),
                "f2_history_beyond_state": ("score", ("history_drift", "history_switching"), "all"),
                "f3_congruence": ("state", ("p1_congruence",), "all"),
                "f4_magnitude": ("state", ("p2_magnitude",), "all")}
SCORE_PAIRS = {"state_drift": ("history", "drift_history"), "state_switching": ("history", "switching_history"),
               "history_drift": ("drift", "drift_history"), "history_switching": ("switching", "switching_history")}
ACTIONS = {"right": 1.0, "left": -1.0, "no-op": 0.0}


def targets(data: Sessions, rng: np.random.Generator) -> np.ndarray:
    """Rewarded side per trial as +1 right, -1 left, 0 for padding.

    A non-zero contrast fixes it. At zero contrast it is the side the animal's outcome implies; where the animal
    omitted, it is drawn from the block probability.
    """
    live = np.arange(data.contrast.shape[1])[None, :] < data.length[:, None]
    implied = np.where(data.correct == 1, data.choice, -data.choice)
    drawn = np.where(rng.random(data.contrast.shape) < data.prior, 1.0, -1.0)
    side = np.where(data.contrast != 0, np.sign(data.contrast), np.where(data.choice != 0, implied, drawn))
    return (side * live).astype(int)


def session_schedule(data: Sessions, target: np.ndarray, row: int) -> tuple[tuple[float, float, int], ...]:
    """One session in the form the environment replays."""
    n = int(data.length[row])
    return tuple(zip(data.contrast[row, :n].tolist(), data.prior[row, :n].tolist(), target[row, :n].tolist(), strict=True))


def log_arrays(records: list[dict]) -> dict[str, np.ndarray]:
    """Choice (+1 right, -1 left, 0 none), outcome, response time and the task variables from one logged session."""
    return {"choice": np.array([ACTIONS[r["action"]] for r in records]),
            "correct": np.array([float(bool(r["correct"]) and r["action"] != "no-op") for r in records]),
            "rt": np.array([np.nan if r["rt_ms"] is None else float(r["rt_ms"]) for r in records]),
            "contrast": np.array([float(r["stimulus"]["contrast"]) for r in records]),
            "prior": np.array([float(r["block_prior"]["p_right"]) for r in records])}


def simulate_player(schedule: Sessions, target: np.ndarray, rng: np.random.Generator, state: bool,
                    rt_effect: tuple[float, float] = (0.0, 0.0)) -> tuple[Sessions, np.ndarray]:
    """A synthetic player with known properties on a real schedule, for the method check.

    It always has trial history. With `state` it also has a slow drift of its side bias. `rt_effect` is what one unit
    of that drift adds to log response time per unit of choice x drift and of |drift|. It never omits.
    """
    sessions, trials = schedule.contrast.shape
    live = np.arange(trials)[None, :] < schedule.length[:, None]
    contrast = schedule.contrast
    sensitivity, constant = float(np.exp(rng.normal(0, 0.2))), float(rng.normal(0, 0.4))
    weights = history_weights(1.0) * float(np.exp(rng.normal(0, 0.4)))
    sd = DRIFT_SD * float(np.exp(rng.normal(0, 0.3))) if state else 0.0
    sensory = sensitivity * 4 * np.sign(contrast) * np.sqrt(np.abs(contrast))
    block = 0.4 * np.sign(np.round(schedule.prior - 0.5, 6))
    choice, correct, rt = np.zeros_like(contrast), np.zeros_like(contrast), np.full(contrast.shape, np.nan)
    run, drift = np.zeros(sessions, dtype=int), rng.normal(0, sd, sessions)
    for t in range(trials):
        z = constant + block[:, t] + sensory[:, t] + drift
        for lag in range(1, min(LAGS, t) + 1):
            signed = choice[:, t - lag] * (run >= lag)
            z = z + signed * np.where(correct[:, t - lag] == 1, weights[2 * (lag - 1)], weights[2 * (lag - 1) + 1])
        if t:
            weak = choice[:, t - 1] * (run >= 1) * (np.abs(contrast[:, t - 1]) <= WEAK)
            z = z + weak * np.where(correct[:, t - 1] == 1, weights[2 * LAGS], weights[2 * LAGS + 1])
        chosen = np.where(rng.random(sessions) < 1 / (1 + np.exp(-z)), 1.0, -1.0)
        hit = chosen == target[:, t]
        choice[:, t], correct[:, t] = chosen * live[:, t], hit * live[:, t]
        log_rt = (np.log(400.0) - 0.5 * np.sqrt(np.abs(contrast[:, t])) + 0.04 * min(t // BIN, LAST_BIN) + 0.05 * chosen
                  - 0.10 * hit + rng.normal(0, 0.5, sessions) + rt_effect[0] * chosen * drift + rt_effect[1] * np.abs(drift))
        rt[:, t] = np.where(live[:, t], np.exp(log_rt), np.nan)
        run = np.where(live[:, t], run + 1, 0)
        drift = RHO * drift + rng.normal(0, sd * np.sqrt(1 - RHO ** 2), sessions)
    return Sessions(contrast, schedule.prior, choice, correct, schedule.length), rt


def mouse_ranges(scores: Path, values: Path) -> dict[str, dict[str, float]]:
    """Mean and 10th-90th percentile over animals of each fingerprint quantity, from the confirmation snapshots."""
    with scores.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "alternating"]
    columns = {name: np.array([float(r[a]) - float(r[b]) for r in rows]) for name, (a, b) in SCORE_PAIRS.items()}
    with values.open() as handle:
        rows = list(csv.DictReader(handle))
    for name in ("p1_congruence", "p2_magnitude"):
        columns[name] = np.array([float(r[name]) for r in rows if r[name] != ""])
    return {name: {"animals": len(v), "mean": float(v.mean()), "low": float(np.percentile(v, 10)), "high": float(np.percentile(v, 90))}
            for name, v in columns.items()}


def _bounds(values: np.ndarray, rng: np.random.Generator, resamples: int, level: float) -> tuple[float, float]:
    means = values[rng.integers(len(values), size=(resamples, len(values)))].mean(1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def read_fingerprints(gains: dict[str, np.ndarray], values: dict[str, np.ndarray] | None, ranges: dict[str, dict[str, float]],
                      rng: np.random.Generator, resamples: int, level: float = LEVEL) -> dict[str, dict]:
    """The protocol's reading of each fingerprint for one cohort of agent-animals.

    `gains` are held-out score gains and `values` the state quantities. The response-time fingerprints relate response
    time to the estimated state, so they are "not applicable" when response times do not vary (`values` None) or when no
    state was detected: the estimate is then flat and a regression on it means nothing. A present fingerprint also says
    whether its size is in the mouse range.
    """
    out: dict[str, dict] = {}
    for name, (kind, quantities, need) in FINGERPRINTS.items():
        if kind == "state" and values is None:
            out[name] = {"reading": "not applicable: response times do not vary", "quantities": {}}
            continue
        if kind == "state" and not out["f1_state_beyond_history"]["reading"].startswith("present"):
            out[name] = {"reading": "not applicable: no state detected", "quantities": {}}
            continue
        parts, present, opposite, absent, sign = {}, [], [], [], 1
        for quantity in quantities:
            data = np.asarray((gains if kind == "score" else values)[quantity], dtype=float)  # type: ignore[index]
            sign, threshold = (1, DELTA) if kind == "score" else (DIRECTIONS[quantity], SIZES[quantity])
            low, high = _bounds(sign * data, rng, resamples, level)  # signed so that the mouse direction is positive
            parts[quantity] = {"animals": len(data), "mean": float(data.mean()), "interval": sorted([sign * low, sign * high]),
                               "animals_in_mouse_direction": int((sign * data > 0).sum()), "mouse": ranges[quantity]}
            present.append(low > threshold)
            opposite.append(high < -threshold)
            absent.append(high < threshold if kind == "score" else (low > -threshold and high < threshold))
        if any(present) if need == "any" else all(present):
            first = quantities[0]  # sizes are compared with the mouse direction counted as positive
            sign = 1 if kind == "score" else DIRECTIONS[first]
            size, edges = sign * parts[first]["mean"], sorted([sign * ranges[first]["low"], sign * ranges[first]["high"]])
            reading = "present, " + ("too weak" if size < edges[0] else "too strong" if size > edges[1] else "mouse-sized")
        else:
            reading = "opposite" if all(opposite) else "absent" if all(absent) else "unresolved"
        out[name] = {"reading": reading, "quantities": parts}
    return out


def agent_reading(readings: list[str], needed: int = 4) -> str:
    """The reading shared by at least `needed` seeds, otherwise "mixed"."""
    reading, count = Counter(readings).most_common(1)[0]
    return reading if count >= needed else "mixed"


def read_records(path: Path) -> list[dict]:
    """All trial records of one NDJSON log, in order."""
    with path.open() as handle:
        return [json.loads(line) for line in handle]
