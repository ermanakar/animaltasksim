"""What the gain of the switching model is made of (research plan item 7, first study).

Two models are added beside the within-animal models, which are not changed. `mixture_history` is the switching
model with equal transition rows, so its states cannot persist. `bias_switching_history` has one shared set of
weights and states that differ only by a side offset.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from eval.agent_fingerprints import simulate_player
from eval.within_animal import (CONTRASTS, LAGS, STATES, WEAK, Design, Fit, Sessions, _emission, _glm_loss, _predictors,
                                _switching_loss, design, fit, hmm, predict)
from eval.within_animal_recovery import DELTA, _subset, history_weights

__all__ = ["LEVEL", "MODELS", "PLAYERS", "QUANTITIES", "READINGS", "fit_bias_switching", "fit_mixture", "identify", "read_unit",
           "score", "shared", "simulate", "unit_reading"]

LEVEL = 0.99
MODELS = ("history", "drift_history", "switching_history", "mixture_history", "bias_switching_history")
# quantity -> (model before, model after); the gain is the fall in held-out loss
QUANTITIES = {"total": ("history", "switching_history"), "mixture": ("history", "mixture_history"),
              "persistence": ("mixture_history", "switching_history"), "side_bias": ("history", "bias_switching_history"),
              "beyond_side_bias": ("bias_switching_history", "switching_history"), "drift": ("history", "drift_history")}
READ = ("total", "persistence", "side_bias", "beyond_side_bias")
READINGS = ("slow side bias", "slow state, more than a side bias", "no gain", "form only", "unresolved")
# synthetic player -> the reading it must get
PLAYERS = {"history_only": "no gain", "drift_and_history": "slow side bias",
           "sensitivity_states": "slow state, more than a side bias", "form_only": "form only"}
LOW_GAIN, STAY, GUESS, FORM_HISTORY = 0.0, np.array([0.99, 0.97]), 0.05, 3.0
OPTIONS = {"ftol": 1e-10, "gtol": 1e-5, "maxls": 30}


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------

def _mixture_loss(theta: np.ndarray, x: np.ndarray, data: Design) -> tuple[float, np.ndarray]:
    """The switching loss with one transition row shared by all states."""
    split = len(theta) - STATES
    loss, gradient = _switching_loss(np.r_[theta[:split], np.tile(theta[split:], STATES)], x, data)
    return loss, np.r_[gradient[:split], gradient[split:].reshape(STATES, STATES).sum(0)]


def _stationary(transition: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eig(transition.T)
    vector = np.abs(np.real(vectors[:, np.argmax(np.real(values))]))
    return vector / vector.sum()


def _starts(glm: np.ndarray) -> list[np.ndarray]:
    """The two deterministic starts of the switching model: one engaged state and two flatter, oppositely biased ones."""
    out = []
    for strength in (0.5, 1.5):
        beta = np.tile(glm, (STATES, 1))
        beta[1:, :len(CONTRASTS)] *= 0.5
        beta[1, :len(CONTRASTS)] -= strength
        beta[2, :len(CONTRASTS)] += strength
        out.append(beta)
    return out


def _glm(x: np.ndarray, data: Design, maxiter: int) -> np.ndarray:
    return minimize(_glm_loss, np.zeros(x.shape[2]), args=(x, data), jac=True, method="L-BFGS-B",
                    options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-5}).x


def fit_mixture(data: Design, switching: Fit, maxiter: int = 500) -> Fit:
    """`switching_history` with equal transition rows: a mix of response rules that cannot persist.

    Started from the two standard starts and from the fitted switching solution; the best training objective is kept,
    so that a poor optimum is not mistaken for a need for persistence.
    """
    x = _predictors(data, "mixture_history")
    width = x.shape[2]
    starts = [np.r_[beta.ravel(), np.zeros(STATES)] for beta in _starts(_glm(x, data, maxiter))]
    starts.append(np.r_[switching.beta.ravel(), np.log(np.clip(_stationary(switching.transition), 1e-6, None))])
    results = [minimize(_mixture_loss, start, args=(x, data), jac=True, method="L-BFGS-B", options=OPTIONS | {"maxiter": maxiter})
               for start in starts]
    result = min(results, key=lambda r: r.fun)
    row = softmax(result.x[STATES * width:])
    return Fit("mixture_history", result.x[:STATES * width].reshape(STATES, width), np.tile(row, (STATES, 1)),
               np.full(STATES, 1 / STATES), np.zeros(STATES), float(result.fun), bool(result.success),
               {"start_objectives": [float(r.fun) for r in results]})


def _bias_loss(theta: np.ndarray, x: np.ndarray, data: Design) -> tuple[float, np.ndarray]:
    width = x.shape[2]
    beta, offsets = theta[:width], theta[width:width + STATES]
    transition = softmax(theta[width + STATES:].reshape(STATES, STATES), axis=1)
    p, emission = _emission((x @ beta)[:, :, None] + offsets, data)
    loglik, gamma, counts, _ = hmm(emission, transition, np.full(STATES, 1 / STATES), data.live)
    residual = gamma * (p - data.y[:, :, None]) * data.committed[:, :, None]
    pseudo = counts + 0.1  # the same weak prior on each transition row as the switching model
    loss = -loglik + 0.5 * beta @ beta + 0.5 * offsets @ offsets - 0.1 * np.sum(np.log(transition))
    gradient = np.r_[np.einsum("ts,tsp->p", residual.sum(2), x) + beta, residual.sum((0, 1)) + offsets,
                     (transition * pseudo.sum(1)[:, None] - pseudo).ravel()]
    return float(loss), gradient


def fit_bias_switching(data: Design, maxiter: int = 500) -> Fit:
    """One shared set of weights and three lasting states that differ only by a number added to the log-odds."""
    x = _predictors(data, "bias_switching_history")
    width = x.shape[2]
    glm, sticky = _glm(x, data, maxiter), np.log(0.97 * np.eye(STATES) + 0.01)
    results = [minimize(_bias_loss, np.r_[glm, 0.0, -strength, strength, sticky.ravel()], args=(x, data), jac=True,
                        method="L-BFGS-B", options=OPTIONS | {"maxiter": maxiter}) for strength in (0.5, 1.5)]
    result = min(results, key=lambda r: r.fun)
    return Fit("bias_switching_history", result.x[None, :width], softmax(result.x[width + STATES:].reshape(STATES, STATES), axis=1),
               np.full(STATES, 1 / STATES), result.x[width:width + STATES], float(result.fun), bool(result.success),
               {"start_objectives": [float(r.fun) for r in results]})


def _describe(fitted: Fit) -> dict[str, float]:
    """How long the states of a fitted switching model last and how far they differ, over states used at least 5% of the time."""
    occupancy = _stationary(fitted.transition)
    used = occupancy >= 0.05
    dwell = 1 / np.clip(1 - np.diag(fitted.transition), 1e-6, None)
    beta, levels = fitted.beta[used], len(CONTRASTS)
    spread = lambda values: float(np.ptp(values))  # noqa: E731
    return {"states_used": int(used.sum()), "mean_dwell_trials": float(occupancy[used] @ dwell[used] / occupancy[used].sum()),
            "sensitivity_range": spread((beta[:, levels - 1] - beta[:, 0]) / 2), "side_bias_range": spread(beta[:, :levels].mean(1)),
            "repeat_after_reward_range": spread(beta[:, levels + 1]), "repeat_after_error_range": spread(beta[:, levels + 2])}


def score(data: Sessions, maxiter: int, models: tuple[str, ...] = MODELS) -> dict[str, object]:
    """Cross-fitted held-out loss per committed trial on alternating sessions, as in the within-animal comparison."""
    full, count = design(data), len(data.length)
    halves = [np.arange(0, count, 2), np.arange(1, count, 2)]
    committed = int(full.committed.sum())
    totals, converged, states, drift = dict.fromkeys(models, 0.0), {m: [] for m in models}, [], []
    for train, test in (halves, halves[::-1]):
        fitting, scoring, fits = _subset(full, train, data.length), _subset(full, test, data.length), {}
        for model in models:
            if model == "mixture_history":
                fits[model] = fit_mixture(fitting, fits["switching_history"], maxiter)
            elif model == "bias_switching_history":
                fits[model] = fit_bias_switching(fitting, maxiter)
            else:
                fits[model] = fit(fitting, model, maxiter=maxiter)
            totals[model] += float(np.nansum(predict(scoring, fits[model])))
            converged[model].append(fits[model].converged)
        if "switching_history" in fits:
            states.append(_describe(fits["switching_history"]))
        if "drift_history" in fits:
            drift.append(fits["drift_history"].extra)
    out: dict[str, object] = {"sessions": count, "trials": committed, "nll": {m: totals[m] / committed for m in models},
                              "converged": {m: bool(all(converged[m])) for m in models}}
    if states:
        out["states"] = {key: float(np.mean([s[key] for s in states])) for key in states[0]}
    if drift:
        out["drift"] = {key: float(np.mean([d[key] for d in drift])) for key in ("rho", "sd")}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic players with known properties
# ---------------------------------------------------------------------------------------------------------------------

def simulate(schedule: Sessions, target: np.ndarray, rng: np.random.Generator, player: str) -> Sessions:
    """A synthetic player on a real schedule. All four have trial history; none omits.

    `history_only` and `drift_and_history` are the players of the agent-fingerprint check. `sensitivity_states` moves
    between two lasting states, one that uses the stimulus and one that ignores it. `form_only` has nothing slow: its
    history is three times the usual strength, falls with the strength of the current contrast, and a fixed share of its
    choices are random guesses.
    """
    if player in ("history_only", "drift_and_history"):
        return simulate_player(schedule, target, rng, player == "drift_and_history")[0]
    if player not in PLAYERS:
        raise ValueError(f"Unknown player {player}")
    sessions, trials = schedule.contrast.shape
    live = np.arange(trials)[None, :] < schedule.length[:, None]
    contrast = schedule.contrast
    sensitivity, constant = float(np.exp(rng.normal(0, 0.2))), float(rng.normal(0, 0.4))
    weights = history_weights(1.0) * float(np.exp(rng.normal(0, 0.4)))
    sensory = sensitivity * 4 * np.sign(contrast) * np.sqrt(np.abs(contrast))
    block = 0.4 * np.sign(np.round(schedule.prior - 0.5, 6))
    states = player == "sensitivity_states"
    low = rng.random(sessions) < (1 - STAY[0]) / (2 - STAY.sum())  # start from the long-run share of the low state
    choice, correct, run = np.zeros_like(contrast), np.zeros_like(contrast), np.zeros(sessions, dtype=int)
    for t in range(trials):
        past = np.zeros(sessions)
        for lag in range(1, min(LAGS, t) + 1):
            signed = choice[:, t - lag] * (run >= lag)
            past = past + signed * np.where(correct[:, t - lag] == 1, weights[2 * (lag - 1)], weights[2 * (lag - 1) + 1])
        if t:
            weak = choice[:, t - 1] * (run >= 1) * (np.abs(contrast[:, t - 1]) <= WEAK)
            past = past + weak * np.where(correct[:, t - 1] == 1, weights[2 * LAGS], weights[2 * LAGS + 1])
        if states:
            p = 1 / (1 + np.exp(-(constant + block[:, t] + np.where(low, LOW_GAIN, 1.0) * sensory[:, t] + past)))
            low = np.where(rng.random(sessions) < STAY[low.astype(int)], low, ~low)
        else:
            z = constant + block[:, t] + sensory[:, t] + FORM_HISTORY * (1 - np.abs(contrast[:, t])) * past
            p = GUESS / 2 + (1 - GUESS) / (1 + np.exp(-z))
        chosen = np.where(rng.random(sessions) < p, 1.0, -1.0)
        choice[:, t], correct[:, t] = chosen * live[:, t], (chosen == target[:, t]) * live[:, t]
        run = np.where(live[:, t], run + 1, 0)
    return Sessions(contrast, schedule.prior, choice, correct, schedule.length)


# ---------------------------------------------------------------------------------------------------------------------
# Readings
# ---------------------------------------------------------------------------------------------------------------------

def unit_reading(parts: dict[str, str]) -> str:
    """One reading from the readings of the four gains; the first rule that applies.

    Side-bias states alone can gain from a slow state that is not a side bias, so a side bias is read only when the
    full switching model adds nothing beyond them.
    """
    total, persistence, side_bias, beyond = (parts[name] for name in READ)
    if side_bias == "present" and beyond == "absent":
        return "slow side bias"
    if persistence == "present" and beyond == "present":
        return "slow state, more than a side bias"
    if total == "absent" and persistence != "present" and side_bias != "present":
        return "no gain"
    if (total, persistence, side_bias) == ("present", "absent", "absent"):
        return "form only"
    return "unresolved"


def read_unit(animals: list[dict], rng: np.random.Generator, resamples: int, level: float = LEVEL) -> dict[str, object]:
    """Every quantity of one cohort with its interval over agent-animals, and the cohort's reading."""
    gains = {name: np.array([a["nll"][before] - a["nll"][after] for a in animals])
             for name, (before, after) in QUANTITIES.items() if all(m in animals[0]["nll"] for m in (before, after))}
    quantities = {}
    for name, values in gains.items():
        means = values[rng.integers(len(values), size=(resamples, len(values)))].mean(1)
        low, high = (float(v) for v in np.quantile(means, [(1 - level) / 2, (1 + level) / 2]))
        quantities[name] = {"animals": len(values), "mean": float(values.mean()), "interval": [low, high],
                            "animals_positive": int((values > 0).sum())}
        if name in READ:
            quantities[name]["reading"] = "present" if low > DELTA else "absent" if high < DELTA else "unresolved"
    return {"quantities": quantities, "reading": unit_reading({name: quantities[name]["reading"] for name in READ})}


def shared(readings: list[str], needed: int = 4) -> str:
    """The reading shared by at least `needed` seeds, otherwise "mixed"."""
    reading, count = Counter(readings).most_common(1)[0]
    return reading if count >= needed else "mixed"


def identify(as_run: str, lesions: dict[str, str]) -> str:
    """A cause is named only when the agent as run shows something and exactly one lesion removes it."""
    if as_run == "no gain":
        return "nothing to explain"
    if as_run not in READINGS[:2] + ("form only",):
        return "no cause named: the agent as run has no clear reading"
    removed = [name for name, reading in lesions.items() if reading == "no gain"]
    if len(removed) == 1:
        return f"identified: {removed[0]}"
    return "no cause named: " + ("no lesion removes the gain" if not removed else "several lesions remove the gain")
