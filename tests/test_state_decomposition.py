from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from eval.agent_fingerprints import session_schedule, targets
from eval.state_decomposition import (MODELS, PLAYERS, _bias_loss, _mixture_loss, fit_bias_switching, fit_mixture, identify,
                                      read_unit, score, shared, simulate, unit_reading)
from eval.within_animal import STATES, _predictors, design, fit, pad, predict
from scripts import agent_state_fingerprints as fingerprints
from scripts.state_decomposition import UNITS, check_gate, forget, make, play_unit, summarize, unit_summary


def _data(seed: int = 0, lengths: tuple[int, ...] = (70, 60, 80, 65)):
    rng = np.random.default_rng(seed)
    sessions = []
    for n in lengths:
        contrast = rng.choice([-1.0, -0.25, -0.0625, 0.0, 0.125, 1.0], n)
        prior = np.repeat(rng.choice([0.2, 0.5, 0.8], n // 15 + 1), 15)[:n]
        side = np.where(contrast != 0, np.sign(contrast), rng.choice([-1.0, 1.0], n))
        choice = np.where(rng.random(n) < 0.8, side, -side) * (rng.random(n) > 0.05)
        sessions.append({"contrast": contrast, "prior": prior, "choice": choice, "correct": (choice == side).astype(float)})
    return pad(sessions)


def _slope(loss, theta: np.ndarray, x: np.ndarray, data, step: float = 1e-6) -> np.ndarray:
    out = np.empty_like(theta)
    for i in range(len(theta)):
        shift = np.zeros_like(theta)
        shift[i] = step
        out[i] = (loss(theta + shift, x, data)[0] - loss(theta - shift, x, data)[0]) / (2 * step)
    return out


def test_new_losses_have_the_gradients_they_report() -> None:
    data, rng = design(_data()), np.random.default_rng(1)
    x = _predictors(data, "mixture_history")
    width = x.shape[2]
    mixture = 0.3 * rng.standard_normal(STATES * width + STATES)
    assert np.allclose(_mixture_loss(mixture, x, data)[1], _slope(_mixture_loss, mixture, x, data), atol=1e-4)
    bias = 0.3 * rng.standard_normal(width + STATES + STATES * STATES)
    assert np.allclose(_bias_loss(bias, x, data)[1], _slope(_bias_loss, bias, x, data), atol=1e-4)


def test_mixture_cannot_persist_and_bias_states_share_their_weights() -> None:
    data = design(_data())
    switching = fit(data, "switching_history", maxiter=60)
    mixture = fit_mixture(data, switching, maxiter=60)
    assert np.allclose(mixture.transition, mixture.transition[0]) and mixture.beta.shape == switching.beta.shape
    assert len(mixture.extra["start_objectives"]) == 3 and mixture.objective == min(mixture.extra["start_objectives"])
    bias = fit_bias_switching(data, maxiter=60)
    assert bias.beta.shape == (1, data.x.shape[2] + data.h.shape[2]) and bias.offsets.shape == (STATES,)
    assert np.allclose(bias.transition.sum(1), 1)
    for fitted in (mixture, bias):
        loss = predict(data, fitted)
        assert np.isfinite(loss[data.committed]).all() and np.isnan(loss[~data.committed]).all()


def test_score_covers_every_model_and_describes_the_switching_states() -> None:
    out = score(_data(), maxiter=40)
    assert set(out["nll"]) == set(out["converged"]) == set(MODELS)
    assert all(np.isfinite(v) and v > 0 for v in out["nll"].values())
    assert 1 <= out["states"]["states_used"] <= STATES and out["states"]["mean_dwell_trials"] >= 1
    assert set(out["drift"]) == {"rho", "sd"}
    assert set(score(_data(), maxiter=40, models=("history", "switching_history"))["nll"]) == {"history", "switching_history"}


@pytest.mark.parametrize("player", list(PLAYERS))
def test_synthetic_players_commit_every_trial_and_repeat_with_their_seed(player: str) -> None:
    data = _data(lengths=(80, 70, 90))
    target = targets(data, np.random.default_rng(3))
    played = simulate(data, target, np.random.default_rng(4), player)
    live = np.arange(data.contrast.shape[1])[None, :] < data.length[:, None]
    assert (played.choice[live] != 0).all() and not played.choice[~live].any()
    assert np.array_equal(played.correct[live] == 1, played.choice[live] == target[live])
    assert np.array_equal(played.choice, simulate(data, target, np.random.default_rng(4), player).choice)


def test_unknown_player_is_refused() -> None:
    data = _data()
    with pytest.raises(ValueError):
        simulate(data, targets(data, np.random.default_rng(0)), np.random.default_rng(0), "mouse")


def test_unit_reading_applies_the_first_rule_that_fits() -> None:
    names = ("total", "persistence", "side_bias", "beyond_side_bias")
    read = lambda *parts: unit_reading(dict(zip(names, parts, strict=True)))  # noqa: E731
    assert read("present", "present", "present", "absent") == "slow side bias"
    assert read("present", "present", "present", "present") == "slow state, more than a side bias"
    assert read("present", "present", "absent", "present") == "slow state, more than a side bias"
    assert read("absent", "absent", "absent", "absent") == read("absent", "unresolved", "unresolved", "unresolved") == "no gain"
    assert read("present", "absent", "absent", "absent") == read("present", "absent", "absent", "present") == "form only"
    assert read("present", "present", "present", "unresolved") == read("present", "unresolved", "absent", "present") == "unresolved"
    assert read("absent", "absent", "present", "unresolved") == read("unresolved", "absent", "absent", "absent") == "unresolved"


def _animals(total: float, persistence: float, side_bias: float, spread: float = 1e-4, n: int = 43) -> list[dict]:
    rng = np.random.default_rng(0)
    noise = lambda: spread * rng.standard_normal()  # noqa: E731
    return [{"nll": {"history": 0.5, "switching_history": 0.5 - total + noise(), "mixture_history": 0.5 - total + persistence + noise(),
                     "bias_switching_history": 0.5 - side_bias + noise(), "drift_history": 0.5},
             "converged": dict.fromkeys(MODELS, True), "states": {"states_used": 2.0}, "drift": {"rho": 0.9, "sd": 0.001}}
            for _ in range(n)]


def test_read_unit_reads_each_gain_against_delta() -> None:
    rng = np.random.default_rng(0)
    form = read_unit(_animals(0.005, 0.0, 0.0), rng, 500)
    assert form["reading"] == "form only" and form["quantities"]["total"]["reading"] == "present"
    assert np.isclose(form["quantities"]["mixture"]["mean"] + form["quantities"]["persistence"]["mean"], form["quantities"]["total"]["mean"])
    assert "reading" not in form["quantities"]["mixture"] and "reading" not in form["quantities"]["drift"]
    assert read_unit(_animals(0.005, 0.004, 0.0), rng, 500)["reading"] == "slow state, more than a side bias"
    assert read_unit(_animals(0.005, 0.004, 0.002), rng, 500)["reading"] == "slow state, more than a side bias"
    assert read_unit(_animals(0.005, 0.004, 0.005), rng, 500)["reading"] == "slow side bias"
    assert read_unit(_animals(0.0, 0.0, 0.0), rng, 500)["reading"] == "no gain"
    assert read_unit(_animals(0.0012, 0.0, 0.0, spread=5e-3), rng, 500)["reading"] == "unresolved"


def test_shared_reading_needs_four_of_five_seeds() -> None:
    assert shared(["no gain"] * 4 + ["unresolved"]) == "no gain"
    assert shared(["no gain"] * 3 + ["form only"] * 2) == "mixed"


def test_a_cause_is_named_only_when_exactly_one_lesion_removes_the_gain() -> None:
    assert identify("form only", {"a": "no gain", "b": "form only"}) == "identified: a"
    assert identify("form only", {"a": "no gain", "b": "no gain"}).endswith("several lesions remove the gain")
    assert identify("slow side bias", {"a": "unresolved"}).endswith("no lesion removes the gain")
    assert identify("no gain", {"a": "no gain"}) == "nothing to explain"
    assert identify("mixed", {"a": "no gain"}).startswith("no cause named")
    assert identify("no reading: a run condition was not met", {"a": "no gain"}).endswith("no clear reading")


def test_gate_requires_each_player_to_be_read_as_built() -> None:
    good = {name: {"reading": reading} for name, reading in PLAYERS.items()}
    assert check_gate(good, dict(PLAYERS))
    assert not check_gate(good | {"form_only": {"reading": "no gain"}}, dict(PLAYERS))
    assert not check_gate(good | {"sensitivity_states": {"reading": "slow side bias"}}, dict(PLAYERS))
    assert not check_gate(good | {"history_only": {"reading": "unresolved"}}, dict(PLAYERS))


def test_forget_restarts_the_carried_state_and_fixes_the_position() -> None:
    seen = []
    model = SimpleNamespace(init_state=lambda: "fresh", forward=lambda x, state, **kwargs: seen.append((x, state, kwargs)))
    trainer = SimpleNamespace(model=model, _features_from_trial=lambda *values: values)
    forget(trainer)
    trainer.model.forward("x", "carried", plastic_state=1)
    assert seen == [("x", "fresh", {"plastic_state": 1})]
    assert trainer._features_from_trial(0.25, 1.0, 1.0, 1.0, 0.9) == (0.25, 1.0, 1.0, 1.0, 0.5)


@pytest.fixture
def saved_sticky(tmp_path, monkeypatch):
    path = tmp_path / "sticky.json"
    hyper = {"learning_rate": 0.05, "weight_decay": 0.0, "temperature": 1.0, "sample_actions": False, "side_bias": 0.0, "lapse_high": 0.0}
    path.write_text(json.dumps({"agent": {"version": "0.1.0", "hyperparams": hyper, "weights": [4.0, 0.05, 0.06]}}))
    monkeypatch.setattr(fingerprints, "STICKY", path)
    return np.array([4.0, 0.05, 0.06])


def test_sticky_lesions_change_only_the_start_and_the_learning_step(tmp_path, saved_sticky) -> None:
    data = _data(lengths=(40, 40))
    schedule = session_schedule(data, targets(data, np.random.default_rng(0)), 0)
    weights = {}
    for unit in ("sticky_glm", "sticky_glm_trained_start", "sticky_glm_frozen"):
        player = make(unit, 42, tmp_path / unit, fingerprints._make)
        before = player.learner.weights.copy()
        player.play(schedule, 7)
        weights[unit] = (before, player.learner.weights.copy())
    assert not weights["sticky_glm"][0].any() and weights["sticky_glm"][1].any()
    assert np.array_equal(weights["sticky_glm_trained_start"][0], saved_sticky)
    assert not np.array_equal(weights["sticky_glm_trained_start"][1], saved_sticky)
    assert np.array_equal(weights["sticky_glm_frozen"][0], saved_sticky) and np.array_equal(weights["sticky_glm_frozen"][1], saved_sticky)


def test_flagship_lesions_set_one_thing_each() -> None:
    def build(agent, seed, work):
        config = SimpleNamespace(inject_win_tendency=0.3, inject_lose_tendency=0.15, lapse_rate=0.05)
        model = SimpleNamespace(init_state=lambda: "fresh", forward=lambda x, state, **kwargs: state)
        return SimpleNamespace(trainer=SimpleNamespace(config=config, model=model, _features_from_trial=lambda *values: values))

    values = lambda unit: vars(make(unit, 42, None, build).trainer.config)  # noqa: E731
    assert values("flagship") == {"inject_win_tendency": 0.3, "inject_lose_tendency": 0.15, "lapse_rate": 0.05}
    assert values("flagship_no_history") == {"inject_win_tendency": 0.0, "inject_lose_tendency": 0.0, "lapse_rate": 0.05}
    assert values("flagship_no_guesses") == {"inject_win_tendency": 0.3, "inject_lose_tendency": 0.15, "lapse_rate": 0.0}
    forgetful = make("flagship_no_carried_state", 42, None, build).trainer
    assert forgetful.model.forward("x", "carried") == "fresh" and vars(forgetful.config) == values("flagship")
    assert {lesion for _, lesion in UNITS.values()} == {None, "trained_start", "frozen", "no_history", "no_guesses", "no_carried_state"}


def test_play_unit_uses_the_earlier_runner_and_leaves_it_as_it_was(tmp_path, saved_sticky) -> None:
    data = _data(lengths=(30, 25))
    target, build = targets(data, np.random.default_rng(0)), fingerprints._make
    played = play_unit("sticky_glm_frozen", 42, 0, data, target, tmp_path / "work")
    live = np.arange(data.contrast.shape[1])[None, :] < data.length[:, None]
    assert fingerprints._make is build and (played["choice"][live] != 0).all()
    again = play_unit("sticky_glm_frozen", 42, 0, data, target, tmp_path / "work")
    assert np.array_equal(played["choice"], again["choice"])


def test_summary_names_a_cause_and_distrusts_a_noisy_negative_reference() -> None:
    plan = {"units": {unit: list(spec) for unit, spec in UNITS.items()}, "seeds": [1, 2, 3, 4, 5], "seeds_needed": 4, "seed": 0,
            "resamples": 300, "level": 0.99, "delta": 0.001, "minimum_accuracy": 0.8, "status": "test",
            "quantities": {"total": 0, "mixture": 0, "persistence": 0, "side_bias": 0, "beyond_side_bias": 0, "drift": 0},
            "negative_references": ["bayes_observer", "sticky_glm_frozen"]}
    gains = {"sticky_glm": (0.007, 0.006, 0.0), "sticky_glm_trained_start": (0.006, 0.005, 0.0), "flagship": (0.003, 0.0, 0.0),
             "flagship_no_guesses": (0.003, 0.0, 0.0), "flagship_no_carried_state": (0.003, 0.0, 0.0)}
    analyses = {f"{unit}_seed{seed}": {"animals": _animals(*gains.get(unit, (0.0, 0.0, 0.0))), "accuracy": 0.97}
                for unit in UNITS for seed in plan["seeds"]}
    result = summarize(plan, analyses)
    assert result["table"]["sticky_glm"] == "slow state, more than a side bias" and result["table"]["flagship"] == "form only"
    assert result["causes"] == {"sticky_glm": "identified: sticky_glm_frozen", "flagship": "identified: flagship_no_history"}
    assert result["readings_trusted"] and not result["negative_references_not_quiet"]

    analyses |= {f"bayes_observer_seed{seed}": {"animals": _animals(0.005, 0.0, 0.0), "accuracy": 0.99} for seed in plan["seeds"]}
    assert summarize(plan, analyses)["negative_references_not_quiet"] == ["bayes_observer"]
    weak = unit_summary(plan, {"animals": _animals(0.005, 0.0, 0.0), "accuracy": 0.5}, np.random.default_rng(0))
    assert weak["reading"] == "no reading: a run condition was not met"
