from __future__ import annotations

import numpy as np
import pytest

from envs import ibl_2afc
from envs.ibl_2afc import ACTION_LEFT, ACTION_NO_OP, ACTION_RIGHT, IBL2AFCConfig, IBL2AFCEnv
from eval.agent_fingerprints import (agent_reading, read_fingerprints, read_records, session_schedule,
                                     simulate_player, targets)
from eval.within_animal import pad
from scripts.agent_state_fingerprints import check_gate, play_animal, replaying

RANGES = {"state_drift": {"low": 0.006, "high": 0.035}, "state_switching": {"low": 0.001, "high": 0.026},
          "history_drift": {"low": 0.003, "high": 0.019}, "history_switching": {"low": 0.002, "high": 0.020},
          "p1_congruence": {"low": -0.170, "high": 0.014}, "p2_magnitude": {"low": -0.006, "high": 0.398}}


def _data(seed: int = 0, lengths: tuple[int, ...] = (60, 45)):
    rng = np.random.default_rng(seed)
    sessions = []
    for n in lengths:
        contrast = rng.choice([-1.0, -0.25, 0.0, 0.0, 0.125, 1.0], n)
        prior = np.repeat(rng.choice([0.2, 0.5, 0.8], n // 15 + 1), 15)[:n]
        choice = rng.choice([-1.0, 1.0, 0.0], n, p=[0.45, 0.45, 0.10])
        side = np.where(contrast != 0, np.sign(contrast), rng.choice([-1.0, 1.0], n))
        sessions.append({"contrast": contrast, "prior": prior, "choice": choice, "correct": (choice == side).astype(float)})
    return pad(sessions)


def _play(schedule, actions, tmp_path):
    env = IBL2AFCEnv(IBL2AFCConfig(trials_per_episode=len(schedule), schedule=schedule, log_path=tmp_path / "log.ndjson"))
    _, info = env.reset(seed=1)
    terminated = False
    while not terminated:
        act = info["phase"] == "response" and info["phase_step"] == 0
        _, _, terminated, _, info = env.step(actions[int(info["trial_index"])] if act else ACTION_NO_OP)
    env.close()
    return read_records(tmp_path / "log.ndjson")


def test_replay_presents_the_schedule_and_rewards_its_target(tmp_path) -> None:
    schedule = ((1.0, 0.5, 1), (-0.25, 0.8, -1), (0.0, 0.2, -1), (0.0, 0.8, 1), (0.125, 0.8, 1))
    records = _play(schedule, [ACTION_RIGHT, ACTION_RIGHT, ACTION_LEFT, ACTION_LEFT, ACTION_NO_OP], tmp_path)
    assert [r["stimulus"]["contrast"] for r in records] == [s[0] for s in schedule]
    assert [r["block_prior"]["p_right"] for r in records] == [s[1] for s in schedule]
    assert [r["correct"] for r in records] == [True, False, True, False, False]
    assert records[2]["stimulus"]["side"] == "none" and records[4]["action"] == "no-op"


def test_replay_rejects_a_schedule_that_cannot_be_played() -> None:
    with pytest.raises(ValueError):
        IBL2AFCConfig(trials_per_episode=3, schedule=((1.0, 0.5, 1),))
    with pytest.raises(ValueError):
        IBL2AFCConfig(trials_per_episode=1, schedule=((1.0, 0.5, -1),))


def test_sampling_is_unchanged_without_a_schedule() -> None:
    def contrasts() -> list[float]:
        env = IBL2AFCEnv(IBL2AFCConfig(trials_per_episode=20))
        _, info = env.reset(seed=7)
        seen, terminated = [], False
        while not terminated:
            if info["phase"] == "response" and info["phase_step"] == 0:
                seen.append(float(env._stimulus["contrast"]))  # noqa: SLF001
            _, _, terminated, _, info = env.step(ACTION_LEFT)
        return seen

    first = contrasts()
    assert first == contrasts() and len(set(first)) > 2


def test_targets_follow_contrast_then_the_animals_outcome() -> None:
    data = _data()
    target = targets(data, np.random.default_rng(3))
    live = np.arange(data.contrast.shape[1])[None, :] < data.length[:, None]
    shown = live & (data.contrast != 0)
    assert np.array_equal(target[shown], np.sign(data.contrast[shown]))
    guessed = live & (data.contrast == 0) & (data.choice != 0)
    assert np.array_equal(target[guessed] == data.choice[guessed], data.correct[guessed] == 1)
    assert set(np.unique(target[live])) <= {-1, 1} and not target[~live].any()


def test_scripted_player_round_trips_through_replay_and_logging(tmp_path) -> None:
    data = _data()
    target = targets(data, np.random.default_rng(3))
    played = play_animal("scripted", 5, 0, data, target, tmp_path / "work", keep=tmp_path / "kept.ndjson.gz")
    live = np.arange(data.contrast.shape[1])[None, :] < data.length[:, None]
    assert played["choice"].shape == data.contrast.shape and (tmp_path / "kept.ndjson.gz").exists()
    assert np.array_equal(played["correct"][live] == 1, played["choice"][live] == target[live])
    assert np.isfinite(played["rt"][live & (played["choice"] != 0)]).all() and np.isnan(played["rt"][~live]).all()
    assert len(session_schedule(data, target, 1)) == data.length[1]


def test_replaying_swaps_the_configuration_only_inside_the_block() -> None:
    schedule = ((1.0, 0.5, 1), (0.0, 0.5, -1))
    with replaying(ibl_2afc, schedule):
        config = ibl_2afc.IBL2AFCConfig(trials_per_episode=2)
        assert config.schedule == schedule and isinstance(config, IBL2AFCConfig)
    assert ibl_2afc.IBL2AFCConfig is IBL2AFCConfig and IBL2AFCConfig(trials_per_episode=2).schedule is None


def test_synthetic_player_commits_every_trial_against_the_fixed_targets() -> None:
    data = _data(lengths=(80, 70, 90))
    target = targets(data, np.random.default_rng(3))
    played, rt = simulate_player(data, target, np.random.default_rng(4), state=True, rt_effect=(-0.1, 0.2))
    live = np.arange(data.contrast.shape[1])[None, :] < data.length[:, None]
    assert (played.choice[live] != 0).all() and not played.choice[~live].any()
    assert np.array_equal(played.correct[live] == 1, played.choice[live] == target[live])
    assert np.isfinite(rt[live]).all() and np.isnan(rt[~live]).all()


def _read(score: dict[str, float], state: dict[str, float] | None, spread: float = 1e-4):
    rng = np.random.default_rng(0)
    cohort = lambda mean: mean + spread * rng.standard_normal(43)  # noqa: E731
    gains = {name: cohort(score.get(name, 0.0)) for name in ("state_drift", "state_switching", "history_drift", "history_switching")}
    values = None if state is None else {name: cohort(mean) for name, mean in state.items()}
    return {name: value["reading"] for name, value in read_fingerprints(gains, values, RANGES, rng, 500).items()}


def test_readings_separate_present_absent_opposite_and_size() -> None:
    mouse = _read({"state_drift": 0.018, "state_switching": 0.012, "history_drift": 0.010, "history_switching": 0.011},
                  {"p1_congruence": -0.07, "p2_magnitude": 0.18})
    assert set(mouse.values()) == {"present, mouse-sized"}

    state = {"state_drift": 0.018, "state_switching": 0.012}
    flat = _read(state, {"p1_congruence": 0.0, "p2_magnitude": 0.0})
    assert flat["f2_history_beyond_state"] == flat["f3_congruence"] == flat["f4_magnitude"] == "absent"
    stateless = _read({}, {"p1_congruence": -0.07, "p2_magnitude": 0.18})  # a regression on a flat estimate is not read
    assert stateless["f1_state_beyond_history"] == "absent"
    assert stateless["f3_congruence"] == stateless["f4_magnitude"] == "not applicable: no state detected"

    odd = _read({"state_drift": 0.10, "state_switching": 0.0, "history_drift": 0.0015, "history_switching": 0.0015},
                {"p1_congruence": 0.07, "p2_magnitude": 0.50})
    assert odd == {"f1_state_beyond_history": "present, too strong", "f2_history_beyond_state": "present, too weak",
                   "f3_congruence": "opposite", "f4_magnitude": "present, too strong"}

    assert _read({"history_drift": 0.01}, None)["f2_history_beyond_state"] == "unresolved"  # one contrast of two
    assert _read({"state_drift": -0.01, "state_switching": -0.01}, None)["f1_state_beyond_history"] == "opposite"
    assert _read(state, {"p1_congruence": -0.3, "p2_magnitude": 0.0})["f3_congruence"] == "present, too strong"
    silent = _read(state, None)
    assert silent["f3_congruence"] == silent["f4_magnitude"] == "not applicable: response times do not vary"
    assert _read({"state_drift": 0.0012}, None, spread=5e-3)["f1_state_beyond_history"] == "unresolved"


def test_agent_reading_needs_four_of_five_seeds() -> None:
    assert agent_reading(["absent"] * 4 + ["unresolved"]) == "absent"
    assert agent_reading(["absent"] * 3 + ["unresolved"] * 2) == "mixed"


def test_gate_requires_history_alone_to_stay_quiet_and_a_planted_state_to_be_found() -> None:
    def player(f1: str, f2: str, f3: str, f4: str) -> dict:
        names = ("f1_state_beyond_history", "f2_history_beyond_state", "f3_congruence", "f4_magnitude")
        return {"fingerprints": {name: {"reading": reading} for name, reading in zip(names, (f1, f2, f3, f4), strict=True)}}

    quiet = player("absent", "present, mouse-sized", "not applicable: no state detected", "not applicable: no state detected")
    loud = player("present, mouse-sized", "present, too weak", "present, mouse-sized", "present, too weak")
    assert check_gate({"history_only": quiet, "drift_and_history": loud})
    assert not check_gate({"history_only": player("present, too weak", "present, mouse-sized", "absent", "absent"), "drift_and_history": loud})
    assert not check_gate({"history_only": quiet, "drift_and_history": player("present, mouse-sized", "present, mouse-sized", "unresolved", "absent")})
