# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-10-10
# Author:  JC Stinson III (LifeHackerIII)
# Usage:
#   - 2026-10-10: Generated this entire file: tests for config loading and
#     validation (plan "Verification": config, derived gamma).
#   - 2026-10-14: Added tests for the built pbrs_ball_acquisition term and the
#     non-negative shaping coef check, and a test that the PBRS ablation config
#     differs from the survival-only control config only in the reward.
#   - 2026-11-01: Added a test that saved configs without run.env load as the
#     mock while new configs default to PyBullet (backlog task 3).
#   - 2026-11-07: The reset options now include max_ball_dist, drill_radius,
#     pass_distance and catch_start_mix; free_speed_factor must be in (0, 1];
#     the passing_drill scenario. Pylint cleanup: wrapped lines over 100
#     characters; no behaviour change. (Austin Beinder)
#   - 2026-11-23: The deferred kick_enabled case runs on the mock: kicking
#     is built on PyBullet, now the default env. (Austin Beinder)
#   - 2026-11-24: The soccer kickoff layout reset options. (Austin Beinder)
#   - 2026-11-25: Citation cleanup (backlog task 9): one Usage entry per PR,
#     oldest first; folded the function-level citations into this header; added
#     the module docstring; no behaviour change.
#   - 2026-11-28: Removed a repeated 11-23 entry left by the soccer merges.
#     Usage entries put in date order.
#   - 2026-12-05: The mirror_share reset option (self-play), and the
#     halfway-line formation's options. (Austin Beinder)
# ==============================================================================
"""Tests for config loading and validation (marl/common/config.py).

Strict TOML loading, the derived discount factor, the reward and shaping-term options, the reset
options, the scenarios, and saved configs from before run.env existed (they load as the mock).
"""

import dataclasses
from pathlib import Path

import pytest

from marl.common.config import (
    Config,
    config_from_dict,
    config_to_dict,
    load_config,
    saved_config_from_dict,
    with_overrides,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
GOTO = {"shared": {"scenario": "goto_target", "n_red": 0}, "rl": {"reward": {"base": "goto_target"}}}
DRILL = {  # AI GENERATED (2026-11-08)
    "shared": {"scenario": "passing_drill", "n_blue": 3},
    "rl": {"kick_enabled": True, "reward": {"base": "passing_drill"}},
    "run": {"env": "pybullet"},
}


# --- Expected input ----------------------------------------------------------
def test_defaults_are_valid():
    cfg = config_from_dict({})
    assert cfg == Config()
    assert cfg.shared.n_blue == 1 and cfg.shared.n_red == 1
    assert cfg.shared.start.start_mix == 0.5


def test_derived_gamma_defaults_to_0_99():
    cfg = config_from_dict({})
    assert cfg.shared.dt_control == pytest.approx(0.05)
    assert cfg.gamma == pytest.approx(0.99)


def test_gamma_follows_control_k():
    # Halving control_k halves dt, so 1 - gamma halves too (gamma counts steps, #19).
    cfg = config_from_dict({"shared": {"control_k": 6}})
    assert cfg.gamma == pytest.approx(0.995)


@pytest.mark.parametrize("name", ["keepaway_1v1.toml", "goto_target.toml"])
def test_shipped_config_files_load(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.gamma == pytest.approx(0.99)


def test_keepaway_file_equals_defaults():
    # The file documents every default; drift between the two would be confusing.
    assert load_config(CONFIGS / "keepaway_1v1.toml") == Config()


def test_int_accepted_for_float_field():
    cfg = config_from_dict({"shared": {"max_speed": 3}})
    assert cfg.shared.max_speed == 3.0 and isinstance(cfg.shared.max_speed, float)


def test_round_trip_and_overrides():
    cfg = config_from_dict(GOTO)
    assert config_from_dict(config_to_dict(cfg)) == cfg
    cfg2 = with_overrides(cfg, {"run": {"seed": 7}})
    assert cfg2.run.seed == 7 and cfg2.shared == cfg.shared


def test_reset_options_match_icd_keys():
    opts = config_from_dict({}).shared.start.to_reset_options()
    assert set(opts) == {"start_mix", "require_blue_closer", "min_clearance", "min_red_ball_dist",
                         "max_ball_dist",  # AI GENERATED (max_ball_dist)
                         "drill_radius", "pass_distance",  # AI GENERATED (2026-11-08, 2026-11-09)
                         "catch_start_mix",  # AI GENERATED (2026-11-11)
                         # AI GENERATED (2026-11-24): soccer kickoff layouts
                         "soccer_start_mix", "ball_spot_weights", "red_ball_share",
                         "near_ball_dist", "opponent_ball_dist", "upfield_share",
                         "mirror_share",  # AI GENERATED (2026-12-05: self-play)
                         # AI GENERATED (2026-12-08): the halfway-line formation
                         "formation_share", "formation_distance", "formation_spacing",
                         "formation_ball_offset", "formation_jitter"}


def test_catch_start_mix_must_be_a_share():  # AI GENERATED (2026-11-11)
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="catch_start_mix"):
            config_from_dict({"shared": {"start": {"catch_start_mix": bad}}})


### AI GENERATED (2026-11-08)
def test_passing_drill_config_is_valid():
    cfg = config_from_dict({**DRILL, "rl": {**DRILL["rl"], "reward": {
        "base": "passing_drill",
        "shaping": [{"name": "pass_progress", "enabled": True, "coef": 1.0},
                    {"name": "pass_completed", "enabled": True, "coef": 3.0}]}}})
    assert cfg.shared.scenario == "passing_drill" and cfg.shared.start.drill_radius == 2.0
    assert [t.name for t in cfg.rl.reward.shaping] == ["pass_progress", "pass_completed"]


@pytest.mark.parametrize(
    "change, match",
    [
        ({"shared": {"n_blue": 1}}, "n_blue >= 2"),  # nobody to pass to
        ({"rl": {"kick_enabled": False}}, "kick_enabled"),  # the blues could do nothing
        # the drill has its own base reward
        ({"rl": {"reward": {"base": "survival"}}}, "passing_drill"),
        ({"shared": {"start": {"drill_radius": 0.0}}}, "drill_radius"),
    ],
)
def test_bad_passing_drill_config_raises(change, match):
    data = {k: {**v, **change.get(k, {})} for k, v in DRILL.items()}
    with pytest.raises(ValueError, match=match):
        config_from_dict(data)


def test_passing_drill_base_needs_its_scenario():
    with pytest.raises(ValueError, match="needs rl.reward.base"):
        config_from_dict({"rl": {"reward": {"base": "passing_drill"}}})
### END AI GENERATED


def test_disabled_deferred_shaping_term_is_allowed():
    cfg = config_from_dict({"rl": {"reward": {"shaping": [{"name": "pbrs_red_distance", "enabled": False}]}}})
    assert cfg.rl.reward.shaping[0].name == "pbrs_red_distance"


def test_pbrs_config_differs_from_the_control_only_in_the_reward():
    # keepaway_1v1_pbrs.toml relies on the defaults equaling keepaway_1v1.toml, so the
    # ablation's two arms differ ONLY in the reward. This fails if either file drifts.
    ctl, pbrs = load_config(CONFIGS / "keepaway_1v1.toml"), load_config(CONFIGS / "keepaway_1v1_pbrs.toml")
    assert dataclasses.replace(pbrs, rl=dataclasses.replace(pbrs.rl, reward=ctl.rl.reward)) == ctl
    assert [(t.name, t.enabled, t.coef) for t in pbrs.rl.reward.shaping] == [("pbrs_ball_acquisition", True, 4.0)]


def test_built_pbrs_term_can_be_enabled():
    cfg = config_from_dict({"rl": {"reward": {"shaping": [{"name": "pbrs_ball_acquisition", "enabled": True, "coef": 2}]}}})
    term = cfg.rl.reward.shaping[0]
    assert (term.name, term.enabled, term.coef) == ("pbrs_ball_acquisition", True, 2.0)


def test_n2_m2_is_valid():
    cfg = config_from_dict({"shared": {"n_blue": 2, "n_red": 2}})
    assert cfg.shared.n_blue == 2


# --- Unexpected input: ValueError ----------------------------------------------
@pytest.mark.parametrize(
    "data",
    [
        {"bogus": 1},  # unknown top-level section
        {"shared": {"n_blues": 2}},  # misspelled key
        {"shared": {"start": {"start_mixx": 0.5}}},  # nested misspelling
        {"rl": {"ppo": {"learning_rate": 1e-3}}},
    ],
)
def test_unknown_key_raises(data):
    with pytest.raises(ValueError, match="unknown key"):
        config_from_dict(data)


@pytest.mark.parametrize(
    "data",
    [
        {"shared": {"n_blue": 1.5}},  # float for int
        {"shared": {"n_blue": True}},  # bool is not an int here
        {"shared": {"max_speed": "fast"}},
        {"rl": {"kick_enabled": 0}},  # int is not a bool
        {"shared": {"field_size": [16.0]}},  # wrong length
        {"shared": {"start": 0.5}},  # scalar for a table
    ],
)
def test_wrong_type_raises(data):
    with pytest.raises(ValueError):
        config_from_dict(data)


@pytest.mark.parametrize(
    "data",
    [
        {"shared": {"scenario": "soccer"}},
        {"rl": {"critic_input": "central"}},
        {"rl": {"horizon_mode": "episodic"}},
        {"rl": {"reward": {"base": "win"}}},
        {"rl": {"reward": {"shaping": [{"name": "touch_bonus"}]}}},
    ],
)
def test_unknown_option_raises_value_error(data):
    with pytest.raises(ValueError):
        config_from_dict(data)


@pytest.mark.parametrize(
    "data, match",
    [
        ({"shared": {"control_k": 1200}}, "horizon_seconds"),  # dt = 5 s = H -> gamma = 0
        ({"rl": {"horizon_seconds": 0.05}}, "horizon_seconds"),  # dt == H exactly
        ({"shared": {"start": {"min_red_ball_dist": 0.5}}}, "possession_radius"),  # == radius
        ({"shared": {"start": {"min_clearance": 0.4}}}, "overlapping"),
        ({"shared": {"start": {"start_mix": 1.5}}}, "start_mix"),
        ({"shared": {"n_red": 0}}, "keepaway"),
        ({"shared": {"scenario": "goto_target"}, "rl": {"reward": {"base": "goto_target"}}}, "goto_target"),  # n_red=1
        ({"rl": {"reward": {"base": "goto_target"}}}, "needs rl.reward.base"),  # mismatch with keepaway
        ({"rl": {"ppo": {"num_minibatches": 30}}}, "divisible"),
        ({"shared": {"carry_speed_factor": 0.0}}, "carry_speed_factor"),
        ({"shared": {"free_speed_factor": 0.0}}, "free_speed_factor"),  # AI GENERATED (2026-11-08)
        ({"shared": {"free_speed_factor": 1.5}}, "free_speed_factor"),  # AI GENERATED (2026-11-08)
        ({"shared": {"max_speed": float("nan")}}, "finite"),
        ({"run": {"total_steps": 100}}, "total_steps"),
        (
            {"rl": {"reward": {"shaping": [{"name": "pbrs_red_distance"}, {"name": "pbrs_red_distance"}]}}},
            "duplicate",
        ),
        (
            {"rl": {"reward": {"shaping": [{"name": "pbrs_ball_acquisition", "enabled": True, "coef": -1.0}]}}},
            "coef must be >= 0",
        ),
    ],
)
def test_invalid_values_raise(data, match):
    with pytest.raises(ValueError, match=match):
        config_from_dict(data)


# --- Deferred options: NotImplementedError ------------------------------------
@pytest.mark.parametrize(
    "data",
    [
        {"rl": {"horizon_mode": "finite"}},
        {"rl": {"obs_ordering": "index"}},
        {"rl": {"obs_mode": "radius"}},
        # AI GENERATED (2026-11-23): kicking is built on PyBullet (the default env) only
        {"rl": {"kick_enabled": True}, "run": {"env": "mock"}},  # AI GENERATED
        {"rl": {"reward": {"shaping": [{"name": "pbrs_red_distance", "enabled": True, "coef": 0.1}]}}},
    ],
)
def test_deferred_option_raises_not_implemented(data):
    with pytest.raises(NotImplementedError):
        config_from_dict(data)


def test_overrides_are_validated_too():
    cfg = config_from_dict({})
    with pytest.raises(ValueError):
        with_overrides(cfg, {"shared": {"n_red": 0}})


def test_saved_config_without_run_env_is_a_mock_run():
    # A run saved before run.env existed (2026-10-18), e.g. runs/Old_mock_env/*/config.json.
    legacy = config_to_dict(config_from_dict({"run": {"seed": 3}}))
    del legacy["run"]["env"]
    assert config_from_dict(legacy).run.env == "pybullet"  # a new config takes today's default
    cfg = saved_config_from_dict(legacy)
    assert cfg.run.env == "mock" and cfg.run.seed == 3
    assert "env" not in legacy["run"]  # the caller's dict is left alone
    assert saved_config_from_dict({}).run.env == "mock"  # no run table at all
    explicit = config_to_dict(config_from_dict({"run": {"env": "pybullet"}}))
    assert saved_config_from_dict(explicit).run.env == "pybullet"  # a saved env is always kept
