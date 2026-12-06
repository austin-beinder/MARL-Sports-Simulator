# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-12-05
# Author:  Austin Beinder
# Usage:
#   - 2026-12-05: Generated this file: tests for soccer fouls (docs/foul_plan.md)
#     through the ICD: the config checks, the foul event, the free kick's
#     possession change and the contact times in s.
# ==============================================================================
"""Tests for soccer fouls (docs/foul_plan.md) on the env side of the ICD: ``shared.soccer.fouls``
and its checks, the ``foul`` event, the free kick's possession change, and each player's contact
times in ``s``. The game's own rules are tested in ``pybulletGame/tests/soccer_env_test.py``."""

import pytest

from marl.common.config import config_from_dict
from marl.envs import make_env

FOULS = {"red_policy": "learned", "fouls": True}


def soccer(shared=None, rl=None, run=None):
    shared = {"scenario": "soccer", **(shared or {})}
    return config_from_dict({"shared": shared,
                             "rl": {"reward": {"base": "goal"}, "kick_enabled": True,
                                    "self_play": {"mode": "frozen"}, **(rl or {})},
                             "run": run or {}})


def actions(n, move=(0.0, 0.0)):
    return [{"move": list(move), "kick_trigger": 0, "kick_vec": [0.0, 0.0]} for _ in range(n)]


@pytest.fixture
def foul_env():
    env = make_env(soccer(shared={"soccer": FOULS}))
    yield env
    env.close()


def push(env, blue_move=(1.0, 0.0), red_move=(0.0, 0.0), steps=40):
    """Blue and red side by side, the ball loose far away; step until a foul event."""
    env.reset(seed=0)
    env.set_state_for_testing(blue_pos=[[0.0, 0.0]], red_pos=[[0.55, 0.0]], ball_pos=[0.0, -4.0])
    for _ in range(steps):
        s, _, _, info = env.step({"blue": actions(1, blue_move), "red": actions(1, red_move)})
        fouls = [e for e in info["events"] if e["type"] == "foul"]
        if fouls:
            return s, info, fouls
    return s, info, []


def test_fouls_are_for_self_play_only():
    with pytest.raises(ValueError, match="fouls needs red_policy = 'learned'"):
        soccer(shared={"soccer": {"fouls": True}}, rl={"self_play": {"mode": "off"}})
    with pytest.raises(ValueError, match="teammate_fouls needs fouls"):
        soccer(shared={"soccer": {"red_policy": "learned", "teammate_fouls": True}})
    with pytest.raises(ValueError, match="foul_grace"):
        soccer(shared={"soccer": {**FOULS, "foul_grace": 1.0}})


def test_a_push_is_a_foul_event_and_a_free_kick(foul_env):
    s, info, fouls = push(foul_env)
    assert fouls == [{"type": "foul", "kind": "opponent", "players": [("blue", 0), ("red", 0)],
                      "charged": [("blue", 0)], "team": "blue", "free_kick": ("red", 0),
                      "carrier": False, "contact_time": pytest.approx(1.0, abs=0.06)}]
    # the free kick hands red the ball: a possession change, before the foul
    kinds = [e["type"] for e in info["events"]]
    assert kinds.index("possession_change") < kinds.index("foul")
    assert {"type": "possession_change", "from": None, "to": ("red", 0)} in info["events"]
    assert s["red"][0]["has_possession"]
    assert s["blue"][0]["contact_opponents"] == [0.0]  # the restart ended the contact


def test_contact_times_count_up_in_s(foul_env):
    foul_env.reset(seed=0)
    foul_env.set_state_for_testing(blue_pos=[[0.0, 0.0]], red_pos=[[0.55, 0.0]], ball_pos=[0.0, -4.0])
    for _ in range(10):
        s, *_ = foul_env.step({"blue": actions(1, (1.0, 0.0)), "red": actions(1)})
    blue, red = s["blue"][0], s["red"][0]
    assert 0.3 < blue["contact_opponents"][0] < 1.0
    assert red["contact_opponents"] == blue["contact_opponents"]
    assert blue["contact_teammates"] == [0.0] and red["contact_teammates"] == [0.0]


def test_no_contact_times_without_fouls():
    env = make_env(soccer(shared={"soccer": {"red_policy": "learned"}}))
    try:
        s, _ = env.reset(seed=0)
        assert "contact_opponents" not in s["blue"][0]
    finally:
        env.close()


def test_no_fouls_in_a_scripted_game(foul_env):
    foul_env.reset(seed=0, options={"red_policy": "chase"})
    foul_env.set_state_for_testing(blue_pos=[[0.0, 0.0]], red_pos=[[0.55, 0.0]], ball_pos=[0.0, -4.0])
    for _ in range(40):
        s, terminated, truncated, info = foul_env.step({"blue": actions(1, (1.0, 0.0))})
        assert not [e for e in info["events"] if e["type"] == "foul"]
        assert s["blue"][0]["contact_opponents"] == [0.0]
        if terminated or truncated:
            break
