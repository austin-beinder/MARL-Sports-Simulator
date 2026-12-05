# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-12-05
# Author:  Austin Beinder
# Usage:
#   - 2026-12-05: Generated this entire file: tests for soccer self-play
#     (docs/self_play_plan.md): the env side (a learned red through the ICD,
#     the red_policy reset option, mirrored spawns, config checks).
# ==============================================================================
"""Soccer self-play (docs/self_play_plan.md): a learned red through the ICD, mirrored spawns."""

import numpy as np
import pytest

from marl.common.config import config_from_dict
from marl.common.spawn import (START_FREE_BALL, START_KICKOFF_BLUE, START_KICKOFF_RED,
                               START_KICKOFF_RED_UPFIELD, START_POSSESSION, Spawn, mirror_spawn,
                               sample_spawn)
from marl.envs import make_env
from marl.rl.reward import PassMemory


def soccer(shared=None, rl=None, run=None):
    shared = {"scenario": "soccer", **(shared or {})}
    return config_from_dict({"shared": shared,
                             "rl": {"reward": {"base": "goal"}, "kick_enabled": True, **(rl or {})},
                             "run": run or {}})


def team_actions(n, move=(0.0, 0.0), trigger=0, kick=(0.0, 0.0)):
    return [{"move": list(move), "kick_trigger": trigger, "kick_vec": list(kick)} for _ in range(n)]


@pytest.fixture
def learned_env():
    env = make_env(soccer(shared={"soccer": {"red_policy": "learned"}}))
    yield env
    env.close()


# --- The env side: a learned red through the ICD (§4.1) ---------------------------------------
def test_learned_red_needs_red_actions(learned_env):
    learned_env.reset(seed=0)
    with pytest.raises(ValueError, match="'red'"):
        learned_env.step({"blue": team_actions(1)})
    with pytest.raises(ValueError, match=r"actions\['red'\]"):
        learned_env.step({"blue": team_actions(1), "red": team_actions(2)})
    bad = team_actions(1)
    bad[0]["call"] = 1  # red has no call
    with pytest.raises(ValueError, match="call"):
        learned_env.step({"blue": team_actions(1), "red": bad})


def test_scripted_red_refuses_red_actions():
    env = make_env(soccer(shared={"soccer": {"red_policy": "dribble"}}))
    try:
        env.reset(seed=0)
        with pytest.raises(ValueError, match="exactly the key 'blue'"):
            env.step({"blue": team_actions(1), "red": team_actions(1)})
    finally:
        env.close()


def test_learned_red_moves_at_blues_speed(learned_env):
    learned_env.reset(seed=0)
    learned_env.set_state_for_testing(blue_pos=[[-6.0, 4.0]], red_pos=[[0.0, 0.0]],
                                      ball_pos=[6.0, -4.0])
    for _ in range(5):
        s, *_ = learned_env.step({"blue": team_actions(1), "red": team_actions(1, move=(0.0, 1.0))})
    assert s["red"][0]["vel"][1] == pytest.approx(2.0, abs=0.05)  # max_speed, not red_max_speed


def test_red_kick_is_a_red_kick_event_and_no_blue_pass(learned_env):
    learned_env.reset(seed=0)
    learned_env.set_state_for_testing(blue_pos=[[-6.0, 4.0]], red_pos=[[0.0, 0.0]],
                                      ball_pos=[-0.4, 0.0])  # red picks the ball up at once
    red_on_ball = False
    for _ in range(5):
        s, *_ = learned_env.step({"blue": team_actions(1), "red": team_actions(1)})
        red_on_ball = s["red"][0]["has_possession"]
        if red_on_ball:
            break
    assert red_on_ball
    memory = PassMemory()
    s_next, _, _, info = learned_env.step({"blue": team_actions(1),
                                           "red": team_actions(1, trigger=1, kick=(-1.0, 0.0))})
    assert {"type": "kick", "agent": ("red", 0)} in info["events"]
    assert info["kick_applied"] == [False]  # per blue (ICD §9)
    assert s_next["ball"]["passer"] is None
    step = memory.update(info, s, s_next)
    assert memory.kicks == 0 and step.kicker is None


def test_red_policy_reset_option(learned_env):
    learned_env.reset(seed=0, options={"red_policy": "dribble"})
    learned_env.step({"blue": team_actions(1)})  # a scripted red this episode
    learned_env.reset(seed=1)
    with pytest.raises(ValueError, match="'red'"):
        learned_env.step({"blue": team_actions(1)})  # learned again
    with pytest.raises(ValueError, match="red_policy"):
        learned_env.reset(seed=0, options={"red_policy": "shoot"})


def test_learned_red_config():
    assert soccer(shared={"soccer": {"red_policy": "learned"}}).shared.soccer.red_policy == "learned"
    with pytest.raises(ValueError, match="learned"):
        config_from_dict({"shared": {"soccer": {"red_policy": "learned"}}})  # keep-away


# --- Mirrored spawns (shared.start.mirror_share) ----------------------------------------------
def test_mirror_spawn_swaps_and_rotates():
    sp = Spawn(START_POSSESSION, ((1.0, 2.0), (3.0, -1.0)), ((-4.0, 0.5), (5.0, 1.0)), (1.0, 2.0),
               holder=0)
    m = mirror_spawn(sp)
    assert m.blue_pos == ((4.0, -0.5), (-5.0, -1.0))
    assert m.red_pos == ((-1.0, -2.0), (-3.0, 1.0))
    assert m.ball_pos == (-1.0, -2.0)
    assert (m.holder, m.red_holder, m.mirrored) == (None, 0, True)
    assert m.start_type == START_FREE_BALL  # no blue holds the ball
    back = mirror_spawn(m)
    assert (back.blue_pos, back.red_pos, back.ball_pos, back.holder) == (
        sp.blue_pos, sp.red_pos, sp.ball_pos, sp.holder)
    for start, mirrored in ((START_KICKOFF_BLUE, START_KICKOFF_RED),
                            (START_KICKOFF_RED, START_KICKOFF_BLUE),
                            (START_KICKOFF_RED_UPFIELD, START_KICKOFF_BLUE)):
        assert mirror_spawn(Spawn(start, ((0.0, 0.0),), ((1.0, 1.0),), (2.0, 0.0), None)
                            ).start_type == mirrored
    with pytest.raises(ValueError, match="n_blue = n_red"):
        mirror_spawn(Spawn(START_FREE_BALL, ((0.0, 0.0),), (), (2.0, 0.0), None))


def _spawn(cfg, seed, **options):
    s = cfg.shared
    return sample_spawn(np.random.default_rng(seed), scenario=s.scenario, n_blue=s.n_blue,
                        n_red=s.n_red, field_size=s.field_size, player_radius=s.player_radius,
                        possession_radius=s.possession_radius,
                        options={**s.start.to_reset_options(), **options},
                        soccer_speeds=(2.0, 2.0, 1.5))


def test_mirror_share_zero_draws_as_before_and_one_always_mirrors():
    cfg = soccer(shared={"n_blue": 2, "n_red": 2})
    for seed in range(20):
        plain = _spawn(cfg, seed)
        assert not plain.mirrored
        mirrored = _spawn(cfg, seed, mirror_share=1.0)
        assert mirrored.mirrored
        assert mirror_spawn(mirrored).blue_pos == plain.blue_pos
    share = np.mean([_spawn(cfg, seed, mirror_share=0.5).mirrored for seed in range(400)])
    assert 0.4 < share < 0.6


def test_mirror_share_is_validated():
    with pytest.raises(ValueError, match="mirror_share"):
        soccer(shared={"n_blue": 2, "n_red": 1, "start": {"mirror_share": 0.5}})
    with pytest.raises(ValueError, match="mirror_share"):
        config_from_dict({"shared": {"start": {"mirror_share": 0.5}}})  # keep-away
    with pytest.raises(ValueError, match="mirror_share"):
        soccer(shared={"start": {"mirror_share": 1.5}})


def test_env_places_a_mirrored_possession_start_with_red_on_the_ball():
    env = make_env(soccer(shared={"n_blue": 2, "n_red": 2,
                                  "start": {"start_mix": 1.0, "mirror_share": 1.0}}))
    try:
        s, info = env.reset(seed=4)
        assert info["mirrored"]
        assert any(r["has_possession"] for r in s["red"])
        assert not any(b["has_possession"] for b in s["blue"])
    finally:
        env.close()

