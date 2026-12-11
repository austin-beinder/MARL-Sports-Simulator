# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-11-23
# Author:  Austin Beinder
# Usage:
#   - 2026-11-23: Generated this entire file: tests for the soccer scenario
#     (docs/soccer_env_plan.md §7): config validation, make_env, the adapter's
#     goal events and episode ends, the goal reward and shaping, the goals
#     observation block, warm starts from keep-away, outcome metrics, the
#     dribble baseline and a tiny training run.
#   - 2026-11-23: shared.soccer.red_policy: config validation, the adapter
#     passing it on, a dribbling red scoring through the ICD, and its loss
#     rate against a still blue (docs/red_dribble_plan.md). (Austin Beinder)
#   - 2026-11-24: shared.soccer.red_carry_speed_factor: validation and the
#     adapter passing it on. Kickoff layouts: their rules over many seeds, the
#     shares, mix 0 drawing like keepaway, validation, the env's start_type,
#     win rates by start, and a training run logging them. (Austin Beinder)
#   - 2026-11-28: The kickoff rules test reads the near player's distance from
#     the same array it compares with (two norm calls differed in the last
#     bit, so == failed on some machines). (JC Stinson III)
#   - 2026-11-28: ball_potential takes (s, cfg) and reads soccer from the
#     config (the generic pbrs() term builder, backlog task 18). (JC Stinson III)
#   - 2026-12-10: Tests for rl.reward.time_cost. (Austin Beinder)
# ==============================================================================
### AI GENERATED
"""The soccer scenario, RL side (the game itself: pybulletGame/tests/soccer_env_test.py)."""

import csv
import math

import numpy as np
import pytest
import torch

from marl.baselines import baselines_for, make_baseline
from marl.common.config import config_from_dict, config_to_dict
### AI GENERATED (2026-11-24: kickoff layouts)
from marl.common.spawn import (KICKOFF_START_TYPES, START_KICKOFF_BLUE, START_KICKOFF_RED,
                               START_KICKOFF_RED_UPFIELD, sample_spawn)
### END AI GENERATED
from marl.envs import make_env
from marl.envs.pybullet_soccer_env import PyBulletSoccerEnv
from marl.rl.checkpoint import warm_start
from marl.rl.evaluate import run_episodes, summarize
from marl.rl.networks import MOVE, build_networks
from marl.rl.obs import obs_blocks
from marl.rl.reward import RewardModule, ball_potential, goal_potential
from marl.rl.rollout import EpisodeRecord, Featurizer
from marl.rl.train import train

SOCCER = {"shared": {"scenario": "soccer"}, "rl": {"reward": {"base": "goal"}, "kick_enabled": True}}


def soccer(shared=None, rl=None, run=None):
    return config_from_dict({"shared": {**SOCCER["shared"], **(shared or {})},
                             "rl": {**SOCCER["rl"], **(rl or {})}, "run": run or {}})


def move(*moves):
    return {"blue": [{"move": list(m), "kick_trigger": 0, "kick_vec": [0.0, 0.0]} for m in moves]}


def play(env, actions, limit=1000):
    for _ in range(limit):
        s, term, trunc, info = env.step(actions)
        if term or trunc:
            return s, term, trunc, info
    raise AssertionError("episode never ended")


@pytest.fixture
def env_1v1():
    env = make_env(soccer())
    env.reset(seed=0)
    yield env
    env.close()


# --- Config and env selection ---------------------------------------------------------------
def test_soccer_needs_the_goal_reward_and_pybullet():
    with pytest.raises(ValueError, match="goal"):
        config_from_dict({"shared": {"scenario": "soccer"}})
    with pytest.raises(NotImplementedError, match="pybullet"):
        soccer(run={"env": "mock"})
    soccer(shared={"n_red": 0})  # an empty net is fine
    soccer(shared={"n_blue": 3, "n_red": 2})


def test_pbrs_ball_to_goal_needs_soccer():
    with pytest.raises(ValueError, match="soccer"):
        config_from_dict({"rl": {"reward": {"shaping": [
            {"name": "pbrs_ball_to_goal", "enabled": True, "coef": 1.0}]}}})


def test_make_env_gives_the_soccer_adapter(env_1v1):
    assert isinstance(env_1v1, PyBulletSoccerEnv)


# --- The adapter: goals and episode ends (ICD §7, §9) ---------------------------------------
def test_blue_goal_ends_the_episode_with_a_goal_event(env_1v1):
    env_1v1.set_state_for_testing(blue_pos=[[6.5, 0.0]], red_pos=[[-6.0, 4.0]], ball_pos=[6.5, 0.0],
                                  holder=("blue", 0))
    s, term, trunc, info = play(env_1v1, move((1.0, 0.0)))
    assert term and not trunc
    assert info["events"][-1] == {"type": "goal", "team": "blue", "scorer": ("blue", 0),
                                  "own_goal": False, "carried": True}
    assert s["ball"]["pos"][0] > 8.0  # over the line, in the pocket


def test_own_goal_is_reds_point(env_1v1):
    env_1v1.set_state_for_testing(blue_pos=[[-6.5, 0.0]], red_pos=[[6.0, 4.0]], ball_pos=[-6.5, 0.0],
                                  holder=("blue", 0))
    _, term, _, info = play(env_1v1, move((-1.0, 0.0)))
    goal = info["events"][-1]
    assert term and goal["team"] == "red" and goal["own_goal"] and goal["scorer"] == ("blue", 0)


def test_red_possession_is_not_terminal(env_1v1):
    env_1v1.set_state_for_testing(blue_pos=[[0.0, 0.0]], red_pos=[[1.5, 0.0]], ball_pos=[0.0, 0.0],
                                  holder=("blue", 0))
    events = []
    for _ in range(20):
        s, term, trunc, info = env_1v1.step(move((0.0, 0.0)))
        events += info["events"]
        assert not term and not trunc
    assert s["red"][0]["has_possession"]
    assert {"type": "possession_change", "from": ("blue", 0), "to": ("red", 0)} in events


def test_time_limit_is_a_draw():
    env = make_env(soccer(shared={"max_episode_steps": 5, "start": {"start_mix": 0.0}}))
    try:
        env.reset(seed=0)
        s, term, trunc, info = play(env, move((0.0, 0.0)))
        assert trunc and not term and s["step"] == 5
        assert not any(e["type"] == "goal" for e in info["events"])
    finally:
        env.close()


# --- Reward ---------------------------------------------------------------------------------
def state(ball, blue=((0.0, 0.0),), red=((3.0, 3.0),), blue_holds=False, red_holds=False):
    return {"step": 0,
            "blue": [{"id": i, "pos": list(p), "vel": [0.0, 0.0], "has_possession": blue_holds and i == 0}
                     for i, p in enumerate(blue)],
            "red": [{"id": j, "pos": list(p), "vel": [0.0, 0.0], "has_possession": red_holds and j == 0}
                    for j, p in enumerate(red)],
            "ball": {"pos": list(ball), "vel": [0.0, 0.0]}}


def goal_info(team):
    return {"events": [{"type": "goal", "team": team, "scorer": None, "own_goal": False,
                        "carried": False}], "kick_applied": [False]}


@pytest.mark.parametrize("team, total", [("blue", 1.0), ("red", -1.0)])
def test_a_goal_reaches_the_learner_as_plus_or_minus_one(team, total):
    cfg = soccer()
    rf = RewardModule(cfg)
    s = state((7.0, 0.0))
    parts = rf.parts(s, {}, s, True, False, goal_info(team), rf.new_episode())
    assert parts.total == pytest.approx(total)
    assert parts.base == pytest.approx(total / (1 - cfg.gamma))
    quiet = rf.parts(s, {}, s, False, False, {"events": [], "kick_applied": [False]}, rf.new_episode())
    assert quiet.total == 0.0


### AI GENERATED (2026-12-10: rl.reward.time_cost)
def test_time_cost_charges_every_step_in_goals_per_second():
    cfg = soccer(rl={"reward": {"base": "goal", "time_cost": 0.02}})
    rf = RewardModule(cfg)
    s = state((7.0, 0.0))
    quiet = rf.parts(s, {}, s, False, False, {"events": [], "kick_applied": [False]},
                     rf.new_episode())
    assert quiet.total == pytest.approx(-0.02 * cfg.shared.dt_control)  # in goals, after scale
    # a 30 s draw costs 0.6 of a goal; a goal still pays a goal, less one step's cost
    steps = round(30 / cfg.shared.dt_control)
    assert steps * quiet.total == pytest.approx(-0.6)
    scored = rf.parts(s, {}, s, True, False, goal_info("blue"), rf.new_episode())
    assert scored.total == pytest.approx(1.0 + quiet.total)


def test_time_cost_checks():
    # the default horizon is 5 s: 0.2 goals a second, stalled forever, is a goal
    for bad, match in [(-0.01, ">= 0"), (0.2, "horizon_seconds")]:
        with pytest.raises(ValueError, match=match):
            soccer(rl={"reward": {"base": "goal", "time_cost": bad}})
    with pytest.raises(ValueError, match="needs base"):
        config_from_dict({"rl": {"reward": {"time_cost": 0.01}}, "run": {"env": "mock"}})
### END AI GENERATED


def test_goal_potential_runs_from_about_minus_one_to_zero():
    cfg = soccer()
    assert goal_potential(state((8.0, 0.0)), cfg) == pytest.approx(0.0)
    assert goal_potential(state((-8.0, 0.0)), cfg) == pytest.approx(-1.0)
    assert goal_potential(state((0.0, 0.0)), cfg) > goal_potential(state((-4.0, 0.0)), cfg)


def test_pbrs_ball_to_goal_telescopes():
    cfg = soccer(rl={"reward": {"base": "goal", "shaping": [
        {"name": "pbrs_ball_to_goal", "enabled": True, "coef": 1.0}]}})
    rf, g = RewardModule(cfg), cfg.gamma
    rng = np.random.default_rng(0)
    states = [state(rng.uniform([-8, -5], [8, 5])) for _ in range(30)]
    total = 0.0
    for t, (s, s_next) in enumerate(zip(states, states[1:])):
        last = t == len(states) - 2
        info = goal_info("blue") if last else {"events": [], "kick_applied": [False]}
        total += g**t * rf.parts(s, {}, s_next, last, False, info, rf.new_episode()).shaping
    # terminal: Phi(s_L) = 0, so the shaping sums to -Phi(s_0) for every trajectory
    assert total == pytest.approx(-goal_potential(states[0], cfg), abs=1e-9)


def test_ball_acquisition_counts_a_red_held_ball_only_in_soccer():
    red_holds = state((3.0, 3.0), red_holds=True)
    keepaway = config_from_dict({})
    assert ball_potential(red_holds, keepaway) == 0.0  # keep-away: anyone holding -> 0
    assert ball_potential(red_holds, soccer()) == pytest.approx(-math.dist((0, 0), (3, 3)))
    assert ball_potential(state((0, 0), blue_holds=True), soccer()) == 0.0


def test_memory_keeps_score_only_in_soccer():
    mem = RewardModule(soccer()).new_episode()
    assert mem.outcome == "draw"
    mem.update(goal_info("blue"))
    assert (mem.goals_for, mem.goals_against, mem.outcome) == (1, 0, "win")
    assert RewardModule(config_from_dict({"run": {"env": "mock"}})).new_episode().outcome is None


# --- Observations and warm starts -----------------------------------------------------------
def test_goals_block_only_in_soccer():
    keepaway, socc = Featurizer(config_from_dict({})), Featurizer(soccer())
    assert socc.obs_dim == keepaway.obs_dim + 4
    assert socc.state_dim == keepaway.state_dim
    assert obs_blocks(1, 1)[-1] == ("goals", 4, 0)


def test_goals_block_values():
    f = Featurizer(soccer())
    obs, _ = f(state((0.0, 0.0), blue=((4.0, 2.5),)))
    # attacking goal (8, 0) and defending goal (-8, 0), minus (4, 2.5), over half the field (8, 5)
    np.testing.assert_allclose(obs[0, -4:], [0.5, -0.5, -1.5, -0.5], rtol=1e-6)


@pytest.mark.parametrize("init", ["zero", "random"])
def test_keepaway_actor_warm_starts_into_soccer(init):
    keepaway = config_from_dict({"rl": {"kick_enabled": True}})
    target = soccer(rl={"new_player_init": init})
    torch.manual_seed(0)
    f1 = Featurizer(keepaway)
    actor1, critic1 = build_networks(keepaway, f1.obs_dim, f1.state_dim)
    torch.manual_seed(1)
    f2 = Featurizer(target)
    actor2, critic2 = build_networks(target, f2.obs_dim, f2.state_dim)
    ckpt = {"actor": actor1.state_dict(), "critic": critic1.state_dict(), "config": config_to_dict(keepaway)}
    missing, critic_loaded = warm_start(actor2, critic2, ckpt, target)
    assert missing == [] and not critic_loaded  # a new task: the critic starts fresh
    obs2, _ = f2(state((1.0, -1.0), blue=((2.0, 1.0),), red=((-3.0, 2.0),)))
    w1, w2 = actor1.state_dict()["trunk.0.weight"], actor2.state_dict()["trunk.0.weight"]
    torch.testing.assert_close(w2[:, :-4], w1)
    if init == "zero":
        with torch.no_grad():
            torch.testing.assert_close(actor2.distributions(torch.as_tensor(obs2))[MOVE].mean,
                                       actor1.distributions(torch.as_tensor(obs2[:, :-4]))[MOVE].mean)
    else:
        assert w2[:, -4:].abs().max() > 0


# --- Metrics and baselines ------------------------------------------------------------------
def test_summarize_outcome_rates():
    records = [EpisodeRecord(100, True, False, "free_ball", 1.0, outcome=o)
               for o in ("win", "win", "loss", "draw")]
    out = summarize(records)
    assert (out["win_rate"], out["loss_rate"], out["draw_rate"]) == (0.5, 0.25, 0.25)
    keepaway = summarize([EpisodeRecord(100, True, False, "free_ball", 1.0)])
    assert all(math.isnan(keepaway[k]) for k in ("win_rate", "loss_rate", "draw_rate"))


def test_dribble_baseline_scores_on_an_empty_net():
    cfg = soccer(shared={"n_red": 0, "max_episode_steps": 600})
    assert baselines_for("soccer") == ("random", "still", "dribble")
    env = make_env(cfg)
    try:
        records = run_episodes(env, make_baseline("dribble", cfg.shared), cfg, RewardModule(cfg), range(5))
    finally:
        env.close()
    assert summarize(records)["win_rate"] == 1.0


# --- Red's policy (2026-11-23, docs/red_dribble_plan.md) ------------------------------------
def test_red_policy_config():
    assert soccer().shared.soccer.red_policy == "chase"
    assert soccer(shared={"soccer": {"red_policy": "dribble"}}).shared.soccer.red_policy == "dribble"
    with pytest.raises(ValueError, match="red_policy"):
        soccer(shared={"soccer": {"red_policy": "shoot"}})


@pytest.mark.parametrize("policy", ["chase", "dribble"])
def test_adapter_passes_red_policy_to_the_game(policy):
    env = make_env(soccer(shared={"soccer": {"red_policy": policy}}))
    try:
        assert env._game.config.red_policy == policy  # pylint: disable=protected-access
    finally:
        env.close()


def test_red_carry_speed_factor_config_and_adapter():  # 2026-11-24
    assert soccer().shared.soccer.red_carry_speed_factor == 1.0
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError, match="red_carry_speed_factor"):
            soccer(shared={"soccer": {"red_carry_speed_factor": bad}})
    env = make_env(soccer(shared={"soccer": {"red_carry_speed_factor": 0.75}}))
    try:
        assert env._game.config.red_carry_speed_multiplier == 0.75  # pylint: disable=protected-access
    finally:
        env.close()


def test_dribbling_red_scores_through_the_icd():
    env = make_env(soccer(shared={"soccer": {"red_policy": "dribble"}, "max_episode_steps": 600}))
    try:
        env.reset(seed=0)
        # The test hook can't make red the holder: a loose ball just ahead of it, which it picks up
        env.set_state_for_testing(blue_pos=[[7.0, -4.5]], red_pos=[[2.0, 0.0]], ball_pos=[1.4, 0.0])
        _, term, _, info = play(env, move((0.0, 0.0)))
    finally:
        env.close()
    goal = info["events"][-1]
    assert term and goal == {"type": "goal", "team": "red", "scorer": ("red", 0),
                             "own_goal": False, "carried": True}


def test_dribbling_red_beats_a_still_blue():
    cfg = soccer(shared={"soccer": {"red_policy": "dribble"}, "max_episode_steps": 600})
    env = make_env(cfg)
    try:
        records = run_episodes(env, make_baseline("still", cfg.shared), cfg, RewardModule(cfg), range(5))
    finally:
        env.close()
    assert summarize(records)["loss_rate"] >= 0.8  # 95% over seeds 0-19


# --- Training ---------------------------------------------------------------------------------
def test_tiny_soccer_training_run(tmp_path):
    cfg = soccer(shared={"max_episode_steps": 40},
                 rl={"reward": {"base": "goal", "shaping": [
                     {"name": "pbrs_ball_to_goal", "enabled": True, "coef": 1.0},
                     {"name": "pbrs_ball_acquisition", "enabled": True, "coef": 1.0}]},
                     "ppo": {"rollout_steps": 64, "num_minibatches": 4, "update_epochs": 1}},
                 run={"total_steps": 128, "eval_every": 1, "eval_episodes": 2})
    out = train(cfg, tmp_path / "run", log=lambda _msg: None).out_dir
    with open(out / "eval.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and {"win_rate", "loss_rate", "draw_rate"} <= set(rows[0])
    assert (out / "checkpoints" / "final.pt").exists()
### END AI GENERATED


### AI GENERATED (2026-11-24: soccer kickoff layouts)
# --- Kickoff layouts ---------------------------------------------------------------------------
KICKOFF = {"soccer_start_mix": 1.0}
SPEEDS = (2.0, 2.0, 1.5)  # a free blue, a free red, a carrying red (the 2v2 stage's speeds)


def kickoff_spawn(seed, n_blue=2, n_red=2, speeds=SPEEDS, **start):
    cfg = soccer(shared={"n_blue": n_blue, "n_red": n_red, "start": {**KICKOFF, **start}})
    s = cfg.shared
    return s, sample_spawn(np.random.default_rng(seed), scenario="soccer", n_blue=n_blue,
                           n_red=n_red, field_size=s.field_size, player_radius=s.player_radius,
                           possession_radius=s.possession_radius,
                           options=s.start.to_reset_options(), soccer_speeds=speeds)


@pytest.mark.parametrize("teams", [(1, 1), (2, 2), (3, 2), (2, 0)])
def test_kickoff_layouts_keep_their_rules(teams):
    n_blue, n_red = teams
    seen = set()
    for seed in range(300):
        s, sp = kickoff_spawn(seed, n_blue, n_red)
        st, length = s.start, s.field_size[0]
        seen.add(sp.start_type)
        assert sp.start_type in KICKOFF_START_TYPES and sp.holder is None
        ball = np.array(sp.ball_pos)
        blue, red = np.array(sp.blue_pos).reshape(-1, 2), np.array(sp.red_pos).reshape(-1, 2)
        # the ball within 1 m of a spot
        assert min(abs(np.linalg.norm(ball - (x, 0.0))) for x in (-length / 4, 0, length / 4)) <= 1.0
        red_on = sp.start_type != START_KICKOFF_BLUE
        team, opponents = (red, blue) if red_on else (blue, red)
        players = np.concatenate([blue, red])
        dist = np.linalg.norm(players - ball, axis=-1)
        near = np.argmin(np.linalg.norm(team - ball, axis=-1))
        # near_d from dist itself: a separate norm of one row can differ from it in the last bit
        near_i = len(blue) + near if red_on else near  # near's row in players
        near_d = dist[near_i]
        assert 0.8 * st.near_ball_dist - 1e-9 <= near_d <= 1.2 * st.near_ball_dist + 1e-9
        assert np.argmin(dist) == near_i and np.sum(dist == near_d) == 1  # the nearest, alone
        assert dist.min() > s.possession_radius  # loose
        if len(opponents):
            assert np.linalg.norm(opponents - ball, axis=-1).min() >= st.opponent_ball_dist
        # sides: red's near player east of the ball (it attacks west), blue's west
        assert (team[near][0] > ball[0]) == red_on
        others = np.delete(team, near, axis=0)
        assert np.all(others[:, 0] >= ball[0] + 0.5) if red_on else np.all(others[:, 0] <= ball[0] - 0.5)
        if red_on:
            upfield = blue[blue[:, 0] > ball[0]]
            assert np.all(blue[blue[:, 0] <= ball[0]][:, 0] <= ball[0] - 0.5)
            assert (len(upfield) > 0) == (sp.start_type == START_KICKOFF_RED_UPFIELD)
            if len(upfield):
                assert np.linalg.norm(ball - (-length / 4, 0.0)) > 1.0  # never blue's quarter
                goal = np.array([-length / 2, 0.0])
                red_time = near_d / SPEEDS[1] + np.linalg.norm(ball - goal) / SPEEDS[2]
                assert np.all(np.linalg.norm(upfield - goal, axis=-1) / SPEEDS[0]
                              <= red_time - 0.5 + 1e-9)
        else:
            assert np.all(red[:, 0] >= ball[0] + 0.5)
        half = np.array(s.field_size) / 2 - s.player_radius
        assert np.all(np.abs(players) <= half + 1e-9)
        if len(players) > 1:
            gaps = np.linalg.norm(players[:, None] - players[None], axis=-1)
            assert gaps[np.triu_indices(len(players), 1)].min() >= st.min_clearance
    assert seen == ({START_KICKOFF_BLUE} if n_red == 0 else set(KICKOFF_START_TYPES))


def test_kickoff_shares_follow_the_options():
    n = 2000
    types = [kickoff_spawn(seed, red_ball_share=0.75, upfield_share=0.4)[1].start_type
             for seed in range(n)]
    red = sum(t != START_KICKOFF_BLUE for t in types) / n
    up = sum(t == START_KICKOFF_RED_UPFIELD for t in types) / n
    assert red == pytest.approx(0.75, abs=0.04) and up == pytest.approx(0.75 * 0.4, abs=0.04)
    # the spots follow their weights: only the centre
    for seed in range(50):
        _, sp = kickoff_spawn(seed, ball_spot_weights=[0, 1, 0])
        assert np.linalg.norm(sp.ball_pos) <= 1.0
    # only blue's quarter: nobody upfield (they could never get back), and no error
    assert all(kickoff_spawn(seed, ball_spot_weights=[1, 0, 0], red_ball_share=1.0, upfield_share=1.0)
               [1].start_type == START_KICKOFF_RED for seed in range(50))


def test_soccer_start_mix_is_the_kickoff_share_and_zero_draws_like_keepaway():
    n = 1000
    types = [kickoff_spawn(seed, soccer_start_mix=0.3)[1].start_type for seed in range(n)]
    assert sum(t in KICKOFF_START_TYPES for t in types) / n == pytest.approx(0.3, abs=0.04)
    for seed in range(50):  # 0: exactly the keepaway draws soccer has always used
        s, sp = kickoff_spawn(seed, soccer_start_mix=0.0)
        keep = sample_spawn(np.random.default_rng(seed), scenario="keepaway", n_blue=2, n_red=2,
                            field_size=s.field_size, player_radius=s.player_radius,
                            possession_radius=s.possession_radius,
                            options=s.start.to_reset_options())
        assert sp == keep


def test_kickoff_options_are_validated():
    with pytest.raises(ValueError, match="soccer_start_mix needs the soccer scenario"):
        config_from_dict({"shared": {"start": {"soccer_start_mix": 0.5}}})
    for bad in ({"ball_spot_weights": [1, 1]}, {"ball_spot_weights": [0, 0, 0]},
                {"red_ball_share": 1.5}, {"near_ball_dist": 0.4}, {"opponent_ball_dist": 0.9},
                {"upfield_share": -0.1}, {"soccer_start_mix": 2.0}):
        with pytest.raises(ValueError):
            soccer(shared={"start": bad})
    s = soccer(shared={"start": KICKOFF}).shared
    with pytest.raises(ValueError, match="soccer_speeds"):
        sample_spawn(np.random.default_rng(0), scenario="soccer", n_blue=1, n_red=1,
                     field_size=s.field_size, player_radius=s.player_radius,
                     possession_radius=s.possession_radius, options=s.start.to_reset_options())


def test_env_reports_a_kickoff_start_and_places_it():
    env = make_env(soccer(shared={"n_blue": 2, "n_red": 2}))
    try:
        s, info = env.reset(seed=3)
        assert "start_type" not in info  # the usual starts: nothing new in info (ICD §4)
        s, info = env.reset(seed=3, options={**KICKOFF, "red_ball_share": 1.0})
        assert info["start_type"] in (START_KICKOFF_RED, START_KICKOFF_RED_UPFIELD)
        assert not any(p["has_possession"] for p in s["blue"] + s["red"])  # the ball is loose
        ball = np.array(s["ball"]["pos"])
        nearest = min(s["blue"] + s["red"], key=lambda p: np.linalg.norm(np.array(p["pos"]) - ball))
        assert nearest in s["red"]
    finally:
        env.close()


def test_summarize_by_start():
    records = [EpisodeRecord(100, True, False, st, 1.0, outcome=o) for st, o in
               (("free_ball", "win"), ("possession", "loss"), (START_KICKOFF_RED, "loss"),
                (START_KICKOFF_RED, "win"), (START_KICKOFF_BLUE, "win"))]
    out = summarize(records, by_start=True)
    assert (out["n_normal"], out["win_rate_normal"], out["loss_rate_normal"]) == (2, 0.5, 0.5)
    assert (out["n_kickoff_red"], out["win_rate_kickoff_red"]) == (2, 0.5)
    assert (out["n_kickoff_blue"], out["win_rate_kickoff_blue"]) == (1, 1.0)
    assert out["n_kickoff_red_upfield"] == 0 and math.isnan(out["win_rate_kickoff_red_upfield"])
    assert "n_normal" not in summarize(records)  # only when asked (soccer runs)


def test_soccer_training_logs_wins_by_start(tmp_path):
    cfg = soccer(shared={"max_episode_steps": 30, "start": {**KICKOFF, "soccer_start_mix": 0.5}},
                 rl={"ppo": {"rollout_steps": 128, "num_minibatches": 4, "update_epochs": 1}},
                 run={"total_steps": 128, "eval_every": 1, "eval_episodes": 2})
    out = train(cfg, tmp_path / "run", log=lambda _msg: None).out_dir
    with open(out / "train.csv", newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    counts = {st: int(row[f"ep_n_{st}"]) for st in ("normal", *KICKOFF_START_TYPES)}
    assert sum(counts.values()) == int(row["ep_episodes"]) and counts["normal"] < sum(counts.values())
### END AI GENERATED
