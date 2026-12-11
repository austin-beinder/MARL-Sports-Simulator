# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-12-05
# Author:  Austin Beinder
# Usage:
#   - 2026-12-05: Generated this entire file: tests for soccer self-play
#     (docs/self_play_plan.md): the env side (a learned red through the ICD,
#     the red_policy reset option, mirrored spawns, config checks) and the
#     mirror (red's view of s, info and its actions).
#   - 2026-12-05: The rl.self_play checks, the opponent pool, evaluation
#     against the scripted red and head to head, a tiny frozen self-play run.
#   - 2026-12-05: Shared self-play: red's rows and reward in the buffer, the
#     masked minibatches, a tiny shared run.
#   - 2026-12-05: watch_episodes with a learned red; the soccer figure of a
#     self-play run. The halfway-line formation (shared.start.formation_share):
#     its layout, shares, mirror, checks, the env's start_type and the
#     per-start columns.
# ==============================================================================
"""Soccer self-play (docs/self_play_plan.md): a learned red through the ICD, mirrored spawns,
the mirror (red's view), the opponent pool, and shared training (red's rows in the buffer)."""

import csv

import numpy as np
import pytest
import torch

from marl.baselines import make_baseline
from marl.common.config import config_from_dict
from marl.common.spawn import (FORMATION_START_TYPES, START_FORMATION_BLUE,
                               START_FORMATION_RED, START_FREE_BALL, START_KICKOFF_BLUE,
                               START_KICKOFF_RED, START_KICKOFF_RED_UPFIELD, START_POSSESSION,
                               Spawn, mirror_spawn, sample_spawn)
from marl.envs import make_env
from marl.reporting.plots import fig_soccer_stages
from marl.rl.buffer import RolloutBuffer, valid_rows
from marl.rl.evaluate import (actor_policy, evaluate_head_to_head, red_policy, run_episodes,
                               summarize)
from marl.rl.networks import build_networks
from marl.rl.obs import OWN_POSSESSION
from marl.rl.reward import PassMemory, RewardModule
from marl.rl.rollout import EpisodeRecord, Featurizer
from marl.rl.self_play import OpponentPool, mirror_info, mirror_state, red_actions
from marl.rl.train import train
from marl.watch import watch_episodes


def soccer(shared=None, rl=None, run=None):
    shared = {"scenario": "soccer", **(shared or {})}
    return config_from_dict({"shared": shared,
                             "rl": {"reward": {"base": "goal"}, "kick_enabled": True, **(rl or {})},
                             "run": run or {}})


def team_actions(n, move=(0.0, 0.0), trigger=0, kick=(0.0, 0.0)):
    return [{"move": list(move), "kick_trigger": trigger, "kick_vec": list(kick)} for _ in range(n)]


@pytest.fixture
def learned_env():
    env = make_env(soccer(shared={"soccer": {"red_policy": "learned"}},
                          rl={"self_play": {"mode": "frozen"}}))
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
    assert soccer(shared={"soccer": {"red_policy": "learned"}},
                  rl={"self_play": {"mode": "frozen"}}).shared.soccer.red_policy == "learned"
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


# --- The mirror (marl/rl/self_play.py, plan §3) -------------------------------------------------
def _scene():
    """A 2v2 state (ICD §5) with no symmetry: red 1 holds the ball near blue's goal."""
    return {"step": 7,
            "blue": [{"id": 0, "pos": [-5.0, 1.0], "vel": [0.5, -0.2], "has_possession": False,
                      "calling": False},
                     {"id": 1, "pos": [2.0, -3.0], "vel": [-1.0, 0.0], "has_possession": False,
                      "calling": False}],
            "red": [{"id": 0, "pos": [4.0, 2.5], "vel": [0.0, 1.0], "has_possession": False},
                    {"id": 1, "pos": [-6.0, 0.5], "vel": [-1.5, 0.1], "has_possession": True}],
            "ball": {"pos": [-6.3, 0.5], "vel": [-1.5, 0.1], "passer": None}}


def test_mirror_state_is_its_own_inverse():
    s = _scene()
    back = mirror_state(mirror_state(s))
    for team in ("blue", "red"):
        for a, b in zip(s[team], back[team]):
            assert (a["id"], a["pos"], a["vel"], a["has_possession"]) == (
                b["id"], b["pos"], b["vel"], b["has_possession"])
    assert back["ball"]["pos"] == s["ball"]["pos"] and back["ball"]["vel"] == s["ball"]["vel"]


def test_reds_view_puts_red_on_blues_side_attacking_east():
    cfg = soccer(shared={"n_blue": 2, "n_red": 2})
    featurize = Featurizer(cfg)
    view = mirror_state(_scene())
    assert view["blue"][1]["pos"] == [6.0, -0.5] and view["blue"][1]["has_possession"]
    obs, _ = featurize(view)
    half = np.array(cfg.shared.field_size) / 2
    # red 1, about to score in blue's (west) goal, sees itself near the goal it attacks (east)
    np.testing.assert_allclose(obs[1, :2], [6.0 / 8.0, -0.5 / 5.0], rtol=1e-6)
    assert obs[1, OWN_POSSESSION] == 1.0
    attacking = obs[1, -4:-2] * half
    np.testing.assert_allclose(attacking, [8.0 - 6.0, 0.5], rtol=1e-5)


def test_a_point_symmetric_scene_looks_the_same_to_both_teams():
    s = {"step": 0,
         "blue": [{"id": 0, "pos": [-3.0, 1.0], "vel": [1.0, 0.0], "has_possession": False},
                  {"id": 1, "pos": [-1.0, -2.0], "vel": [0.0, 0.5], "has_possession": False}],
         "red": [{"id": 0, "pos": [3.0, -1.0], "vel": [-1.0, 0.0], "has_possession": False},
                 {"id": 1, "pos": [1.0, 2.0], "vel": [0.0, -0.5], "has_possession": False}],
         "ball": {"pos": [0.0, 0.0], "vel": [0.0, 0.0]}}
    featurize = Featurizer(soccer(shared={"n_blue": 2, "n_red": 2}))
    blue_obs, blue_cin = featurize(s)
    red_obs, red_cin = featurize(mirror_state(s))
    np.testing.assert_allclose(blue_obs, red_obs, atol=1e-7)
    np.testing.assert_allclose(blue_cin, red_cin, atol=1e-7)


def test_mirror_info_swaps_every_event():
    info = {"events": [{"type": "kick", "agent": ("red", 1)},
                       {"type": "possession_change", "from": ("red", 1), "to": None},
                       {"type": "possession_change", "from": None, "to": ("blue", 0)},
                       {"type": "goal", "team": "blue", "scorer": ("blue", 0), "own_goal": False,
                        "carried": True}],
            "kick_applied": [False, False]}
    view = mirror_info(info, n_red=2)
    assert view["events"] == [{"type": "kick", "agent": ("blue", 1)},
                              {"type": "possession_change", "from": ("blue", 1), "to": None},
                              {"type": "possession_change", "from": None, "to": ("red", 0)},
                              {"type": "goal", "team": "red", "scorer": ("red", 0),
                               "own_goal": False, "carried": True}]
    assert view["kick_applied"] == [False, True]
    assert mirror_info(view, n_red=2)["events"] == info["events"]


def test_red_actions_rotate_back_to_the_world():
    view = {"blue": [{"move": [1.0, -0.5], "kick_trigger": 1, "kick_vec": [0.25, 0.0], "call": 1}]}
    assert red_actions(view) == [{"move": [-1.0, 0.5], "kick_trigger": 1,
                                  "kick_vec": [-0.25, -0.0]}]


def test_red_reward_is_blues_mirror():
    cfg = soccer(shared={"n_blue": 2, "n_red": 2},
                 rl={"reward": {"base": "goal", "shaping": [
                     {"name": "pbrs_ball_to_goal", "enabled": True, "coef": 1.0}]}})
    rewards = RewardModule(cfg)
    s = _scene()
    s_next = mirror_state(mirror_state(s))
    s_next["ball"]["pos"] = [-8.3, 0.5]  # red 1 carries the ball into blue's goal
    s_next["ball"]["passer"] = None
    info = {"events": [{"type": "goal", "team": "red", "scorer": ("red", 1), "own_goal": False,
                        "carried": True}], "kick_applied": [False, False]}
    acts = {"blue": team_actions(2)}
    blue = rewards.parts(s, acts, s_next, True, False, info, rewards.new_episode())
    red = rewards.parts(mirror_state(s), acts, mirror_state(s_next), True, False,
                        mirror_info(info, 2), rewards.new_episode())
    assert blue.base == pytest.approx(-red.base) and red.base > 0
    # pbrs_ball_to_goal mid-game: the ball rolls 1 m west, toward red's target, away from blue's
    s_next["ball"]["pos"] = [-7.3, 0.5]
    no_event = {"events": [], "kick_applied": [False, False]}
    blue = rewards.parts(s, acts, s_next, False, False, no_event, rewards.new_episode())
    red = rewards.parts(mirror_state(s), acts, mirror_state(s_next), False, False,
                        mirror_info(no_event, 2), rewards.new_episode())
    assert red.shaping > 0 > blue.shaping


# --- The opponent pool and frozen self-play (plan §4.2-§4.5) -----------------------------------
def self_play_cfg(mode="frozen", n=1, self_play=None, run=None, shared=None, ppo=None):
    return soccer(shared={"n_blue": n, "n_red": n, "soccer": {"red_policy": "learned"},
                          "max_episode_steps": 60, **(shared or {})},
                  rl={"self_play": {"mode": mode, **(self_play or {})},
                      "ppo": {"rollout_steps": 128, "num_minibatches": 4, "update_epochs": 2,
                              **(ppo or {})}},
                  run={"total_steps": 384, "eval_every": 1, "eval_episodes": 4, **(run or {})})


def test_self_play_config_checks():
    self_play_cfg()
    with pytest.raises(ValueError, match="go together"):
        soccer(shared={"soccer": {"red_policy": "learned"}})
    with pytest.raises(ValueError, match="go together"):
        soccer(rl={"self_play": {"mode": "shared"}})
    with pytest.raises(ValueError, match="n_blue = n_red"):
        soccer(shared={"n_blue": 2, "n_red": 1, "soccer": {"red_policy": "learned"}},
               rl={"self_play": {"mode": "shared"}})
    with pytest.raises(ValueError, match="passer_obs"):
        soccer(shared={"soccer": {"red_policy": "learned"}},
               rl={"self_play": {"mode": "frozen"}, "passer_obs": True})
    with pytest.raises(ValueError, match="sum"):
        self_play_cfg(self_play={"latest_share": 0.8, "scripted_share": 0.3})
    with pytest.raises(ValueError, match="self_play_mode|mode"):
        self_play_cfg(mode="league")


def test_pool_draws_by_share_and_keeps_the_start():
    cfg = self_play_cfg(self_play={"latest_share": 0.5, "scripted_share": 0.2, "pool_size": 3,
                                   "pool_recent": 0.5})
    featurize = Featurizer(cfg)
    actor, _ = build_networks(cfg, featurize.obs_dim, featurize.state_dim)
    pool = OpponentPool(cfg, actor)
    for it in range(0, 60, 10):
        pool.add(actor, it)
    assert [o.iteration for o in pool.snapshots] == [0, 30, 40, 50]  # the start + the newest 3
    assert pool.start.iteration == 0 and pool.lagged(55).iteration == 0  # eval_lag 50
    assert pool.lagged(100).iteration == 50
    rng = np.random.default_rng(0)
    picks = [pool.pick(rng) for _ in range(4000)]
    kinds = [o.kind for o in picks]
    assert abs(kinds.count("latest") / 4000 - 0.5) < 0.03
    assert abs(kinds.count("scripted") / 4000 - 0.2) < 0.03
    # pool_recent 0.5 of 4 snapshots: the newest 2
    assert {o.iteration for o in picks if o.kind == "pool"} == {40, 50}
    assert all(o.actor is actor for o in picks if o.kind == "latest")


def test_a_snapshot_is_a_frozen_copy():
    cfg = self_play_cfg()
    featurize = Featurizer(cfg)
    actor, _ = build_networks(cfg, featurize.obs_dim, featurize.state_dim)
    pool = OpponentPool(cfg, actor)
    pool.add(actor, 0)
    with torch.no_grad():
        for param in actor.parameters():
            param.add_(1.0)
    snap = pool.start.actor
    assert snap is not actor
    assert not torch.equal(next(snap.parameters()), next(actor.parameters()))
    assert not any(param.requires_grad for param in snap.parameters())


def test_eval_without_a_red_plays_the_scripted_red():
    cfg = self_play_cfg(self_play={"scripted_policy": "dribble"})
    env = make_env(cfg)
    try:
        records = run_episodes(env, make_baseline("still", cfg.shared), cfg, RewardModule(cfg),
                               range(3))
    finally:
        env.close()
    assert all(r.outcome in ("win", "loss", "draw") for r in records)


def test_head_to_head_of_an_actor_with_itself():
    cfg = self_play_cfg(n=2)
    featurize = Featurizer(cfg)
    actor, _ = build_networks(cfg, featurize.obs_dim, featurize.state_dim)
    env = make_env(cfg)
    try:
        records = evaluate_head_to_head(env, cfg, actor, actor, featurize, RewardModule(cfg))
    finally:
        env.close()
    assert len(records) == cfg.run.eval_episodes


@pytest.mark.parametrize("mode", ["frozen", "shared"])
def test_tiny_self_play_training_run(tmp_path, mode):
    cfg = self_play_cfg(mode=mode, n=2,
                        self_play={"latest_share": 0.4, "scripted_share": 0.3,
                                   "snapshot_every": 1, "eval_lag": 1},
                        shared={"start": {"mirror_share": 0.5}})
    result = train(cfg, tmp_path / mode, log=lambda _msg: None)
    with open(tmp_path / mode / "train.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(tmp_path / mode / "eval.csv", encoding="utf-8") as f:
        evals = list(csv.DictReader(f))
    assert len(rows) == 3 and result.iterations == 3
    for kind in ("latest", "pool", "scripted"):
        assert f"ep_win_rate_vs_{kind}" in rows[0]
    assert sum(int(r[f"ep_n_vs_{k}"]) for r in rows for k in ("latest", "pool", "scripted")) > 0
    for name in ("start", "lag"):
        assert f"win_rate_vs_{name}" in evals[0]
    assert evals[-1]["lag_iteration"] == "2"  # eval_lag 1: the snapshot one iteration back
    if mode == "shared":  # red's rows trained in some steps (its latest-self games), not all
        trained = [float(r["red_rows_trained"]) for r in rows]
        assert 0 < sum(trained) and all(0 <= x <= 1 for x in trained)
    else:
        assert "red_rows_trained" not in rows[0]
    assert fig_soccer_stages(tmp_path / mode, tmp_path).is_file()  # the self-play panel


# --- Shared self-play: red's rows train too (plan §4.4) ----------------------------------------
def _shared_buffer(red_valid):
    """A 4-step buffer, 2 blue + 2 red rows; each row's obs is its own id t * 4 + i."""
    buf = RolloutBuffer(4, 4, 3, 2, {"move": 2}, n_blue=2)
    for t in range(4):
        ids = np.arange(4, dtype=np.float32) + 4 * t
        buf.add(obs=np.repeat(ids[:, None], 3, axis=1), critic_in=np.zeros((4, 2)),
                samples={"move": np.full((4, 2), 0.5)}, log_prob=np.zeros(4), value=np.zeros(4),
                next_value=np.zeros(4), reward=1.0, terminated=False, truncated=False,
                effective_terminal=False, red_reward=-1.0, red_valid=red_valid(t))
    return buf


def test_red_rows_get_reds_reward():
    buf = _shared_buffer(lambda t: True)
    buf.compute_advantages(gamma=0.9, lam=1.0)
    assert np.all(buf.advantages[:, :2] > 0) and np.all(buf.advantages[:, 2:] < 0)
    np.testing.assert_allclose(buf.advantages[:, :2], -buf.advantages[:, 2:])


def test_minibatches_leave_out_rows_red_didnt_play():
    buf = _shared_buffer(lambda t: t % 2 == 0)  # red trains at steps 0 and 2 only
    buf.compute_advantages(gamma=0.9, lam=1.0)
    seen = np.concatenate([mb.obs[:, 0].numpy() for mb in
                           buf.minibatches(3, np.random.default_rng(0))])
    want = [4 * t + i for t in range(4) for i in range(4) if i < 2 or t % 2 == 0]
    assert sorted(seen.tolist()) == want  # 12 rows, split 4 / 4 / 4
    assert valid_rows(buf, buf.advantages).shape == (12,)


def test_without_red_rows_the_split_is_unchanged():
    def split(buf):
        buf.compute_advantages(gamma=0.9, lam=1.0)
        return [mb.obs[:, 0].numpy().tolist() for mb in buf.minibatches(4, np.random.default_rng(3))]
    plain = RolloutBuffer(4, 4, 3, 2, {"move": 2})
    for t in range(4):
        ids = np.arange(4, dtype=np.float32) + 4 * t
        plain.add(obs=np.repeat(ids[:, None], 3, axis=1), critic_in=np.zeros((4, 2)),
                  samples={"move": np.full((4, 2), 0.5)}, log_prob=np.zeros(4),
                  value=np.zeros(4), next_value=np.zeros(4), reward=1.0, terminated=False,
                  truncated=False, effective_terminal=False)
    assert split(plain) == split(_shared_buffer(lambda t: True))


# --- Watching self-play (marl/watch.py) --------------------------------------------------------
@pytest.mark.parametrize("with_red", [True, False])
def test_watch_plays_red_with_an_actor_or_the_scripted_red(with_red):
    cfg = self_play_cfg()
    featurize = Featurizer(cfg)
    actor, _ = build_networks(cfg, featurize.obs_dim, featurize.state_dim)
    red = red_policy(actor, featurize) if with_red else None
    env = make_env(cfg)
    try:
        results = watch_episodes(env, actor_policy(actor, featurize), range(2), cfg,
                                 speed=float("inf"), log=lambda _m: None, sleep=lambda _s: None,
                                 red=red)
    finally:
        env.close()
    assert len(results) == 2


# --- The halfway-line formation (shared.start.formation_share, 2026-12-08) ---------------------
def formation_spawn(seed, n_blue=2, n_red=2, **start):
    s = soccer(shared={"n_blue": n_blue, "n_red": n_red,
                       "start": {"formation_share": 1.0, **start}}).shared
    return s, sample_spawn(np.random.default_rng(seed), scenario="soccer", n_blue=n_blue,
                           n_red=n_red, field_size=s.field_size, player_radius=s.player_radius,
                           possession_radius=s.possession_radius,
                           options=s.start.to_reset_options())


@pytest.mark.parametrize("n", [1, 2, 3])
def test_formation_lines_the_teams_up_at_the_halfway_line(n):
    types = []
    for seed in range(300):
        s, sp = formation_spawn(seed, n, n)
        st = s.start
        d, j, off = st.formation_distance, st.formation_jitter, st.formation_ball_offset
        types.append(sp.start_type)
        assert sp.start_type in FORMATION_START_TYPES and sp.holder is None
        blue, red = np.array(sp.blue_pos), np.array(sp.red_pos)
        ball = np.array(sp.ball_pos)
        lines = (np.arange(n) - (n - 1) / 2) * st.formation_spacing
        assert np.all(np.abs(blue[:, 0] + d) <= j) and np.all(np.abs(red[:, 0] - d) <= j)
        assert np.all(np.abs(blue[:, 1] - lines) <= j) and np.all(np.abs(red[:, 1] - lines) <= j)
        toward_blue = sp.start_type == START_FORMATION_BLUE
        assert abs(ball[0] - (-off if toward_blue else off)) <= j and abs(ball[1]) <= j
        to_blue = np.linalg.norm(blue - ball, axis=-1).min()
        to_red = np.linalg.norm(red - ball, axis=-1).min()
        assert (to_blue < to_red) == toward_blue  # the favoured team is nearer
        assert min(to_blue, to_red) > s.possession_radius  # loose
        players = np.concatenate([blue, red])
        gaps = np.linalg.norm(players[:, None] - players[None], axis=-1)
        assert gaps[np.triu_indices(len(players), 1)].min() >= st.min_clearance
    assert types.count(START_FORMATION_BLUE) / len(types) == pytest.approx(0.5, abs=0.08)


def test_formation_share_is_its_share_and_zero_draws_as_before():
    n = 1000
    types = [formation_spawn(seed, formation_share=0.3)[1].start_type for seed in range(n)]
    assert sum(t in FORMATION_START_TYPES for t in types) / n == pytest.approx(0.3, abs=0.04)
    # the rest are the usual starts
    assert {t for t in types if t not in FORMATION_START_TYPES} <= {START_FREE_BALL,
                                                                     START_POSSESSION}
    base = soccer(shared={"n_blue": 2, "n_red": 2}).shared
    for seed in range(50):  # 0: exactly the draws of a config without the option
        _, sp = formation_spawn(seed, formation_share=0.0)
        assert sp == sample_spawn(np.random.default_rng(seed), scenario="soccer", n_blue=2,
                                  n_red=2, field_size=base.field_size,
                                  player_radius=base.player_radius,
                                  possession_radius=base.possession_radius,
                                  options=base.start.to_reset_options())


def test_a_mirrored_formation_has_the_ball_toward_the_other_team():
    _, sp = formation_spawn(0)
    m = mirror_spawn(sp)
    assert {sp.start_type, m.start_type} == set(FORMATION_START_TYPES)
    assert m.ball_pos == (-sp.ball_pos[0], -sp.ball_pos[1]) and m.mirrored


def test_formation_options_are_checked():
    with pytest.raises(ValueError, match="formation_share needs the soccer scenario"):
        config_from_dict({"shared": {"start": {"formation_share": 0.5}}})
    for bad in ({"formation_share": 1.5}, {"formation_distance": 0.0},
                {"formation_spacing": -1.0}, {"formation_ball_offset": 0.0},
                {"formation_ball_offset": 1.0}, {"formation_jitter": -0.1}):
        with pytest.raises(ValueError, match="formation"):
            soccer(shared={"start": bad})


def test_env_reports_and_places_a_formation():
    cfg = soccer(shared={"n_blue": 2, "n_red": 2})
    env = make_env(cfg)
    try:
        s, info = env.reset(seed=5, options={**cfg.shared.start.to_reset_options(),
                                             "formation_share": 1.0})
        assert info["start_type"] in FORMATION_START_TYPES
        assert not any(p["has_possession"] for p in s["blue"] + s["red"])  # the ball is loose
        assert all(p["pos"][0] < 0 for p in s["blue"]) and all(p["pos"][0] > 0 for p in s["red"])
    finally:
        env.close()


def test_summarize_counts_formations_apart_from_the_usual_starts():
    records = [EpisodeRecord(100, True, False, st, 1.0, outcome=o) for st, o in
               ((START_FREE_BALL, "win"), (START_FORMATION_BLUE, "win"),
                (START_FORMATION_RED, "loss"), (START_FORMATION_RED, "win"))]
    out = summarize(records, by_start=True, formations=True)
    assert (out["n_normal"], out["win_rate_normal"]) == (1, 1.0)
    assert (out["n_formation_blue"], out["n_formation_red"]) == (1, 2)
    assert out["win_rate_formation_red"] == 0.5
    assert "n_formation_blue" not in summarize(records, by_start=True)  # only runs that use it


def test_training_logs_formation_columns_only_when_its_starts_can_draw_it(tmp_path):
    def first_row(name, share):
        cfg = soccer(shared={"max_episode_steps": 30, "start": {"formation_share": share}},
                     rl={"ppo": {"rollout_steps": 128, "num_minibatches": 4, "update_epochs": 1}},
                     run={"total_steps": 128, "eval_every": 1, "eval_episodes": 2})
        out = train(cfg, tmp_path / name, log=lambda _m: None).out_dir
        with open(out / "train.csv", newline="", encoding="utf-8") as f:
            return next(csv.DictReader(f))

    row = first_row("formation", 0.5)
    counts = {st: int(row[f"ep_n_{st}"]) for st in ("normal", *FORMATION_START_TYPES)}
    assert sum(counts.values()) == int(row["ep_episodes"])
    assert counts["normal"] < sum(counts.values())
    assert "ep_n_formation_blue" not in first_row("usual", 0.0)
