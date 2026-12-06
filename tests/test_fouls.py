# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-12-05
# Author:  Austin Beinder
# Usage:
#   - 2026-12-05: Generated this file: tests for soccer fouls (docs/foul_plan.md)
#     through the ICD: the config checks, the foul event, the free kick's
#     possession change and the contact times in s; then the RL side: parsing,
#     rl.contact_obs, the warm start, the mirror, the foul prices, the per-player
#     charge in the buffer and a short training run with the figure's panel;
#     free_kicks = "possession" and rl.reward.contact_individual.
# ==============================================================================
"""Tests for soccer fouls (docs/foul_plan.md). The env side of the ICD: ``shared.soccer.fouls`` and
its checks, the ``foul`` event, the free kick's possession change, and each player's contact
times in ``s``. The RL side: parsing the contact times, ``rl.contact_obs`` in the observation and
the critic's state, the warm start that adds them, the mirror, the foul prices in the goal reward,
the fouling player's own charge in the buffer, and a short training run. The game's own rules are
tested in ``pybulletGame/tests/soccer_env_test.py``."""

import csv

import numpy as np
import pytest
import torch

from marl.common.config import config_from_dict, config_to_dict
from marl.envs import make_env
from marl.reporting.plots import fig_soccer_stages
from marl.rl.buffer import RolloutBuffer
from marl.rl.checkpoint import warm_start
from marl.rl.networks import MOVE, build_networks
from marl.rl.obs import ObsBuilder
from marl.rl.reward import RewardModule
from marl.rl.rollout import Featurizer
from marl.rl.self_play import mirror_event, mirror_info, mirror_state
from marl.rl.state import StateFlattener, parse_state
from marl.rl.train import train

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


def test_possession_free_kicks_leave_a_loose_ball_loose():
    # 2026-12-06 (docs/foul_plan.md §10.1): the ball was loose when the contact began
    env = make_env(soccer(shared={"soccer": {**FOULS, "free_kicks": "possession"}}))
    try:
        s, info, fouls = push(env)
    finally:
        env.close()
    assert fouls[0]["charged"] == [("blue", 0)] and fouls[0]["team"] == "blue"
    assert fouls[0]["free_kick"] is None
    assert not any(e["type"] == "possession_change" for e in info["events"])
    assert not s["red"][0]["has_possession"]
    with pytest.raises(ValueError, match="free_kicks"):
        soccer(shared={"soccer": {**FOULS, "free_kicks": "sometimes"}})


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


# --- The RL side ------------------------------------------------------------------------------
def entity(i, pos, opp, mate, has=False):
    return {"id": i, "pos": list(pos), "vel": [0.0, 0.0], "has_possession": has,
            "contact_opponents": list(opp), "contact_teammates": list(mate)}


# blue 0 leans on red 0 (0.5 s) and touches blue 1 (0.2 s); red 1 is far away
S_2V2 = {"step": 3,
         "blue": [entity(0, (0.0, 0.0), [0.5, 0.0], [0.0, 0.2]),
                  entity(1, (-3.0, 0.0), [0.0, 0.0], [0.2, 0.0])],
         "red": [entity(0, (0.5, 0.0), [0.5, 0.0], [0.0, 0.0]),
                 entity(1, (5.0, 0.0), [0.0, 0.0], [0.0, 0.0])],
         "ball": {"pos": [0.0, -3.0], "vel": [0.0, 0.0]}}


def fouls_cfg(rl=None, shared=None, run=None):
    return soccer(shared={"n_blue": 2, "n_red": 2, "soccer": {**FOULS, "teammate_fouls": True},
                          **(shared or {})},
                  rl={"contact_obs": True, **(rl or {})}, run=run)


def plain(s):
    """``s`` without the contact times."""
    drop = ("contact_opponents", "contact_teammates")
    return {**s, **{team: [{k: v for k, v in e.items() if k not in drop} for e in s[team]]
                    for team in ("blue", "red")}}


def test_contact_times_parse_on_every_player_or_none():
    st = parse_state(S_2V2, 2, 2)
    np.testing.assert_array_equal(st.blue_contact_opp, [[0.5, 0.0], [0.0, 0.0]])
    np.testing.assert_array_equal(st.blue_contact_mate, [[0.0, 0.2], [0.2, 0.0]])
    assert parse_state(plain(S_2V2), 2, 2).blue_contact_opp is None
    half = plain(S_2V2)
    half["blue"][0] = S_2V2["blue"][0]
    with pytest.raises(ValueError, match="every player"):
        parse_state(half, 2, 2)
    bad = {**S_2V2, "red": [entity(0, (0.5, 0.0), [0.5], [0.0, 0.0]), S_2V2["red"][1]]}
    with pytest.raises(ValueError, match="list of 2"):
        parse_state(bad, 2, 2)


def test_contact_obs_adds_one_column_per_teammate_and_red_slot():
    cfg = fouls_cfg()
    st = parse_state(S_2V2, 2, 2)
    obs = ObsBuilder(cfg.shared, contact_obs=True)(st)
    # self 0-4 | teammate 5-11 | reds 12-18, 19-25 (nearest first) | ball 26-31 | goals 32-35
    assert obs.shape == (2, 36)
    np.testing.assert_allclose(obs[0, [11, 18, 25]], [0.2, 0.5, 0.0])  # blue 1, red 0, red 1
    np.testing.assert_allclose(obs[1, [11, 18, 25]], [0.2, 0.0, 0.0])  # blue 1 touches no red
    np.testing.assert_array_equal(np.delete(obs, [11, 18, 25], axis=1),
                                  ObsBuilder(cfg.shared)(parse_state(plain(S_2V2), 2, 2)))
    # the critic: each player's longest contact with an opponent and with a teammate
    flat = StateFlattener(cfg.shared, contact_obs=True)(st)
    # blues 0-6, 7-13 | reds 14-20, 21-27 | ball 28-31
    np.testing.assert_allclose(flat[[5, 6, 12, 13, 19, 20, 26, 27]],
                               [0.5, 0.2, 0.0, 0.2, 0.5, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(np.delete(flat, [5, 6, 12, 13, 19, 20, 26, 27]),
                                  StateFlattener(cfg.shared)(parse_state(plain(S_2V2), 2, 2)))


def test_contact_fractions_are_capped_at_one():
    cfg = fouls_cfg(shared={"soccer": {**FOULS, "foul_time": 0.25}})
    obs = ObsBuilder(cfg.shared, contact_obs=True)(parse_state(S_2V2, 2, 2))
    assert obs[0, 18] == 1.0  # 0.5 s of a 0.25 s foul time


def test_contact_obs_needs_fouls():
    with pytest.raises(ValueError, match="contact_obs needs"):
        soccer(shared={"soccer": {"red_policy": "learned"}}, rl={"contact_obs": True})


def test_a_warm_start_adds_the_contact_columns_and_keeps_the_old_outputs():
    old = soccer(shared={"n_blue": 2, "n_red": 2, "soccer": {"red_policy": "learned"}})
    new = fouls_cfg()
    torch.manual_seed(0)
    f1 = Featurizer(old)
    actor1, critic1 = build_networks(old, f1.obs_dim, f1.state_dim)
    torch.manual_seed(1)
    f2 = Featurizer(new)
    actor2, critic2 = build_networks(new, f2.obs_dim, f2.state_dim)
    ckpt = {"actor": actor1.state_dict(), "critic": critic1.state_dict(),
            "config": config_to_dict(old)}
    assert warm_start(actor2, critic2, ckpt, new) == ([], True)  # same task and reward
    obs2, cin2 = f2(S_2V2)
    obs1, cin1 = f1(plain(S_2V2))
    with torch.no_grad():  # zero columns: the contact times change nothing yet
        torch.testing.assert_close(actor2.distributions(torch.as_tensor(obs2))[MOVE].mean,
                                   actor1.distributions(torch.as_tensor(obs1))[MOVE].mean)
        torch.testing.assert_close(critic2(torch.as_tensor(cin2)), critic1(torch.as_tensor(cin1)))


FOUL = {"type": "foul", "kind": "opponent", "players": [("blue", 1), ("red", 0)],
        "charged": [("blue", 1)], "team": "blue", "free_kick": ("red", 0), "carrier": False,
        "contact_time": 1.0}
OFFSETTING = {**FOUL, "charged": [("blue", 1), ("red", 0)], "team": None, "free_kick": None}


def test_the_mirror_swaps_foul_events_and_keeps_contact_times():
    assert mirror_event(FOUL) == {**FOUL, "players": [("red", 1), ("blue", 0)],
                                  "charged": [("red", 1)], "team": "red", "free_kick": ("blue", 0)}
    assert mirror_event(mirror_event(OFFSETTING)) == OFFSETTING
    assert mirror_event(OFFSETTING)["team"] is None
    red_view = mirror_state(S_2V2)
    assert red_view["blue"][0]["contact_opponents"] == [0.5, 0.0]  # red 0's, now blue 0
    st = parse_state(red_view, 2, 2)  # parses: red's view of the contacts
    np.testing.assert_array_equal(st.red_contact_opp, [[0.5, 0.0], [0.0, 0.0]])


def test_a_foul_is_a_fraction_of_a_goal_for_the_other_side():
    cfg = fouls_cfg()
    rf = RewardModule(cfg)
    scale = 1.0 - cfg.gamma

    def total(*events):
        info = {"events": list(events), "kick_applied": [False, False]}
        return rf.parts(S_2V2, {}, S_2V2, False, False, info).base * scale

    assert total(FOUL) == pytest.approx(-0.25)
    assert total(mirror_event(FOUL)) == pytest.approx(0.25)  # red's foul: blue gains
    teammate = {**FOUL, "kind": "teammate", "players": [("blue", 0), ("blue", 1)],
                "free_kick": None}
    assert total(teammate) == pytest.approx(-0.2)
    assert total(OFFSETTING) == 0.0
    # red's view of blue's foul: red gains (the mirror makes the reward zero-sum)
    red_info = mirror_info({"events": [FOUL], "kick_applied": [False, False]}, 2)
    assert rf.parts(mirror_state(S_2V2), {}, mirror_state(S_2V2), False, False,
                    red_info).base * scale == pytest.approx(0.25)
    # and the player at fault pays on its own
    np.testing.assert_allclose(rf.individual({"events": [FOUL]}, 2), [0.0, -0.25])
    np.testing.assert_allclose(rf.individual({"events": [OFFSETTING]}, 2), [0.0, -0.25])
    np.testing.assert_allclose(rf.individual(red_info, 2), [0.0, 0.0])  # red 0 wasn't charged
    # 2026-12-06: contact_individual charges both players of the contact, at fault or not
    rf = RewardModule(fouls_cfg(rl={"reward": {"base": "goal", "contact_individual": 0.1}}))
    np.testing.assert_allclose(rf.individual({"events": [FOUL]}, 2), [0.0, -0.35])
    np.testing.assert_allclose(rf.individual(red_info, 2), [-0.1, 0.0])  # red 0, blue 0 in its view
    np.testing.assert_allclose(rf.individual({"events": [OFFSETTING]}, 2), [0.0, -0.35])


def filled_buffer(individual, charge):
    """Four steps of reward 0.1 for 2 rows; step 1 adds ``charge`` per row (if individual)."""
    buf = RolloutBuffer(4, 2, 3, 3, {"move": 2}, individual=individual)
    for t in range(4):
        buf.add(obs=np.zeros((2, 3)), critic_in=np.zeros((2, 3)),
                samples={"move": np.zeros((2, 2))}, log_prob=np.zeros(2), value=np.zeros(2),
                next_value=np.zeros(2), reward=0.1, terminated=t == 3, truncated=False,
                effective_terminal=t == 3, agent_reward=charge if t == 1 else None)
    buf.compute_advantages(0.9, 1.0)
    return buf


def test_the_buffer_adds_each_rows_own_charge_to_its_team_reward():
    base = filled_buffer(False, None)
    charged = filled_buffer(True, [0.0, -0.25])
    np.testing.assert_array_equal(charged.advantages[:, 0], base.advantages[:, 0])  # blue 0: same
    assert charged.advantages[1, 1] == pytest.approx(base.advantages[1, 1] - 0.25)
    assert charged.advantages[0, 1] == pytest.approx(base.advantages[0, 1] - 0.9 * 0.25)
    with pytest.raises(ValueError, match="no per-row rewards"):
        filled_buffer(False, [0.0, -0.25])


def test_a_short_self_play_run_with_fouls_logs_them(tmp_path):
    cfg = fouls_cfg(shared={"field_size": [8.0, 5.0], "max_episode_steps": 100,
                            "soccer": {**FOULS, "teammate_fouls": True, "foul_time": 0.25}},
                    rl={"self_play": {"mode": "shared", "latest_share": 0.6, "scripted_share": 0.2,
                                      "snapshot_every": 1, "eval_lag": 1},
                        "ppo": {"rollout_steps": 256, "num_minibatches": 4, "update_epochs": 1}},
                    run={"total_steps": 512, "eval_every": 1, "eval_episodes": 2,
                         "env": "pybullet"})
    result = train(cfg, tmp_path / "run", log=lambda _: None)
    with open(result.out_dir / "train.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {"ep_fouls_blue", "ep_teammate_fouls_red", "ep_offsetting_fouls",
            "ep_contact_share"} <= set(rows[0])
    with open(result.out_dir / "eval.csv", newline="") as fh:
        evals = list(csv.DictReader(fh))
    assert evals[0]["fouls_blue"] == "nan"  # eval.csv's scripted games call no fouls
    assert evals[0]["contact_share_vs_start"] != "nan"  # the head-to-head games do
    assert fig_soccer_stages(result.out_dir, tmp_path).is_file()  # with the fouls panel
