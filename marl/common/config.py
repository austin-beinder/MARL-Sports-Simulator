# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-10-10
# Author:  JC Stinson III (LifeHackerIII)
# Usage:
#   - 2026-10-10: Generated this entire file: the config schema (shared ICD §10
#     keys + RL-only keys), TOML loading, strict unknown-key rejection,
#     validation at load, and the derived discount factor (design #19, #21). Set
#     the red_max_speed default to the calibrated 1.8 (step 10).
#   - 2026-10-18: Added run.env ("mock" | "pybullet") to pick the env
#     train/report/calibrate use. (Austin Beinder)
#   - 2026-11-01: run.env now defaults to "pybullet" (the mock is opt-in), and
#     saved_config_from_dict loads saved runs from before run.env existed as
#     mock (backlog task 3).
#   - 2026-11-07: Kicking: rl.kick_enabled is built (PyBullet only), added
#     shared.ball_damping (0.2, then 0.4: kicks max out near 5 m instead of 10
#     m, so kicking the ball away isn't always the best move), and
#     max_kick_speed is now used. Added shared.start.max_ball_dist (free ball
#     spawns near a blue), which the curriculum grows, and
#     shared.free_speed_factor (blue's speed without the ball), for a curriculum
#     stage where blue is always slower than red. Scenarios, with their reward
#     bases: passing_drill (frozen blues pass against a slow red; its pass
#     shaping terms and the shared.start.drill_radius reset option),
#     pass_practice (one kick to a frozen teammate, no red; the
#     shared.start.pass_distance reset option), pass_practice_moving (pass
#     practice with the blues free to move, PASS_PRACTICE_SCENARIOS; later run
#     to the time limit with the pass_catch base, paid per catch, plus the
#     receiver_spacing shaping term and rl.reward.spacing_distance) and
#     claim_ball (base reward claim, and the call_yield shaping term, which
#     needs rl.call_enabled). Also rl.reward.min_pass_distance and
#     rl.reward.pass_length_bonus; the kicker_clearance, call_accuracy and
#     dead_ball shaping term names; shared.start.catch_start_mix;
#     rl.new_player_init (zero | random: how a warm start that grows a team sets
#     the new players' input columns); rl.passer_obs and
#     rl.reward.return_pass_factor (pass rotation); rl.call_enabled. Pylint
#     cleanup: wrapped lines over 100 characters; no behaviour change.
#     (Austin Beinder)
#   - 2026-11-23: The soccer scenario (PyBullet only), its goal base reward,
#     the pbrs_ball_to_goal shaping term and the [shared.soccer] table (goal
#     size), from docs/soccer_env_plan.md. (Austin Beinder)
#   - 2026-11-23: shared.soccer.red_policy ("chase" or "dribble"), from
#     docs/red_dribble_plan.md. (Austin Beinder)
#   - 2026-11-24: shared.soccer.red_carry_speed_factor (a red carrier's speed
#     as a fraction of red_max_speed). (Austin Beinder)
#   - 2026-11-24: rl.ppo.lr_decay ("none" or "linear" to 0 over the run).
#     (Austin Beinder)
#   - 2026-11-24: The soccer kickoff layout start options (soccer_start_mix,
#     ball_spot_weights, red_ball_share, near_ball_dist, opponent_ball_dist,
#     upfield_share). (Austin Beinder)
#   - 2026-11-25: Citation cleanup (backlog task 9): one Usage entry per PR,
#     oldest first; folded the function-level citations into this header; no
#     behaviour change.
#   - 2026-11-28: Usage entries put in date order; no behaviour change.
#   - 2026-12-05: Self-play (docs/self_play_plan.md): red_policy "learned" and
#     shared.start.mirror_share. (Austin Beinder)
#   - 2026-12-05: The [rl.self_play] table (the opponent pool, plan §4.4) and
#     its checks; soccer fouls (docs/foul_plan.md): the [shared.soccer] foul
#     keys, rl.contact_obs and the rl.reward foul values; then
#     shared.soccer.free_kicks and rl.reward.contact_individual (plan §10.1);
#     the halfway-line formation start options (formation_share,
#     formation_distance, formation_spacing, formation_ball_offset,
#     formation_jitter); rl.ppo.lr_decay_steps and rl.ppo.lr_floor (a decay
#     over a set number of steps, then held); rl.reward.time_cost (soccer: a
#     cost per second of play, for both teams). (Austin Beinder)
# ==============================================================================
"""Configuration schema, TOML loading and validation.

The config has three parts:

* ``shared`` -- values the env and the RL layer must agree on (ICD §10).
* ``rl``     -- RL-only settings (design decisions #1, #11-#14, #19, #21; PPO defaults D).
* ``run``    -- seeds, training budget, evaluation schedule, output directory.

Everything is validated at load (#21): an unknown key or option value raises
``ValueError``; an option that exists in the interface but is not built yet
raises ``NotImplementedError``.

This module is torch-free on purpose, so the env owner can import it.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import tomllib
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --- Option values ---------------------------------------------------------
# name -> (built values, interface-only values). Interface-only values raise
# NotImplementedError ("design the interface, defer the implementation", #21).
OPTIONS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    # AI GENERATED (drills; claim_ball 2026-11-14)
    "scenario": (frozenset({"keepaway", "goto_target", "passing_drill", "pass_practice",
                            "pass_practice_moving", "claim_ball",
                            "soccer"}), frozenset()),  # AI GENERATED (2026-11-23: soccer)
    "critic_input": (frozenset({"local", "global"}), frozenset()),
    "horizon_mode": (frozenset({"infinite"}), frozenset({"finite"})),
    "obs_ordering": (frozenset({"distance"}), frozenset({"index"})),
    "obs_mode": (frozenset({"full"}), frozenset({"radius"})),
    "env": (frozenset({"mock", "pybullet"}), frozenset()),  # AI GENERATED
    "new_player_init": (frozenset({"zero", "random"}), frozenset()),  # AI GENERATED (2026-11-12)
    # AI GENERATED (2026-11-23: soccer; "learned" 2026-12-05: self-play)
    "red_policy": (frozenset({"chase", "dribble", "learned"}), frozenset()),
    "free_kicks": (frozenset({"always", "possession"}), frozenset()),  # AI GENERATED (2026-12-06)
    "lr_decay": (frozenset({"none", "linear"}), frozenset()),  # AI GENERATED (2026-11-24)
    # AI GENERATED (2026-12-05): rl.self_play.mode (docs/self_play_plan.md §4.4)
    "self_play_mode": (frozenset({"off", "frozen", "shared"}), frozenset()),
}

# Reward term names (#14). The registry in marl/rl/reward.py must match these
# (a test checks it); they live here so the config can be validated at load.
# AI GENERATED (drills; pass_catch 2026-11-11; claim 2026-11-14)
BASE_REWARD_TERMS: frozenset[str] = frozenset({"survival", "goto_target", "passing_drill",
                                              "pass_practice", "pass_catch", "claim",
                                              "goal"})  # AI GENERATED (2026-11-23)
### AI GENERATED (pass_progress, pass_completed: 2026-11-08, for the passing drill;
### kicker_clearance, receiver_spacing: 2026-11-11)
SHAPING_TERMS_BUILT: frozenset[str] = frozenset({"pbrs_ball_acquisition", "pass_progress",
                                                 "pass_completed",
                                                 "kicker_clearance", "receiver_spacing",
                                                 "call_accuracy",  # 2026-11-13
                                                 "call_yield",  # 2026-11-14
                                                 "dead_ball",  # 2026-11-14
                                                 "pbrs_ball_to_goal"})  # 2026-11-23 (soccer)
### END AI GENERATED
SHAPING_TERMS_DEFERRED: frozenset[str] = frozenset({"pbrs_red_distance"})  # #15

# The base reward each scenario needs (survival is constant in goto_target,
# and -distance is meaningless in keep-away).
SCENARIO_BASE_REWARD: dict[str, str] = {
    "keepaway": "survival",
    "goto_target": "goto_target",
    "passing_drill": "passing_drill",  # AI GENERATED (2026-11-08)
    "pass_practice": "pass_practice",  # AI GENERATED (2026-11-09)
    # AI GENERATED (2026-11-11): paid per catch, to the time limit
    "pass_practice_moving": "pass_catch",
    "claim_ball": "claim",  # AI GENERATED (2026-11-14): -1 a step until a blue has the ball
    "soccer": "goal",  # AI GENERATED (2026-11-23): +-1 a goal (scaled, see marl/rl/reward.py)
}
# The scenarios whose blues can't move: the env ignores their move actions and the actor masks
# the movement head out of PPO (2026-11-09).
FROZEN_SCENARIOS: frozenset[str] = frozenset({"passing_drill", "pass_practice"})  # AI GENERATED
# No red, a blue starts with the ball, gated on the pass completion rate (2026-11-09). pass_practice
# is frozen and ends after its one kick; pass_practice_moving runs to the time limit (2026-11-11).
PASS_PRACTICE_SCENARIOS: frozenset[str] = frozenset(
    {"pass_practice", "pass_practice_moving"})  # AI GENERATED


# --- Schema ----------------------------------------------------------------
@dataclass(frozen=True)
class StartConfig:
    """Start-distribution options; these are also the ``reset()`` options (ICD §9)."""

    start_mix: float = 0.5  # fraction of possession starts (decision F)
    require_blue_closer: bool = True
    min_clearance: float = 1.0  # meters between any two players at spawn
    min_red_ball_dist: float = 3.0  # meters; must exceed possession_radius
    # Free-ball starts: the ball spawns within this many meters of a blue player. 0 = anywhere
    # (the real task). The curriculum starts it small and grows it (CACTUS-style).
    max_ball_dist: float = 0.0  # AI GENERATED
    ### AI GENERATED (2026-11-08)
    # passing_drill only: the blues stand on a circle of about this radius (m) around red, evenly
    # spread (3 blues at 2.0 m are ~3.5 m apart). The other options above don't apply to the drill.
    drill_radius: float = 2.0
    ### END AI GENERATED
    # pass_practice only (2026-11-09): every other blue stands about this far (m) from the blue
    # holding the ball. A full kick rolls ~4.9 m, so keep it under ~4.2 (the +-15% jitter).
    pass_distance: float = 2.0  # AI GENERATED
    # keepaway only (2026-11-11): the share of resets that start in the pass practice layout (a
    # blue holding the ball, its teammates pass_distance away) with red anywhere min_red_ball_dist
    # from the ball. A curriculum steps it from 1 to 0. 0 = the usual starts.
    catch_start_mix: float = 0.0  # AI GENERATED
    ### AI GENERATED (2026-11-24: soccer kickoff layouts, marl/common/spawn.py)
    # soccer only: the share of resets that use a kickoff layout instead of the usual starts.
    # 0 = the usual starts, drawn exactly as before the option existed.
    soccer_start_mix: float = 0.0
    # Where a kickoff layout's ball starts (within 1 m of the spot): weights for blue's quarter
    # (x = -Lx/4, red attacking), the centre spot, and red's quarter (x = +Lx/4, blue attacking)
    ball_spot_weights: tuple[float, ...] = (1.0, 1.0, 1.0)
    red_ball_share: float = 0.5  # how often red (not blue) is the team on the ball
    near_ball_dist: float = 1.0  # m: the loose ball starts about this far from that team's player
    opponent_ball_dist: float = 3.0  # m: every opponent starts at least this far from the ball
    # When red is on the ball: how often 1 to n_blue blues start upfield (past the ball), each
    # still able to get back to its goal mouth before red could carry the ball in
    upfield_share: float = 0.5
    ### END AI GENERATED
    # AI GENERATED (2026-12-05, soccer self-play, n_blue = n_red): the share of resets whose spawn
    # is rotated 180 deg with the teams swapped, so every start is as likely from either side.
    # 0 = the usual starts, drawn exactly as before the option existed.
    mirror_share: float = 0.0
    ### AI GENERATED (2026-12-08: the halfway-line formation, marl/common/spawn.py)
    # soccer only: the share of resets that start like a real kickoff: each team in a line across
    # the field on its own side of the halfway line, the ball a little toward one team (50/50).
    # Drawn before soccer_start_mix, which applies to the rest. 0 = drawn exactly as before.
    formation_share: float = 0.0
    formation_distance: float = 1.0  # m: each line's distance from the halfway line
    formation_spacing: float = 3.0  # m: between teammates in a line (2v2: y = +-1.5 m)
    formation_ball_offset: float = 0.5  # m: the ball's offset from the centre spot, toward a team
    formation_jitter: float = 0.25  # m: every player and the ball move up to this in x and y
    ### END AI GENERATED

    def to_reset_options(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


### AI GENERATED (2026-11-23)
@dataclass(frozen=True)
class SoccerShared:
    """The soccer scenario's goals (docs/soccer_env_plan.md §4): one in the middle of each end
    wall (pybulletGame.standard_goals), blue defending the west one (x = -Lx / 2) and attacking
    east. Shared because the env builds them and the RL side reads where they are (observations,
    shaping). Other scenarios ignore it."""

    goal_width: float = 2.0  # m, post to post
    goal_depth: float = 0.5  # m, how far the pocket goes back behind the goal line
    # Red's fixed policy (pybulletGame.SoccerConfig.red_policy, docs/red_dribble_plan.md): "chase"
    # the ball, or "dribble": a red with the ball carries it into blue's goal, the others chase it.
    # 2026-12-05: or "learned" (self-play, docs/self_play_plan.md): red is driven by the RL side
    # (actions["red"], ICD §6) and moves under blue's speed rules; red_max_speed and
    # red_carry_speed_factor then apply only to episodes that hand red back to "dribble".
    red_policy: str = "chase"
    # 2026-11-24: a red carrying the ball moves at red_max_speed x this (1.0: no slower than
    # without it). 0.75 with red_max_speed 2.0 is blue's own 1.5 m/s carry, so blue can catch it.
    red_carry_speed_factor: float = 1.0
    ### AI GENERATED (2026-12-05: fouls, docs/foul_plan.md; pybulletGame.SoccerConfig has the rules)
    # Only in self-play games (red_policy = "learned"); a game against a scripted red calls none.
    # A blue and a red in contact for foul_time s foul: the harder pusher, or when it's even the
    # one without the ball (both if neither has it). One player's foul is a free kick for the
    # other; rl.reward.foul_value prices it.
    fouls: bool = False
    teammate_fouls: bool = False  # two teammates in contact that long foul too
    foul_time: float = 1.0  # s
    foul_grace: float = 0.1  # s a contact may drop out without ending
    push_margin: float = 0.2  # m/s: pushes this close are even
    free_kick_distance: float = 2.0  # m: the fouled player's opponents are moved out to this
    foul_separation: float = 1.0  # m: offsetting and teammate fouls move the two this far apart
    # 2026-12-06 (docs/foul_plan.md §10.1): which one-player fouls between opponents are free
    # kicks: "always", or "possession": only if the fouled player's team had the ball when the
    # contact began, or the fouler holds it (the others move the two apart)
    free_kicks: str = "always"
    ### END AI GENERATED
### END AI GENERATED


@dataclass(frozen=True)
class SharedConfig:
    """Values both sides must agree on (ICD §10). Mock defaults = decision G."""

    scenario: str = "keepaway"
    n_blue: int = 1
    n_red: int = 1
    physics_dt: float = 1.0 / 240.0
    control_k: int = 12
    max_episode_steps: int = 300
    field_size: tuple[float, float] = (16.0, 10.0)  # FULL extents [Lx, Ly], meters
    max_speed: float = 2.0
    red_max_speed: float = 1.8  # calibrated 2026-10-11: flee survives 50% of max steps (#22)
    carry_speed_factor: float = 0.75
    # Blue's speed WITHOUT the ball, as a fraction of max_speed (2026-11-08, Austin Beinder). 1.0 is
    # the normal game. Below red_max_speed / max_speed (0.9) blue is slower than red all the time.
    # It doesn't touch max_speed, which is also the velocity unit of every observation.
    free_speed_factor: float = 1.0  # AI GENERATED
    ### AI GENERATED
    max_kick_speed: float = 6.0  # kick speed cap (ICD §6); also the ball's top speed in the sim
    # How fast a loose ball slows down in the sim: dv/dt = -ball_damping * v * (1 + |v|), so a ball
    # kicked at v m/s rolls about ln(1 + v) / ball_damping metres (4.9 m at 6 m/s). PyBullet only.
    ball_damping: float = 0.4  # 0.2 (~10 m kicks) made "kick it away" the answer to everything
    ### END AI GENERATED
    possession_radius: float = 0.5
    player_radius: float = 0.25
    start: StartConfig = field(default_factory=StartConfig)
    soccer: SoccerShared = field(default_factory=SoccerShared)  # AI GENERATED (2026-11-23)

    @property
    def dt_control(self) -> float:
        """Seconds per control step (one ``env.step`` call)."""
        return self.control_k * self.physics_dt


@dataclass(frozen=True)
class ShapingTerm:
    name: str
    enabled: bool = False
    coef: float = 0.0


@dataclass(frozen=True)
class RewardConfig:
    base: str = "survival"
    shaping: tuple[ShapingTerm, ...] = ()
    ### AI GENERATED (2026-11-10: pass length rules, marl/rl/reward.py)
    # m: a catch nearer the kick point is no pass; 0 = any catch counts
    min_pass_distance: float = 0.0
    # pass_practice, pass_catch: a catch pays 0.75 to 1 by its length, not a flat 1
    pass_length_bonus: bool = False
    # 2026-11-11, receiver_spacing: the blue-to-blue distance (m, centre to centre) it pays for
    spacing_distance: float = 3.0
    # 2026-11-13, pass_catch: what a pass straight back to the blue who passed to the kicker pays,
    # as a fraction of a pass to anyone else (1 = no difference)
    return_pass_factor: float = 1.0
    ### END AI GENERATED
    ### AI GENERATED (2026-12-05: soccer fouls, docs/foul_plan.md; only shared.soccer.fouls calls any)
    # The goal reward's price of a foul, in goals (zero-sum: the other team gets it)...
    foul_value: float = 0.25
    teammate_foul_value: float = 0.2  # ...of two teammates fouling each other
    # charged to the fouling player alone, in goals, on top of the team's price
    foul_individual: float = 0.25
    # 2026-12-06: charged to both players of every called foul's contact, in goals (on top of
    # foul_individual for the one at fault), so the player leaned on pays for lingering too
    contact_individual: float = 0.0
    ### END AI GENERATED
    # AI GENERATED (2026-12-10): the goal reward charges each team this many goals per second of
    # play, so a stalled game costs both; 0 = off
    time_cost: float = 0.0


@dataclass(frozen=True)
class PPOConfig:
    """PPO defaults (open item D, accepted 2026-10-10)."""

    rollout_steps: int = 2048  # T, control steps per rollout
    num_minibatches: int = 32  # minibatch size = T * N / num_minibatches
    update_epochs: int = 10
    clip_eps: float = 0.2
    gae_lambda: float = 0.95
    lr: float = 3e-4
    adam_eps: float = 1e-5
    ent_coef: float = 0.001
    max_grad_norm: float = 0.5
    hidden_sizes: tuple[int, ...] = (64, 64)
    # AI GENERATED (2026-11-24): "linear" anneals both optimizers' lr from lr at the first
    # iteration to 0 at the end of the run (CleanRL's anneal_lr); "none" keeps it constant.
    lr_decay: str = "none"
    ### AI GENERATED (2026-12-09)
    # The linear decay's length in env steps; 0 = the whole run (run.total_steps). After it the lr
    # stays at its end value, so a long step cap doesn't slow the decay down.
    lr_decay_steps: int = 0
    # Where the linear decay ends, as a fraction of lr (0 = all the way to 0).
    lr_floor: float = 0.0
    ### END AI GENERATED


### AI GENERATED (2026-12-05)
@dataclass(frozen=True)
class SelfPlayConfig:
    """Soccer self-play (docs/self_play_plan.md §4.4): red is a learned policy too, the blue actor
    seen through the mirror (marl/rl/self_play.py), against an opponent drawn per episode."""

    # "off": red is the env's scripted policy. "frozen": red is a copy of the actor (the latest,
    # or a pool snapshot) and only blue's experience trains. "shared": as frozen, and when red is
    # the latest actor its experience trains the same network too (one network for both teams).
    mode: str = "off"
    latest_share: float = 0.8  # episodes against the current actor (OpenAI Five's 80%)
    scripted_share: float = 0.05  # episodes against the scripted red (scripted_policy)
    snapshot_every: int = 10  # PPO iterations between snapshots added to the pool
    pool_size: int = 50  # the newest snapshots kept (the stage's first actor is always kept)
    # Bansal et al.'s delta: a pool opponent is drawn uniformly from the newest pool_recent
    # fraction of the pool (1.0 = the whole pool)
    pool_recent: float = 0.5
    scripted_policy: str = "dribble"  # red's policy in scripted episodes and in eval.csv
    # Head-to-head evaluation: also play the actor from about this many PPO iterations back
    eval_lag: int = 50
### END AI GENERATED


@dataclass(frozen=True)
class RLConfig:
    horizon_seconds: float = 5.0  # gamma is derived from this (#19)
    critic_input: str = "global"
    horizon_mode: str = "infinite"
    obs_ordering: str = "distance"
    obs_mode: str = "full"
    kick_enabled: bool = False
    beta_eps: float = 1e-6
    ### AI GENERATED (2026-11-12)
    # A warm start that grows a team (checkpoint.warm_start): the new players' first-layer input
    # columns start at zero ("zero": the network first acts exactly as before and ignores them) or
    # at the fresh network's own random init ("random": it sees them from the start). With "zero"
    # a 1v0 go_to_target actor warm-started into 3v0 pass practice barely saw its teammates after
    # 180k steps (their columns ~6x weaker than the ball's), and the blues never spread out.
    new_player_init: str = "zero"
    # 2026-11-13: each blue's observation (and the critic's state) flags the blue who passed the
    # ball to its holder (s["ball"]["passer"]), so the holder can tell a pass back from a pass on.
    # A warm start from a checkpoint without the flags adds their columns like new players' ones.
    passer_obs: bool = False
    # 2026-11-13: a "got it" call: each blue gets a Bernoulli call head, the env echoes each blue's
    # latest call in s (s["blue"][i]["calling"]), and every blue sees its teammates' calls in o_i
    # (and the critic in its state). The call_accuracy shaping term pays for calls that come true
    # (2026-11-14: the call head alone, per blue, not the team reward).
    call_enabled: bool = False
    ### END AI GENERATED
    # AI GENERATED (2026-12-05, docs/foul_plan.md §4.3): each player sees its contact time with
    # every opponent (and teammate) over foul_time, and the critic each player's longest
    contact_obs: bool = False
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)  # AI GENERATED (2026-12-05)


@dataclass(frozen=True)
class RunConfig:
    seed: int = 0  # training seed (env + torch)
    total_steps: int = 1_000_000  # control steps
    eval_every: int = 10  # PPO iterations between evaluations
    eval_episodes: int = 50
    # Fixed across training seeds, so every run is evaluated on the same episodes (#23).
    eval_seed: int = 20261019
    out_dir: str = "runs"
    ### AI GENERATED
    # Which env implementation to train/evaluate on (marl.envs.make_env). Not shared config: the
    # env side doesn't need it, and both envs implement the same ICD. PyBullet is the real
    # experimental env; the mock is opt-in (--env mock), e.g. for fast tests (2026-11-01).
    env: str = "pybullet"
    ### END AI GENERATED


@dataclass(frozen=True)
class Config:
    shared: SharedConfig = field(default_factory=SharedConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    run: RunConfig = field(default_factory=RunConfig)

    @property
    def gamma(self) -> float:
        """Discount factor derived from the control rate and the horizon (#19)."""
        return 1.0 - self.shared.dt_control / self.rl.horizon_seconds


# --- Loading ---------------------------------------------------------------
def load_config(path: str | Path) -> Config:
    """Load a TOML config file, fill in defaults, and validate it."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return config_from_dict(data)


def config_from_dict(data: dict[str, Any]) -> Config:
    """Build a validated Config from nested dicts (missing keys take defaults)."""
    cfg = _build(Config, data, "config")
    validate(cfg)
    return cfg


### AI GENERATED
def saved_config_from_dict(data: dict[str, Any]) -> Config:
    """Like ``config_from_dict``, for a config saved with a run (a checkpoint's or a
    ``config.json``). One with no ``run.env`` predates that key (2026-10-18), when the mock
    was the only env, so it loads as ``"mock"`` rather than today's default."""
    run = data.get("run", {})
    if "env" not in run:
        data = {**data, "run": {**run, "env": "mock"}}
    return config_from_dict(data)
### END AI GENERATED


def config_to_dict(cfg: Config) -> dict[str, Any]:
    """Plain nested dicts (tuples become lists), e.g. for saving with a run."""
    return _plain(dataclasses.asdict(cfg))


def with_overrides(cfg: Config, overrides: dict[str, Any]) -> Config:
    """Return a new validated Config with nested overrides applied."""
    merged = _deep_merge(config_to_dict(cfg), overrides)
    return config_from_dict(merged)


def _build(cls: type, data: Any, path: str) -> Any:
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a table, got {type(data).__name__}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {sorted(unknown)}; allowed: {sorted(names)}")
    hints = typing.get_type_hints(cls)
    return cls(**{k: _coerce(hints[k], v, f"{path}.{k}") for k, v in data.items()})


def _coerce(tp: Any, value: Any, path: str) -> Any:
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, path)
    if typing.get_origin(tp) is tuple:
        args = typing.get_args(tp)
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{path}: expected a list, got {type(value).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(args[0], v, f"{path}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise ValueError(f"{path}: expected {len(args)} items, got {len(value)}")
        return tuple(_coerce(a, v, f"{path}[{i}]") for i, (a, v) in enumerate(zip(args, value)))
    # bool is a subclass of int in Python, so check it explicitly everywhere.
    if tp is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{path}: expected a bool, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{path}: expected an int, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ValueError(f"{path}: expected a string, got {value!r}")
        return value
    raise TypeError(f"{path}: unsupported schema type {tp!r}")  # a bug in the schema


def _plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# --- Validation ------------------------------------------------------------
def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _check_option(name: str, value: str) -> None:
    built, deferred = OPTIONS[name]
    if value in deferred:
        raise NotImplementedError(f"{name}={value!r} is interface-only and not built yet (#21)")
    _require(value in built, f"{name}={value!r} is not a valid option; choose from {sorted(built | deferred)}")


def _check_finite(obj: Any, path: str) -> None:
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if dataclasses.is_dataclass(v):
            _check_finite(v, f"{path}.{f.name}")
        elif isinstance(v, tuple):
            for i, x in enumerate(v):
                if dataclasses.is_dataclass(x):
                    _check_finite(x, f"{path}.{f.name}[{i}]")
                elif isinstance(x, float):
                    _require(math.isfinite(x), f"{path}.{f.name}[{i}] must be finite")
        elif isinstance(v, float):
            _require(math.isfinite(v), f"{path}.{f.name} must be finite")


def validate(cfg: Config) -> None:
    """Raise ValueError / NotImplementedError if the config is invalid."""
    _check_finite(cfg, "config")
    _validate_shared(cfg.shared)
    _validate_rl(cfg)
    _validate_run(cfg)


def _validate_shared(s: SharedConfig) -> None:
    _check_option("scenario", s.scenario)
    _require(s.n_blue >= 1, "shared.n_blue must be >= 1")
    _require(s.n_red >= 0, "shared.n_red must be >= 0")
    if s.scenario == "keepaway":
        _require(s.n_red >= 1, "keepaway needs n_red >= 1 (termination = red possession)")
    ### AI GENERATED (2026-11-08)
    elif s.scenario == "passing_drill":
        _require(s.n_blue >= 2 and s.n_red >= 1,
                 "passing_drill needs n_blue >= 2 (someone to pass to) and n_red >= 1")
    elif s.scenario in PASS_PRACTICE_SCENARIOS:  # 2026-11-09
        _require(s.n_blue >= 2 and s.n_red == 0,
                 f"{s.scenario} needs n_blue >= 2 (someone to pass to) and n_red = 0")
    ### END AI GENERATED
    elif s.scenario == "soccer":  # AI GENERATED (2026-11-23): any team sizes; n_red = 0 is an empty net
        pass
    elif s.scenario == "claim_ball":  # AI GENERATED (2026-11-14)
        # AI GENERATED
        _require(s.n_red == 0,
                 "claim_ball needs n_red = 0 (the episode ends when a blue gets the ball)")
    else:  # goto_target (ICD §9)
        _require(s.n_blue == 1 and s.n_red == 0, "goto_target needs n_blue = 1, n_red = 0")
    _require(s.physics_dt > 0, "shared.physics_dt must be > 0")
    _require(s.control_k >= 1, "shared.control_k must be >= 1")
    _require(s.max_episode_steps >= 1, "shared.max_episode_steps must be >= 1")
    for name in ("max_speed", "red_max_speed", "max_kick_speed", "possession_radius", "player_radius"):
        _require(getattr(s, name) > 0, f"shared.{name} must be > 0")
    _require(0 < s.carry_speed_factor <= 1, "shared.carry_speed_factor must be in (0, 1]")
    _require(0 < s.free_speed_factor <= 1,
             "shared.free_speed_factor must be in (0, 1]")  # AI GENERATED
    _require(s.ball_damping >= 0, "shared.ball_damping must be >= 0")  # AI GENERATED
    _require(
        all(L > 2 * s.player_radius for L in s.field_size),
        "shared.field_size must exceed the player diameter on both axes",
    )
    st = s.start
    _require(0.0 <= st.start_mix <= 1.0, "shared.start.start_mix must be in [0, 1]")
    _require(
        st.min_clearance >= 2 * s.player_radius,
        "shared.start.min_clearance must be >= 2 * player_radius (no overlapping spawns)",
    )
    _require(
        st.min_red_ball_dist > s.possession_radius,
        "shared.start.min_red_ball_dist must be > possession_radius (no start inside red's reach)",
    )
    ### AI GENERATED
    _require(
        st.max_ball_dist == 0 or st.max_ball_dist > s.possession_radius,
        "shared.start.max_ball_dist must be 0 (anywhere) or > possession_radius "
        "(a free ball must start loose)",
    )
    _require(st.drill_radius > 0, "shared.start.drill_radius must be > 0")
    _require(st.pass_distance > 0, "shared.start.pass_distance must be > 0")  # 2026-11-09
    # AI GENERATED (2026-11-11)
    _require(0.0 <= st.catch_start_mix <= 1.0, "shared.start.catch_start_mix must be in [0, 1]")
    ### END AI GENERATED
    ### AI GENERATED (2026-11-23)
    _require(s.soccer.goal_width > 2 * s.player_radius,
             "shared.soccer.goal_width must exceed the player diameter")
    _require(s.soccer.goal_width < s.field_size[1], "shared.soccer.goal_width must be < the field width")
    _require(s.soccer.goal_depth > 0, "shared.soccer.goal_depth must be > 0")
    _check_option("red_policy", s.soccer.red_policy)
    _require(0 < s.soccer.red_carry_speed_factor <= 1,
             "shared.soccer.red_carry_speed_factor must be in (0, 1]")  # 2026-11-24
    ### END AI GENERATED
    ### AI GENERATED (2026-11-24: soccer kickoff layouts)
    _require(0.0 <= st.soccer_start_mix <= 1.0, "shared.start.soccer_start_mix must be in [0, 1]")
    _require(st.soccer_start_mix == 0 or s.scenario == "soccer",
             "shared.start.soccer_start_mix needs the soccer scenario")
    _require(len(st.ball_spot_weights) == 3 and all(w >= 0 for w in st.ball_spot_weights)
             and sum(st.ball_spot_weights) > 0,
             "shared.start.ball_spot_weights must be 3 weights >= 0 (blue's quarter, centre, "
             "red's quarter), not all 0")
    _require(0.0 <= st.red_ball_share <= 1.0, "shared.start.red_ball_share must be in [0, 1]")
    _require(st.near_ball_dist > s.possession_radius,
             "shared.start.near_ball_dist must be > possession_radius (the ball starts loose)")
    _require(st.opponent_ball_dist > st.near_ball_dist,
             "shared.start.opponent_ball_dist must be > near_ball_dist")
    _require(0.0 <= st.upfield_share <= 1.0, "shared.start.upfield_share must be in [0, 1]")
    ### END AI GENERATED
    ### AI GENERATED (2026-12-05: self-play)
    _require(0.0 <= st.mirror_share <= 1.0, "shared.start.mirror_share must be in [0, 1]")
    _require(st.mirror_share == 0 or (s.scenario == "soccer" and s.n_blue == s.n_red),
             "shared.start.mirror_share needs the soccer scenario and n_blue = n_red")
    ### AI GENERATED (2026-12-08: the halfway-line formation)
    _require(0.0 <= st.formation_share <= 1.0, "shared.start.formation_share must be in [0, 1]")
    _require(st.formation_share == 0 or s.scenario == "soccer",
             "shared.start.formation_share needs the soccer scenario")
    _require(st.formation_distance > 0, "shared.start.formation_distance must be > 0")
    _require(st.formation_spacing >= 0, "shared.start.formation_spacing must be >= 0")
    _require(0 < st.formation_ball_offset < st.formation_distance,
             "shared.start.formation_ball_offset must be in (0, formation_distance): the ball "
             "starts between the two lines, nearer one")
    _require(st.formation_jitter >= 0, "shared.start.formation_jitter must be >= 0")
    ### END AI GENERATED
    _require(s.soccer.red_policy != "learned" or s.scenario == "soccer",
             "shared.soccer.red_policy = 'learned' needs the soccer scenario")
    ### END AI GENERATED
    ### AI GENERATED (2026-12-05: fouls)
    so = s.soccer
    _require(not so.fouls or so.red_policy == "learned",
             "shared.soccer.fouls needs red_policy = 'learned' (fouls are for self-play only)")
    _require(not so.teammate_fouls or so.fouls, "shared.soccer.teammate_fouls needs fouls")
    _require(so.foul_time > 0, "shared.soccer.foul_time must be > 0")
    _require(0 <= so.foul_grace < so.foul_time, "shared.soccer.foul_grace must be in [0, foul_time)")
    _require(so.push_margin >= 0, "shared.soccer.push_margin must be >= 0")
    _require(so.free_kick_distance > 2 * s.player_radius,
             "shared.soccer.free_kick_distance must exceed the player diameter")
    _require(so.foul_separation > 0, "shared.soccer.foul_separation must be > 0")
    _check_option("free_kicks", so.free_kicks)  # 2026-12-06
    ### END AI GENERATED


def _validate_rl(cfg: Config) -> None:
    rl, s = cfg.rl, cfg.shared
    # AI GENERATED (2026-11-12: new_player_init)
    for name in ("critic_input", "horizon_mode", "obs_ordering", "obs_mode", "new_player_init"):
        _check_option(name, getattr(rl, name))
    ### AI GENERATED (2026-11-07: kicking is built, in the PyBullet env only)
    if rl.kick_enabled and cfg.run.env != "pybullet":
        raise NotImplementedError("rl.kick_enabled=true needs run.env = 'pybullet': "
                                  "the mock env has no ball physics")
    # 2026-11-23: soccer has goals only in the PyBullet env (the mock is no longer extended)
    if s.scenario == "soccer" and cfg.run.env != "pybullet":
        raise NotImplementedError("the soccer scenario needs run.env = 'pybullet'")
    # 2026-11-08: passing needs kicks
    if s.scenario in FROZEN_SCENARIOS | PASS_PRACTICE_SCENARIOS:
        _require(rl.kick_enabled,
                 f"{s.scenario} needs rl.kick_enabled = true (the blues can only kick)")
    ### END AI GENERATED
    _require(rl.horizon_seconds > 0, "rl.horizon_seconds must be > 0")
    _require(
        s.dt_control < rl.horizon_seconds,
        f"control_k * physics_dt ({s.dt_control:.4g} s) must be < horizon_seconds "
        f"({rl.horizon_seconds:.4g} s), or gamma would be <= 0 (#19)",
    )
    _require(0 < rl.beta_eps <= 1e-2, "rl.beta_eps must be in (0, 0.01]")

    rw = rl.reward
    _require(rw.base in BASE_REWARD_TERMS, f"rl.reward.base={rw.base!r} unknown; choose from {sorted(BASE_REWARD_TERMS)}")
    want = SCENARIO_BASE_REWARD[s.scenario]
    _require(rw.base == want, f"scenario {s.scenario!r} needs rl.reward.base = {want!r}, got {rw.base!r}")
    seen: set[str] = set()
    for term in rw.shaping:
        known = SHAPING_TERMS_BUILT | SHAPING_TERMS_DEFERRED
        _require(term.name in known, f"rl.reward.shaping: unknown term {term.name!r}; choose from {sorted(known)}")
        _require(term.name not in seen, f"rl.reward.shaping: duplicate term {term.name!r}")
        # The sign is part of each potential's definition; a negative coef is almost surely a typo.
        _require(term.coef >= 0, f"rl.reward.shaping: {term.name!r} coef must be >= 0, got {term.coef}")
        seen.add(term.name)
        if term.enabled and term.name in SHAPING_TERMS_DEFERRED:
            raise NotImplementedError(f"shaping term {term.name!r} is interface-only for milestone 1 (#15)")
    # AI GENERATED (2026-11-10)
    _require(rw.min_pass_distance >= 0, "rl.reward.min_pass_distance must be >= 0")
    # AI GENERATED (2026-11-11)
    _require(rw.spacing_distance > 0, "rl.reward.spacing_distance must be > 0")
    # AI GENERATED (2026-11-13)
    _require(0 <= rw.return_pass_factor <= 1, "rl.reward.return_pass_factor must be in [0, 1]")
    # AI GENERATED (2026-11-13)
    _require(rl.call_enabled
             or not any(t.name == "call_accuracy" and t.enabled for t in rw.shaping),
             "the call_accuracy shaping term needs rl.call_enabled = true")
    # AI GENERATED (2026-11-14)
    _require(rl.call_enabled
             or not any(t.name == "call_yield" and t.enabled for t in rw.shaping),
             "the call_yield shaping term needs rl.call_enabled = true")
    # AI GENERATED (2026-11-23): only soccer has goals
    _require(s.scenario == "soccer"
             or not any(t.name == "pbrs_ball_to_goal" and t.enabled for t in rw.shaping),
             "the pbrs_ball_to_goal shaping term needs the soccer scenario")

    _validate_self_play(cfg)  # AI GENERATED (2026-12-05)
    ### AI GENERATED (2026-12-05: fouls)
    _require(not rl.contact_obs or s.soccer.fouls, "rl.contact_obs needs shared.soccer.fouls")
    for name in ("foul_value", "teammate_foul_value", "foul_individual", "contact_individual"):
        _require(getattr(rw, name) >= 0, f"rl.reward.{name} must be >= 0")
    ### END AI GENERATED
    ### AI GENERATED (2026-12-10: time_cost)
    _require(rw.time_cost >= 0, "rl.reward.time_cost must be >= 0")
    _require(rw.time_cost == 0 or rw.base == "goal", 'rl.reward.time_cost needs base = "goal"')
    # Stalling forever is worth -time_cost * horizon_seconds goals; at 1 goal or more, conceding
    # at once would beat defending
    _require(rw.time_cost * rl.horizon_seconds < 1,
             "rl.reward.time_cost * rl.horizon_seconds must be < 1 (a goal)")
    ### END AI GENERATED

    p = rl.ppo
    for name in ("rollout_steps", "num_minibatches", "update_epochs"):
        _require(getattr(p, name) >= 1, f"rl.ppo.{name} must be >= 1")
    batch = p.rollout_steps * s.n_blue
    _require(
        batch % p.num_minibatches == 0,
        f"rollout_steps * n_blue ({batch}) must be divisible by num_minibatches ({p.num_minibatches})",
    )
    _require(0 < p.clip_eps < 1, "rl.ppo.clip_eps must be in (0, 1)")
    _require(0 <= p.gae_lambda <= 1, "rl.ppo.gae_lambda must be in [0, 1]")
    for name in ("lr", "adam_eps", "max_grad_norm"):
        _require(getattr(p, name) > 0, f"rl.ppo.{name} must be > 0")
    _require(p.ent_coef >= 0, "rl.ppo.ent_coef must be >= 0")
    _check_option("lr_decay", p.lr_decay)  # AI GENERATED (2026-11-24)
    ### AI GENERATED (2026-12-09)
    _require(p.lr_decay_steps >= 0, "rl.ppo.lr_decay_steps must be >= 0")
    _require(0 <= p.lr_floor < 1, "rl.ppo.lr_floor must be in [0, 1)")
    _require(p.lr_decay == "linear" or (p.lr_decay_steps == 0 and p.lr_floor == 0),
             'rl.ppo.lr_decay_steps and rl.ppo.lr_floor need lr_decay = "linear"')
    ### END AI GENERATED
    _require(len(p.hidden_sizes) >= 1 and all(h >= 1 for h in p.hidden_sizes), "rl.ppo.hidden_sizes must be positive")


### AI GENERATED (2026-12-05)
def _validate_self_play(cfg: Config) -> None:
    """rl.self_play (docs/self_play_plan.md): soccer, a learned red, mirrored views."""
    sp, s, rl = cfg.rl.self_play, cfg.shared, cfg.rl
    _check_option("self_play_mode", sp.mode)
    learned = s.soccer.red_policy == "learned"
    _require(learned == (sp.mode != "off"),
             "shared.soccer.red_policy = 'learned' and rl.self_play.mode != 'off' go together "
             "(only self-play sends red's actions)")
    if sp.mode == "off":
        return
    _require(s.scenario == "soccer", "rl.self_play needs the soccer scenario")
    _require(s.n_blue == s.n_red, "rl.self_play needs n_blue = n_red (one network for both teams)")
    _require(not rl.passer_obs and not rl.call_enabled,
             "rl.self_play can't use rl.passer_obs or rl.call_enabled (the env has no red passer "
             "or calls to mirror)")
    _require(0.0 <= sp.latest_share <= 1.0 and 0.0 <= sp.scripted_share <= 1.0
             and sp.latest_share + sp.scripted_share <= 1.0,
             "rl.self_play.latest_share and scripted_share must be in [0, 1], summing to <= 1")
    _require(sp.snapshot_every >= 1, "rl.self_play.snapshot_every must be >= 1")
    _require(sp.pool_size >= 1, "rl.self_play.pool_size must be >= 1")
    _require(0.0 < sp.pool_recent <= 1.0, "rl.self_play.pool_recent must be in (0, 1]")
    _require(sp.scripted_policy in ("chase", "dribble"),
             "rl.self_play.scripted_policy must be 'chase' or 'dribble'")
    _require(sp.eval_lag >= 1, "rl.self_play.eval_lag must be >= 1")
### END AI GENERATED


def _validate_run(cfg: Config) -> None:
    r = cfg.run
    _require(r.seed >= 0 and r.eval_seed >= 0, "run.seed and run.eval_seed must be >= 0")
    _require(
        r.total_steps >= cfg.rl.ppo.rollout_steps,
        "run.total_steps must be >= rl.ppo.rollout_steps (at least one iteration)",
    )
    _require(r.eval_every >= 1, "run.eval_every must be >= 1")
    _require(r.eval_episodes >= 1, "run.eval_episodes must be >= 1")
    _require(bool(r.out_dir), "run.out_dir must not be empty")
    _check_option("env", r.env)  # AI GENERATED
