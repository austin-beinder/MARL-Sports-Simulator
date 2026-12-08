# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-10-11
# Author:  JC Stinson III (LifeHackerIII)
# Usage:
#   - 2026-10-11: Generated this entire file: the featurizer (s -> actor obs +
#     critic inputs), start-type inference, and the rollout collector that fills
#     the buffer, including next_value = V(true s_{t+1}) computed before any
#     reset and episode records (walk-through step 2; design #12, #17, #20,
#     #23). Added mean_reward (unscaled reward per step) to episode records,
#     needed for goto_target, where every episode has the same length.
#   - 2026-10-14: The rollout now reports the mean shaping reward per step
#     (RolloutStats.mean_shaping), and an episode's mean_reward counts the base
#     (task) reward only, so shaping never leaks into it (PBRS ablation).
#   - 2026-11-07: Actions come from all of the actor's heads (kick heads too),
#     and the rollout counts kicks per step. set_reset_options, so a curriculum
#     can change the start distribution between rollouts. Each episode gets its
#     own reward memory (the passing drill's pass bookkeeping).
#     EpisodeRecord.passes (the passes completed in the episode), .kicks (the
#     blue kicks), .returns (the passes straight back to the blue who passed to
#     the kicker), .pickups and called / miscalled (for the call accuracy). The
#     featurizer's rl.passer_obs and call (rl.call_enabled) flags. Each buffer
#     row also gets the step's blue pickup and the call head's log-prob, for the
#     call head's own advantage. Pylint cleanup: wrapped lines over 100
#     characters and set _reward_memory in __init__
#     (attribute-defined-outside-init); no behaviour change. (Austin Beinder)
#   - 2026-11-23: EpisodeRecord.outcome (soccer: win, loss or draw).
#     (Austin Beinder)
#   - 2026-11-24: A soccer kickoff layout's start type comes from reset's info.
#     (Austin Beinder)
#   - 2026-11-25: Citation cleanup (backlog task 9): one Usage entry per PR,
#     oldest first; no behaviour change.
#   - 2026-11-28: Put back the 11-25 entry, which a merge had dropped.
#     Pylint (backlog task 13): RolloutCollector sets its per-episode fields
#     in __init__ too (attribute-defined-outside-init); no behaviour change.
#     Usage entries put in date order.
#   - 2026-12-05: Self-play (docs/self_play_plan.md §4.3): each episode draws
#     its red from the opponent pool; a learned red acts on the mirrored state
#     (marl/rl/self_play.py), a scripted one is set by reset's red_policy
#     option. EpisodeRecord.opponent says which. Shared self-play: red's rows
#     (the actor on red's view) join the buffer after blue's, with red's own
#     reward, valid only while red is the current actor. Fouls
#     (docs/foul_plan.md): the Featurizer's contact_obs, the fouling player's
#     own charge per row, and EpisodeRecord.fouls. (Austin Beinder)
# ==============================================================================
"""Rollout collection: step the env with the current policy and fill the buffer.

Per control step t (walk-through step 2):

1. ``o_t``, critic input  <- featurize(s_t)               (RL-side, #11, #13)
2. samples, log-prob      <- actor.act(o_t)                (clamped Beta samples, #18)
   V(s_t)                 <- critic                        (reused from step t-1 when valid)
3. s_{t+1}, flags         <- env.step(actions)             (ICD §4; no auto-reset)
4. effective_terminal, team reward                         (#12, #14)
5. next_value = V(s_{t+1}), computed BEFORE any reset: the true final state at
   an episode end, the live state at the rollout end (#12).
6. Store the row. At an episode end, record the episode; the next step resets.

An episode can span two rollouts: the collector keeps the live state between
``collect`` calls. Rollout cuts are NOT episode ends and are never logged as
truncations (#12).

Self-play (2026-12-05, ``rl.self_play``, docs/self_play_plan.md §4.3): every episode draws its red
from the ``OpponentPool``. A learned red (the current actor or a frozen snapshot) acts on the
mirrored state (``mirror_state``: red's own view, attacking east), and its actions are rotated back
into ``actions["red"]``; a scripted red is the env's own (reset's ``red_policy`` option).
In ``shared`` mode every buffer step has red's rows after blue's: the actor acts on all of them at
once, and while red is the current actor (``latest``) its rows train, with red's own reward (the
reward module on the mirrored transition). Against a snapshot or the scripted red they are stored
but marked invalid (their actions came from another policy, so they aren't PPO samples).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from marl.common.config import Config
from marl.common.spawn import START_FREE_BALL, START_POSSESSION, START_TARGET
# AI GENERATED (actions_from_samples)
from marl.rl.actions import actions_from_samples, commanded_speed_fraction
from marl.rl.buffer import RolloutBuffer
# AI GENERATED (CALL)
from marl.rl.networks import CALL, MOVE, Actor, Critic, critic_input, critic_input_dim
from marl.rl.obs import ObsBuilder
# AI GENERATED (blue_pickup; PassMemory 2026-11-15)
from marl.rl.reward import PassMemory, RewardModule, blue_pickup, effective_terminal
### AI GENERATED (2026-12-05: self-play)
from marl.rl.self_play import (LATEST, SCRIPTED, Opponent, OpponentPool, mirror_info, mirror_state,
                               red_actions)
### END AI GENERATED
from marl.rl.state import StateFlattener, parse_state


class Featurizer:
    """s -> (actor observations [N, obs_dim], critic inputs [N, critic_dim])."""

    def __init__(self, cfg: Config):
        sc = cfg.shared
        self.n_blue, self.n_red = sc.n_blue, sc.n_red
        # AI GENERATED (passer_obs,
        self.obs_builder = ObsBuilder(sc, cfg.rl.obs_ordering, cfg.rl.obs_mode, cfg.rl.passer_obs,
                                      cfg.rl.call_enabled,  # call flags, 2026-11-13)
                                      contact_obs=cfg.rl.contact_obs)  # AI GENERATED (2026-12-05)
        # AI GENERATED (flags)
        self.flattener = StateFlattener(sc, cfg.rl.horizon_mode, cfg.rl.passer_obs,
                                        cfg.rl.call_enabled,
                                        contact_obs=cfg.rl.contact_obs)  # AI GENERATED (2026-12-05)
        self.critic_mode = cfg.rl.critic_input
        self.obs_dim = self.obs_builder.dim
        self.state_dim = self.flattener.dim
        self.critic_dim = critic_input_dim(self.critic_mode, self.obs_dim, self.state_dim)

    def __call__(self, s: dict) -> tuple[np.ndarray, np.ndarray]:
        st = parse_state(s, self.n_blue, self.n_red)
        obs = self.obs_builder(st)
        return obs, critic_input(self.critic_mode, obs, self.flattener(st))


def start_type_of(s: dict, scenario: str) -> str:
    """Infer the start type from the reset state (no ICD change needed, decision F)."""
    if scenario == "goto_target":
        return START_TARGET
    return START_POSSESSION if any(b["has_possession"] for b in s["blue"]) else START_FREE_BALL


@dataclass(frozen=True)
class EpisodeRecord:
    length: int  # control steps (s["step"] at the end): the evaluation metric (#23)
    terminated: bool
    truncated: bool
    start_type: str
    # BASE (task) reward per step, without the (1 - gamma) scale and without any
    # shaping: 1 for survival, minus the mean blue-to-target distance (m) for
    # goto_target, where length is always the max.
    mean_reward: float
    # AI GENERATED (2026-11-09): passes completed (a blue's kick caught by another blue)
    passes: int = 0
    # AI GENERATED (2026-11-11): blue kicks (passes / kicks = the pass completion rate)
    kicks: int = 0
    # AI GENERATED (2026-11-13): passes straight back to the blue who passed to the kicker
    returns: int = 0
    ### AI GENERATED (2026-11-13: calls)
    pickups: int = 0  # blue pickups of the ball (catches, fetching a loose ball, re-grabs)
    # how well the blue who picked it up had called for it, summed (0 to 1 each)
    called: float = 0.0
    miscalled: float = 0.0  # how loudly the other blues had called for those pickups, summed
    ### END AI GENERATED
    # AI GENERATED (2026-11-23): soccer: "win", "loss" or "draw"; None in other scenarios
    outcome: str | None = None
    # AI GENERATED (2026-12-05): self-play: the opponent kind ("latest", "pool" or "scripted")
    opponent: str | None = None
    # AI GENERATED (2026-12-05): soccer fouls: PassMemory.foul_counts(); None in a game that
    # calls no fouls (fouls off, or a scripted red)
    fouls: dict | None = None


@dataclass(frozen=True)
class RolloutStats:
    episodes: list[EpisodeRecord]  # episodes that ENDED during this rollout
    mean_commanded_speed: float  # KL-1 symptom metric (#23)
    mean_shaping: float  # unscaled shaping reward per step (0.0 without shaping terms)
    # kicks the env applied, per step, summed over agents  # AI GENERATED
    kicks_per_step: float = 0.0


def make_buffer(cfg: Config, featurizer: Featurizer, actor: Actor) -> RolloutBuffer:
    head_dims = {name: head.action_dim for name, head in actor.heads.items()}
    ### AI GENERATED (2026-12-05: shared self-play: red's rows after blue's)
    n_blue = cfg.shared.n_blue
    rows = n_blue + (cfg.shared.n_red if cfg.rl.self_play.mode == "shared" else 0)
    return RolloutBuffer(cfg.rl.ppo.rollout_steps, rows, featurizer.obs_dim, featurizer.critic_dim,
                         head_dims, n_blue=n_blue,
                         individual=cfg.shared.soccer.fouls)  # AI GENERATED (2026-12-05: fouls)
    ### END AI GENERATED


class RolloutCollector:
    def __init__(
        self,
        env: Any,
        cfg: Config,
        actor: Actor,
        critic: Critic,
        reward_fn: RewardModule,
        seed_rng: np.random.Generator,
        ### AI GENERATED (2026-12-05: self-play)
        pool: OpponentPool | None = None,
        opponent_rng: np.random.Generator | None = None,
        ### END AI GENERATED
    ):
        self.env, self.cfg = env, cfg
        self.actor, self.critic, self.reward_fn = actor, critic, reward_fn
        self.featurize = Featurizer(cfg)
        self._seed_rng = seed_rng  # draws a fresh env seed for every reset (training stream)
        self._reset_options = cfg.shared.start.to_reset_options()
        self._s: dict | None = None  # live state; None -> reset at the next step
        self._value: torch.Tensor | None = None  # cached V(s_t)
        # AI GENERATED (2026-11-15): set by _begin_episode before any step reads it
        self._reward_memory: PassMemory | None = None
        # set by _begin_episode too (2026-11-28)
        self._obs: np.ndarray | None = None
        self._cin: np.ndarray | None = None
        self._start_type: str | None = None
        self._ep_base = 0.0
        ### AI GENERATED (2026-12-05: self-play; the opponent is drawn per episode)
        if (pool is None) != (opponent_rng is None):
            raise ValueError("give both pool and opponent_rng, or neither")
        self.pool, self._opponent_rng = pool, opponent_rng
        self._opponent: Opponent | None = None
        self._shared = cfg.rl.self_play.mode == "shared"  # red's rows train too
        self._red_memory: PassMemory | None = None  # red's reward memory (shared mode)
        ### END AI GENERATED
        self._fouls = cfg.shared.soccer.fouls  # AI GENERATED (2026-12-05): per-player charges

    ### AI GENERATED
    def set_reset_options(self, options: dict[str, Any]) -> None:
        """Start options for episodes that begin from now on (a curriculum changes them between
        rollouts). An episode already under way keeps the start it had."""
        self._reset_options = dict(options)
    ### END AI GENERATED

    def collect(self, buf: RolloutBuffer) -> RolloutStats:
        buf.reset()
        # The critic changed during the last update: a V(s_t) cached with the old
        # weights must not leak into this rollout's first row.
        self._value = None
        episodes: list[EpisodeRecord] = []
        speed = shaping = 0.0
        kicks = 0  # AI GENERATED
        for _ in range(buf.n_steps):
            if self._s is None:
                self._begin_episode()
            s, obs, cin = self._s, self._obs, self._cin
            with torch.no_grad():
                samples, log_prob = self.actor.act(torch.from_numpy(obs))
                value = self._value if self._value is not None else self.critic(torch.from_numpy(cin))
            ### AI GENERATED (2026-11-14: the call's part of the log-prob, for its own advantage)
            call_lp = (self.actor.head_log_prob(torch.from_numpy(obs), samples, CALL).numpy()
                       if CALL in samples else None)
            ### END AI GENERATED
            ### AI GENERATED (2026-12-05: shared self-play: rows n_blue.. are red's)
            n_blue = self.cfg.shared.n_blue
            blue_samples = ({h: x[:n_blue] for h, x in samples.items()} if self._shared
                            else samples)
            move = blue_samples[MOVE].numpy()
            actions = actions_from_samples(blue_samples)  # AI GENERATED (kick heads too)
            ### END AI GENERATED
            speed += float(commanded_speed_fraction(move).mean())
            ### AI GENERATED (2026-12-05: a learned red acts on its own, mirrored view)
            red_view = None  # red's actions in its own view (shared: its rows' samples)
            red_trains = self._shared and self._opponent.kind == LATEST
            if self._opponent is not None and self._opponent.kind != SCRIPTED:
                if red_trains:
                    red_view = actions_from_samples({h: x[n_blue:] for h, x in samples.items()})
                else:
                    red_obs = obs[n_blue:] if self._shared else self.featurize(mirror_state(s))[0]
                    with torch.no_grad():
                        red_samples, _ = self._opponent.actor.act(torch.from_numpy(red_obs))
                    red_view = actions_from_samples(red_samples)
                actions["red"] = red_actions(red_view)
            ### END AI GENERATED

            s_next, terminated, truncated, info = self.env.step(actions)
            kicks += sum(info["kick_applied"])  # AI GENERATED
            eff = effective_terminal(terminated, truncated, self.cfg.rl.horizon_mode)
            # AI GENERATED (memory)
            parts = self.reward_fn.parts(s, actions, s_next, eff, truncated, info,
                                         self._reward_memory)
            shaping += parts.shaping
            self._ep_base += parts.base
            ### AI GENERATED (2026-12-05: red's own reward, on the mirrored transition)
            red_reward = 0.0
            if red_trains:
                red_info = mirror_info(info, self.cfg.shared.n_red)  # AI GENERATED (2026-12-05: named)
                red_reward = self.reward_fn.parts(
                    mirror_state(s), red_view, mirror_state(s_next), eff, truncated,
                    red_info, self._red_memory).total
            ### END AI GENERATED
            ### AI GENERATED (2026-12-05: fouls: the fouling player's own charge, per row)
            agent_reward = None
            if self._fouls:
                agent_reward = np.zeros(buf.n_agents)
                agent_reward[:n_blue] = self.reward_fn.individual(info, n_blue)
                if red_trains:
                    agent_reward[n_blue:] = self.reward_fn.individual(red_info, self.cfg.shared.n_red)
            ### END AI GENERATED
            obs_next, cin_next = self._features(s_next)  # AI GENERATED (2026-12-05: red's rows too)
            with torch.no_grad():
                # V(true s_{t+1}), BEFORE any reset (#12): at an episode end this is the
                # final state; at the rollout end it is the live state.
                next_value = self.critic(torch.from_numpy(cin_next))

            buf.add(
                obs=obs,
                critic_in=cin,
                samples={h: x.numpy() for h, x in samples.items()},
                log_prob=log_prob.numpy(),
                value=value.numpy(),
                next_value=next_value.numpy(),
                reward=parts.total,
                terminated=terminated,
                truncated=truncated,
                effective_terminal=eff,
                pickup=blue_pickup(info),  # AI GENERATED (2026-11-14)
                call_log_prob=call_lp,  # AI GENERATED (2026-11-14)
                red_reward=red_reward,  # AI GENERATED (2026-12-05)
                red_valid=red_trains,  # AI GENERATED (2026-12-05)
                agent_reward=agent_reward,  # AI GENERATED (2026-12-05: fouls)
            )
            if terminated or truncated:
                episodes.append(
                    EpisodeRecord(
                        length=s_next["step"],
                        terminated=terminated,
                        truncated=truncated,
                        start_type=self._start_type,
                        mean_reward=self._ep_base / s_next["step"],
                        passes=self._reward_memory.passes,  # AI GENERATED (2026-11-09)
                        kicks=self._reward_memory.kicks,  # AI GENERATED (2026-11-11)
                        returns=self._reward_memory.returns,  # AI GENERATED (2026-11-13)
                        pickups=self._reward_memory.pickups,  # AI GENERATED (2026-11-13)
                        called=self._reward_memory.called,  # AI GENERATED (2026-11-13)
                        miscalled=self._reward_memory.miscalled,  # AI GENERATED (2026-11-13)
                        outcome=self._reward_memory.outcome,  # AI GENERATED (2026-11-23)
                        # AI GENERATED (2026-12-05)
                        opponent=None if self._opponent is None else self._opponent.kind,
                        # AI GENERATED (2026-12-05: fouls, in games that call them)
                        fouls=(self._reward_memory.foul_counts() if self._fouls and (
                            self._opponent is None or self._opponent.kind != SCRIPTED) else None),
                    )
                )
                self._s = None  # no auto-reset (ICD §4): the next step starts a new episode
            else:
                self._s, self._obs, self._cin = s_next, obs_next, cin_next
                self._value = next_value  # V(s_{t+1}) is the next step's V(s_t)
        # AI GENERATED (kicks)
        return RolloutStats(episodes, speed / buf.n_steps, shaping / buf.n_steps,
                            kicks / buf.n_steps)

    def _begin_episode(self) -> None:
        seed = int(self._seed_rng.integers(0, 2**31 - 1))
        ### AI GENERATED (2026-12-05: self-play: this episode's red)
        options = self._reset_options
        if self.pool is not None:
            self._opponent = self.pool.pick(self._opponent_rng)
            if self._opponent.kind == SCRIPTED:
                options = {**options, "red_policy": self.cfg.rl.self_play.scripted_policy}
        self._s, info = self.env.reset(seed=seed, options=options)
        ### END AI GENERATED
        # AI GENERATED (2026-11-24): a soccer kickoff layout names itself in reset's info
        self._start_type = info.get("start_type") or start_type_of(self._s, self.cfg.shared.scenario)
        self._ep_base = 0.0  # unscaled base rewards summed over the episode (it may span rollouts)
        # AI GENERATED (2026-11-08): pass bookkeeping
        self._reward_memory = self.reward_fn.new_episode()
        self._red_memory = self.reward_fn.new_episode()  # AI GENERATED (2026-12-05)
        self._obs, self._cin = self._features(self._s)  # AI GENERATED (2026-12-05: was featurize)
        self._value = None

    ### AI GENERATED (2026-12-05: shared self-play)
    def _features(self, s: dict) -> tuple[np.ndarray, np.ndarray]:
        """The buffer rows' actor observations and critic inputs: blue's, then in shared mode
        red's (the same featurizer on red's mirrored view)."""
        obs, cin = self.featurize(s)
        if not self._shared:
            return obs, cin
        red_obs, red_cin = self.featurize(mirror_state(s))
        return np.concatenate([obs, red_obs]), np.concatenate([cin, red_cin])
    ### END AI GENERATED
