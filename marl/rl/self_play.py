# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-12-05
# Author:  Austin Beinder
# Usage:
#   - 2026-12-05: Generated this entire file from docs/self_play_plan.md §3:
#     the mirror (team-swap transform) that shows red the game from its own
#     side, so the blue actor, critic and reward work unchanged for red.
#   - 2026-12-05: The opponent pool (plan §4.2-§4.4): frozen actor snapshots
#     and the per-episode opponent draw; by_opponent's win rates per kind.
#     Fouls (docs/foul_plan.md): the mirror carries contact times and swaps
#     foul events.
# ==============================================================================
"""Soccer self-play (docs/self_play_plan.md), the RL side.

The mirror (§3). Soccer's field, goals, walls and physics are symmetric under a 180 degree rotation
about the centre spot that also swaps the teams. So red's game, seen from red's side, is a blue
game: red's players are "blue", blue's are "red", and red attacks "east". ``mirror_state`` and
``mirror_info`` build that view from the env's ``s`` and ``info``; the unchanged ``Featurizer``
then gives red's observations and critic input, and the unchanged ``RewardModule`` red's reward
(the ``goal`` term pays red -1 when blue scores, ``pbrs_ball_to_goal`` pays red for moving the
ball west). ``red_actions`` turns the actor's output in red's view back into world-frame
``actions["red"]`` (ICD §6).

* positions and velocities: ``(x, y) -> (-x, -y)``; ids keep their order within each team;
* events: every ``"blue"`` becomes ``"red"`` and back (kick agents, possession changes, goals);
  ``kick_applied`` becomes red's, read off red's kick events;
* blue-only fields: ``s["ball"]["passer"]`` (a blue id) and each blue's ``calling`` have no red
  counterpart in the env, so red's view has no passer and nobody calling. Self-play rejects
  ``rl.passer_obs`` and ``rl.call_enabled`` at config load for that reason.

Each mirror is its own inverse on the fields both views share.

The opponent pool (§4.2-§4.4, ``rl.self_play``). Every episode draws its red: the current actor
(``latest``, ``latest_share`` of episodes), the env's scripted red (``scripted``,
``scripted_share``), or a frozen snapshot of the actor (``pool``, the rest), drawn uniformly from
the newest ``pool_recent`` fraction of the pool (Bansal et al. 2018's delta). The pool starts
with the stage's starting actor and gains a snapshot every ``snapshot_every`` PPO iterations.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from marl.common.config import Config
from marl.rl.networks import Actor

SWAP = {"blue": "red", "red": "blue"}


def _neg(v: Any) -> list[float]:
    return [-float(v[0]), -float(v[1])]


def _player(p: dict) -> dict:
    """One player's entry, rotated, without the blue-only ``calling``. Its contact times
    (2026-12-05, soccer fouls) are its own, opponents and teammates by id: they carry over as
    they are."""
    out = {"id": p["id"], "pos": _neg(p["pos"]), "vel": _neg(p["vel"]),
           "has_possession": p["has_possession"]}
    for key in ("contact_opponents", "contact_teammates"):  # AI GENERATED (2026-12-05)
        if key in p:
            out[key] = list(p[key])
    return out


def mirror_state(s: dict) -> dict:
    """The global state ``s`` (ICD §5) as red sees it: teams swapped, rotated 180 degrees."""
    return {"step": s["step"],
            "blue": [_player(r) for r in s["red"]],
            "red": [_player(b) for b in s["blue"]],
            "ball": {"pos": _neg(s["ball"]["pos"]), "vel": _neg(s["ball"]["vel"]), "passer": None}}


def _swap_agent(agent: Any) -> Any:
    return None if agent is None else (SWAP[agent[0]], agent[1])


def mirror_event(event: dict) -> dict:
    """One ICD §9 event with the teams swapped."""
    out = dict(event)
    for key in ("agent", "from", "to", "scorer", "free_kick"):  # free_kick: 2026-12-05
        if key in out:
            out[key] = _swap_agent(out[key])
    if event["type"] == "goal":
        out["team"] = SWAP[event["team"]]
    ### AI GENERATED (2026-12-05: soccer fouls)
    if event["type"] == "foul":
        out["players"] = [_swap_agent(a) for a in event["players"]]
        out["charged"] = [_swap_agent(a) for a in event["charged"]]
        out["team"] = None if event["team"] is None else SWAP[event["team"]]
    ### END AI GENERATED
    return out


def mirror_info(info: dict, n_red: int) -> dict:
    """``info`` (ICD §9) as red sees it: every event's teams swapped, and ``kick_applied`` per red
    (from red's kick events: the env's ``kick_applied`` is blue's)."""
    events = [mirror_event(e) for e in info["events"]]
    kicked = [False] * n_red
    for e in events:
        if e["type"] == "kick" and e["agent"][0] == "blue":
            kicked[e["agent"][1]] = True
    return {**info, "events": events, "kick_applied": kicked}


def red_actions(view_actions: dict) -> list[dict]:
    """The actor's ICD action dict for red, built in red's view (``{"blue": [...]}``), as the
    world-frame ``actions["red"]`` list: ``move`` and ``kick_vec`` rotated back, no ``call``."""
    return [{"move": _neg(a["move"]), "kick_trigger": a["kick_trigger"],
             "kick_vec": _neg(a["kick_vec"])} for a in view_actions["blue"]]


LATEST, POOL, SCRIPTED = "latest", "pool", "scripted"
OPPONENT_KINDS = (LATEST, POOL, SCRIPTED)


@dataclass(frozen=True)
class Opponent:
    """Red for one episode: the current actor (``latest``), a frozen snapshot (``pool``, with the
    PPO iteration it was taken at), or the env's scripted red (``scripted``, no actor)."""

    kind: str
    actor: Actor | None = None
    iteration: int | None = None


class OpponentPool:
    """Frozen copies of the actor, and the per-episode opponent draw (``rl.self_play``). The first
    snapshot (the stage's starting actor) is always kept; after it, the newest ``pool_size``."""

    def __init__(self, cfg: Config, actor: Actor):
        self.sp = cfg.rl.self_play
        self._latest = actor
        self.snapshots: list[Opponent] = []

    def add(self, actor: Actor, iteration: int) -> None:
        """Snapshot the actor's current weights (a frozen deep copy)."""
        frozen = copy.deepcopy(actor)
        frozen.eval()
        for param in frozen.parameters():
            param.requires_grad_(False)
        self.snapshots.append(Opponent(POOL, frozen, iteration))
        if len(self.snapshots) > self.sp.pool_size + 1:
            del self.snapshots[1]  # keep the start and the newest pool_size

    def pick(self, rng: np.random.Generator) -> Opponent:
        """One episode's red (one draw from ``rng``, plus one more for a pool snapshot)."""
        u = rng.random()
        if u < self.sp.latest_share:
            return Opponent(LATEST, self._latest)
        if u < self.sp.latest_share + self.sp.scripted_share:
            return Opponent(SCRIPTED)
        n = len(self.snapshots)
        recent = max(1, math.ceil(self.sp.pool_recent * n))
        return self.snapshots[n - recent + int(rng.integers(recent))]

    @property
    def start(self) -> Opponent:
        """The stage's starting actor (the first snapshot)."""
        return self.snapshots[0]

    def lagged(self, iteration: int) -> Opponent:
        """The newest snapshot at least ``eval_lag`` iterations older than ``iteration`` (the
        start if there is none): the head-to-head evaluation's "previous self"."""
        older = [o for o in self.snapshots if o.iteration <= iteration - self.sp.eval_lag]
        return older[-1] if older else self.start


def by_opponent(records: Sequence[Any]) -> dict[str, float]:
    """Episode counts and blue's win / loss rates per opponent kind (``EpisodeRecord.opponent``),
    with fixed keys (CSV columns): ``n_vs_<kind>``, ``win_rate_vs_<kind>``,
    ``loss_rate_vs_<kind>``; nan for a kind with no episodes."""
    out: dict[str, float] = {}
    for kind in OPPONENT_KINDS:
        outcomes = [r.outcome for r in records if r.opponent == kind]
        n = len(outcomes)
        out[f"n_vs_{kind}"] = n
        out[f"win_rate_vs_{kind}"] = outcomes.count("win") / n if n else math.nan
        out[f"loss_rate_vs_{kind}"] = outcomes.count("loss") / n if n else math.nan
    return out
