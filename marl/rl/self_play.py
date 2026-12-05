# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-12-05
# Author:  Austin Beinder
# Usage:
#   - 2026-12-05: Generated this entire file from docs/self_play_plan.md §3:
#     the mirror (team-swap transform) that shows red the game from its own
#     side, so the blue actor, critic and reward work unchanged for red.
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
"""

from __future__ import annotations

from typing import Any

SWAP = {"blue": "red", "red": "blue"}


def _neg(v: Any) -> list[float]:
    return [-float(v[0]), -float(v[1])]


def _player(p: dict) -> dict:
    """One player's entry, rotated, without the blue-only ``calling``."""
    return {"id": p["id"], "pos": _neg(p["pos"]), "vel": _neg(p["vel"]),
            "has_possession": p["has_possession"]}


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
    for key in ("agent", "from", "to", "scorer"):
        if key in out:
            out[key] = _swap_agent(out[key])
    if event["type"] == "goal":
        out["team"] = SWAP[event["team"]]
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
