# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-11-23
# Author:  Austin Beinder
# Usage:
#   - 2026-11-23: Generated this entire file from docs/soccer_env_plan.md §3:
#     the ICD adapter around the PyBullet soccer game
#     (pybulletGame.SoccerEnv), a subclass of the keep-away adapter.
#   - 2026-11-23: Passes shared.soccer.red_policy to the game
#     (docs/red_dribble_plan.md). (Austin Beinder)
#   - 2026-11-24: Passes shared.soccer.red_carry_speed_factor to the game.
#     (Austin Beinder)
#   - 2026-12-05: red_policy "learned" (self-play, docs/self_play_plan.md §4.1):
#     actions["red"] drive red, and reset's "red_policy" option sets one
#     episode's red policy. Fouls (docs/foul_plan.md): the game's foul settings,
#     foul events and each player's contact times in s; free_kicks. (Austin Beinder)
# ==============================================================================
### AI GENERATED
"""ICD adapter around the PyBullet soccer game (``pybulletGame.SoccerEnv``).

Everything but the game it builds is the keep-away adapter's (``PyBulletEnv``): the seeded
spawn (drawn exactly like keepaway), the action translation, the state ``s``, the kick and
possession events, ``s["ball"]["passer"]``, the calls and the test hook. Soccer differs in:

* the game: a field with a goal at each end; blue defends the west goal and attacks east;
* red possession is an ordinary event, not the end of the episode (ICD §7, §8);
* ``terminated`` = a goal by either team on this step; ``truncated`` = the time limit without one;
* one more event, after the kicks and possession changes (ICD §9)::

      {"type": "goal", "team": "blue" | "red", "scorer": ("blue", i) | ("red", j) | None,
       "own_goal": bool, "carried": bool}

  ``team`` gets the point (any ball in a goal scores for the side that doesn't defend it);
  ``scorer`` is whoever last held the ball.

Red's fixed policy is the game's, chosen by ``shared.soccer.red_policy``: ``"chase"`` (every red
chases the ball) or ``"dribble"`` (a red with the ball carries it into blue's goal). The RL side computes the reward from
the goal event (``rl.reward.base = "goal"``).

Fouls (2026-12-05, ``shared.soccer.fouls``, self-play games only; docs/foul_plan.md): every
player in ``s`` gets ``"contact_opponents"`` (seconds of contact with each opponent, by id) and
``"contact_teammates"`` (with each teammate by id, 0 for itself), and each foul is an event after
the possession changes, before the goal::

      {"type": "foul", "kind": "opponent" | "teammate", "players": [id_a, id_b],
       "charged": [id, ...], "team": "blue" | "red" | None, "free_kick": id | None,
       "carrier": bool, "contact_time": float}

  ``charged`` are the players at fault (one, or both), ``team`` the side that concedes the foul
  (None for offsetting fouls between opponents), ``free_kick`` the player given the ball, and
  ``carrier`` whether the fouled player held it. A free kick's change of holder is an ordinary
  ``possession_change`` event, before the foul.

``"learned"`` (2026-12-05, self-play): ``step`` needs ``actions["red"]`` too, one ICD §6 entry per
red (no ``call``), and the reds move and kick under blue's rules; a red's kick is a
``{"type": "kick", "agent": ("red", j)}`` event. ``reset``'s ``"red_policy"`` option sets one
episode's policy (e.g. ``"dribble"`` for a scripted-opponent game in a self-play run).
"""

from __future__ import annotations

from typing import Any

from marl.common.config import SharedConfig
from marl.envs.pybullet_env import PyBulletEnv
from pybulletGame import SoccerConfig, SoccerEnv, Team

RED_POLICIES = ("chase", "dribble", "learned")  # 2026-12-05: reset's "red_policy" option


class PyBulletSoccerEnv(PyBulletEnv):
    """ICD-conformant wrapper around ``SoccerEnv``."""

    SCENARIOS = ("soccer",)

    def __init__(self, cfg: SharedConfig, render_mode: str | None = None,
                 print_collisions: bool = False):
        self._red_policy = cfg.soccer.red_policy  # 2026-12-05: this episode's (reset's option)
        super().__init__(cfg, render_mode, print_collisions)

    def reset(self, seed: int, options: dict[str, Any] | None = None) -> tuple[dict, dict]:
        """As ``PyBulletEnv.reset``, plus one soccer option (2026-12-05): ``"red_policy"``, red's
        policy for this episode instead of ``shared.soccer.red_policy``."""
        options = dict(options or {})
        policy = options.pop("red_policy", self.cfg.soccer.red_policy)
        if policy not in RED_POLICIES:
            raise ValueError(f"red_policy must be one of {RED_POLICIES}, got {policy!r}")
        self._red_policy = policy
        return super().reset(seed, options)

    @property
    def _red_learned(self) -> bool:
        return self._red_policy == "learned"

    def _game_options(self) -> dict:
        return {"red_policy": self._red_policy}

    @staticmethod
    def _make_game(cfg: SharedConfig, render_mode: str | None) -> Any:
        return SoccerEnv(
            SoccerConfig(
                blue_max_speed=cfg.max_speed,
                red_max_speed=cfg.red_max_speed,
                possession_speed_multiplier=cfg.carry_speed_factor,
                free_speed_multiplier=cfg.free_speed_factor,
                player_radius=cfg.player_radius,
                max_kick_speed=cfg.max_kick_speed,
                ball_damping=cfg.ball_damping,
                max_game_time=cfg.max_episode_steps * cfg.control_k * cfg.physics_dt,
                field_length=cfg.field_size[0],
                field_width=cfg.field_size[1],
                goal_width=cfg.soccer.goal_width,
                goal_depth=cfg.soccer.goal_depth,
                action_repeat=cfg.control_k,
                n_blue=cfg.n_blue,
                n_red=cfg.n_red,
                red_policy=cfg.soccer.red_policy,  # AI GENERATED (2026-11-23)
                red_carry_speed_multiplier=cfg.soccer.red_carry_speed_factor,  # 2026-11-24
                # 2026-12-05: fouls (docs/foul_plan.md)
                fouls=cfg.soccer.fouls,
                teammate_fouls=cfg.soccer.teammate_fouls,
                foul_time=cfg.soccer.foul_time,
                foul_grace=cfg.soccer.foul_grace,
                push_margin=cfg.soccer.push_margin,
                free_kick_distance=cfg.soccer.free_kick_distance,
                foul_separation=cfg.soccer.foul_separation,
                free_kicks=cfg.soccer.free_kicks,  # 2026-12-06
            ),
            render_mode=render_mode,
        )

    def _game_events(self, game_info: dict) -> list[dict]:
        events = [self._foul_event(f) for f in game_info.get("fouls", [])]  # 2026-12-05
        goal = game_info["goal"]
        if goal is None:
            return events
        return events + [{
            "type": "goal",
            "team": "blue" if goal.scoring_team == Team.BLUE else "red",
            "scorer": self._holder_id(goal.scorer),
            "own_goal": bool(goal.own_goal),
            "carried": bool(goal.carried),
        }]

    # 2026-12-05: fouls (docs/foul_plan.md)
    def _foul_event(self, foul: Any) -> dict:
        team = {Team.BLUE: "blue", Team.RED: "red"}.get(foul.team)
        return {"type": "foul", "kind": "teammate" if foul.teammates else "opponent",
                "players": [self._holder_id(q) for q in foul.players],
                "charged": [self._holder_id(q) for q in foul.charged],
                "team": team,
                "free_kick": self._holder_id(foul.free_kick),
                "carrier": bool(foul.carrier),
                "contact_time": float(foul.contact_time)}

    def _state(self) -> dict:
        """The keep-away adapter's ``s``, plus each player's contact times with fouls on."""
        s = super()._state()
        if not self.cfg.soccer.fouls:
            return s
        game = self._game
        teams = {"blue": game.blues, "red": game.reds}
        times = {(id(a), id(b)): t for (a, b), t in game.contact_times().items()}

        def between(a, b) -> float:
            return float(times.get((id(a), id(b)), times.get((id(b), id(a)), 0.0)))

        for team, other in (("blue", "red"), ("red", "blue")):
            for entry, player in zip(s[team], teams[team]):
                entry["contact_opponents"] = [between(player, q) for q in teams[other]]
                entry["contact_teammates"] = [0.0 if q is player else between(player, q)
                                              for q in teams[team]]
        return s
### END AI GENERATED
