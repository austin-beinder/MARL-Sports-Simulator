# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-11-23
# Author:  Austin Beinder
# Usage:
#   - 2026-11-23: Generated this entire file from docs/soccer_env_plan.md: SoccerConfig, SoccerEnv
#     and the joystick demo. Modelled on keep_away_env.py (whose static helpers it reuses), with
#     the goals from goal.py. Design decisions (red possession isn't terminal, the first goal ends
#     the game, red just goes to the ball, blue attacks east) by Austin Beinder.
#   - 2026-11-23: SoccerConfig.red_policy: "chase" (as before) or "dribble", where a red with the
#     ball carries it into blue's goal (GoalSpec.dribble_waypoint) and every other red keeps
#     chasing the ball. The joystick demo takes --red-policy. From docs/red_dribble_plan.md;
#     decisions by Austin Beinder.
#   - 2026-11-24: SoccerConfig.red_carry_speed_multiplier: a red holding the ball moves at
#     red_max_speed x this (1.0 by default, as before). Decision by Austin Beinder.
#   - 2026-11-28: Moved this AI citation out of the module docstring into a # block,
#     the team format; no behaviour change. (JC Stinson III)
#   - 2026-12-05: red_policy = "learned" (docs/self_play_plan.md §4.1): step() takes red's commands
#     and kicks, and a learned red moves under blue's speed rules. reset's "red_policy" option sets
#     the policy for one game. Fouls (docs/foul_plan.md), in games with a learned red: contact
#     timers per pair of players, the fault rule, the free kick and the separation, info["fouls"]
#     and contact_times(); free_kicks = "possession" gives a free kick only to a team that had
#     the ball when the contact began (or against a carrier). Decisions by Austin Beinder.
# ==============================================================================
"""The "gym" layer for soccer. Like keep_away_env.KeepAwayEnv, it owns its own pybullet simulation
and is the only thing the RL code needs to talk to:
- reset() builds the field with a goal at each end, the players and the ball.
- step(action, kicks) routes the RL action to the blue players, moves the fixed-policy red players,
  ticks pybullet forward and checks the goals every physics tick.

Rules of soccer (this version):
- Blue is the learner, red follows config.red_policy (or reset's "red_policy" option):
  - "chase": every red chases the ball. A red that gets the ball is standing on it, so it keeps
    still until a blue takes it back.
  - "dribble": a red with the ball carries it into blue's goal (GoalSpec.dribble_waypoint); every
    other red still chases the ball, its own teammate carrying it included, so they trail it.
  - "learned" (2026-12-05, self-play): red is a learner too. step() takes its commands and kicks
    (red_action, red_kicks) exactly like blue's, and it moves under blue's speed rules
    (blue_max_speed, scaled by possession_speed_multiplier / free_speed_multiplier), so both teams
    play by the same rules.
- Blue defends the west goal (x = -field_length / 2) and attacks east.
- Possession is keep-away's: touching a loose ball takes it, and an opponent touching the carrier
  (or the ball) takes it from them, either way round. Only a kick releases the ball; teammates
  can't hand it over. Red getting the ball doesn't end the game.
- A blue player holding the ball can kick it (step's kicks), exactly as in keep-away.
- The first goal ends the game (terminated): any ball in a goal is a point for the team that
  doesn't defend it, kicked, carried in, or an own goal. Reward +1 if blue scored, -1 if red did.
- If nobody scores within max_game_time, the game is cut off (truncated) as a draw, reward 0.
- Blue moves slower while it has the ball (possession_speed_multiplier); its speed without the
  ball can be scaled too (free_speed_multiplier).
- By default the two teams line up kickoff_distance either side of the centre spot, spread across
  the field spawn_separation apart, with the ball on the spot. reset's options override that.
- Fouls (2026-12-05, docs/foul_plan.md; config.fouls, only in games where red is "learned"): a
  blue and a red in contact for foul_time seconds (a gap of up to foul_grace doesn't end a contact)
  is a foul, by the one who pushed harder (its velocity toward the other, averaged over the
  contact). If their pushes are within push_margin m/s of each other, the one without the ball
  fouled, or both if neither has it (offsetting fouls). A foul by one player is a free kick:
  the fouled player gets the ball where it stands, and every opponent within free_kick_distance of
  it is moved straight out to that distance. With config.free_kicks = "possession" (2026-12-06)
  only if the fouled player's team had the ball when the contact began, or the fouler holds it;
  otherwise the two are only moved apart. Offsetting fouls only move the two apart
  (foul_separation). With config.teammate_fouls, two teammates in contact that long foul too (the
  harder pusher, or both), and are moved apart. info["fouls"] lists the step's fouls (Foul).
"""

### AI GENERATED
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pybullet as p

from ball import Ball
from entity import Entity
from field import Field
from goal import PANEL_THICKNESS, standard_goals
from keep_away_env import KeepAwayEnv
from player import Player
from teams import Team

RED_POLICIES = ("chase", "dribble", "learned")  # "learned": 2026-12-05, self-play
RESET_OPTIONS = frozenset({"blue_position", "red_position", "blue_positions", "red_positions",
                           "ball_position", "blue_has_ball", "ball_holder", "red_ball_holder",
                           "red_policy"})  # 2026-12-05: this game's red policy


@dataclass
class SoccerConfig:
    """Tunable parameters for the soccer game. Speeds are in m/s, times in seconds, lengths in
    metres. The defaults are keep-away's (KeepAwayConfig); training passes its own (SharedConfig)."""

    # Players
    blue_max_speed: float = 3.0
    red_max_speed: float = 1.8
    red_gain: float = 240.0  # red's P-controller gain toward the ball (see KeepAwayConfig.red_gain)
    possession_speed_multiplier: float = 0.75  # blue's speed is scaled by this while it holds the ball
    free_speed_multiplier: float = 1.0  # ...and by this while it doesn't
    player_radius: float = 0.3

    # Ball: a kick's speed is capped at max_kick_speed, also the ball's top speed. A ball sent off
    # at v m/s rolls about ln(1 + v) / ball_damping metres.
    max_kick_speed: float = 6.0
    ball_damping: float = 0.4

    # Rules: the game is a draw if nobody scores within max_game_time
    max_game_time: float = 60.0

    # Field and goals (goal.standard_goals: one in the middle of each end wall)
    field_length: float = 21.0
    field_width: float = 13.6
    goal_width: float = 2.0
    goal_depth: float = 0.5

    # Default spawn: each team in a line across the field, kickoff_distance from the centre spot
    # on its own half, players spawn_separation apart; the ball on the centre spot
    kickoff_distance: float = 2.0
    spawn_separation: float = 2.0

    # Physics steps (1/240 s each) per call to step()
    action_repeat: int = 8

    # Team sizes. n_red = 0 is an empty net.
    n_blue: int = 1
    n_red: int = 1

    # Red's policy (RED_POLICIES): "chase" the ball, "dribble" it into blue's goal, or "learned"
    # (2026-12-05): step() is given red's actions
    red_policy: str = "chase"
    # A red holding the ball moves at red_max_speed x this (2026-11-24; 1.0: as fast as without it)
    red_carry_speed_multiplier: float = 1.0

    # Fouls (2026-12-05, docs/foul_plan.md; see the module docstring). Only in games with a learned
    # red: a scripted red never fouls and is never fouled.
    fouls: bool = False
    teammate_fouls: bool = False  # two teammates in contact foul too (needs fouls)
    foul_time: float = 1.0  # s of contact that make a foul
    foul_grace: float = 0.1  # s a contact may drop out without ending
    push_margin: float = 0.2  # m/s: pushes this close are even (both players fouled)
    free_kick_distance: float = 2.0  # m: opponents of the fouled player are moved out to this
    foul_separation: float = 1.0  # m: offsetting fouls and teammate fouls move the two this far apart
    # 2026-12-06 (docs/foul_plan.md §10.1): which one-player fouls between opponents are free kicks.
    # "always"; "possession": only if the fouled player's team had the ball when the contact
    # began, or the fouler holds the ball. The others move the two apart, like offsetting fouls.
    free_kicks: str = "always"


@dataclass
class Contact:
    """Two players touching (2026-12-05): since physics step `start`, last touching at `last`;
    `push_a` / `push_b` sum each player's velocity toward the other over the `ticks` touching
    steps. `ball_team`: the team holding the ball when it began (2026-12-06)."""

    start: int
    last: int
    push_a: float = 0.0
    push_b: float = 0.0
    ticks: int = 0
    ball_team: Team = Team.NONE


@dataclass
class Foul:
    """One foul (2026-12-05). `charged` are the players at fault (one, or both of `players`);
    `team` concedes it (None for offsetting fouls between opponents); `free_kick` is the player
    given the ball (None if nobody was); `carrier`: the fouled player held the ball."""

    players: tuple
    charged: list
    team: Team
    teammates: bool
    free_kick: Optional[Player] = None
    carrier: bool = False
    contact_time: float = 0.0
    moved: list = field(default_factory=list)


class SoccerEnv:

    def __init__(self, config: Optional[SoccerConfig] = None, render_mode: Optional[str] = None):
        """render_mode: "human" opens the pybullet GUI, None runs headless (much faster, for
        training). Like KeepAwayEnv, every game has its own pybullet simulation, and pybullet
        allows only one GUI per process."""
        self.config = config or SoccerConfig()
        cfg = self.config
        if cfg.n_blue < 1 or cfg.n_red < 0:
            raise ValueError(f"need n_blue >= 1 and n_red >= 0, got {cfg.n_blue} and {cfg.n_red}")
        if cfg.red_policy not in RED_POLICIES:
            raise ValueError(f"red_policy must be one of {RED_POLICIES}, got {cfg.red_policy!r}")
        self.render_mode = render_mode
        self.client = p.connect(p.GUI if render_mode == "human" else p.DIRECT)
        if self.client < 0:
            raise RuntimeError("pybullet couldn't connect; it allows only one GUI (render_mode='human') per process")
        self._connected = True  # close() disconnects once: pybullet reuses freed connection ids
        self.rng = random.Random()  # the steal roll's generator, per game

        self.time_step = p.getPhysicsEngineParameters(physicsClientId=self.client)["fixedTimeStep"]
        self.control_dt = cfg.action_repeat * self.time_step
        self.max_game_steps = max(1, round(cfg.max_game_time / self.time_step))

        # Blue defends the west goal, red the east one
        self.goal_specs = standard_goals(cfg.field_length, cfg.field_width, width=cfg.goal_width,
                                         depth=cfg.goal_depth, west_team=Team.BLUE)
        # The goal red attacks: the one blue defends
        self._red_target = next(spec for spec in self.goal_specs if spec.defending_team == Team.BLUE)

        self.field: Optional[Field] = None
        self.ball: Optional[Ball] = None
        self.blues: list = []
        self.reds: list = []
        self.kicks_applied: list = []
        self.red_kicks_applied: list = []  # 2026-12-05: a learned red's kicks
        self.red_mode = cfg.red_policy  # 2026-12-05: this game's red policy (reset's option)
        self.possession_events: list = []
        self.game_steps = 0
        self.winner = Team.NONE
        self.fouls_on = False  # 2026-12-05: this game calls fouls (config.fouls, a learned red)
        self.contacts: dict = {}  # 2026-12-05: (player, player) -> Contact
        self.fouls: list = []  # 2026-12-05: this step's fouls
        self.last_goal = None  # the GoalEvent that ended the game
        self.score = {Team.BLUE: 0, Team.RED: 0}

    # ---------- Gym interface ----------

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """
        Start a new game. Rebuilds the whole simulation so nothing carries over from the last game.
        seed seeds this game's random generator (self.rng), which decides whether steals succeed.

        options can override the spawn (anything left out keeps the default spawn):
        - "blue_position", "red_position": (x, y) in metres, for a team of one player
        - "blue_positions", "red_positions": a list of (x, y), one per player, for a team of any size
        - "ball_position": (x, y) in metres
        - "blue_has_ball": True to start the game with the first blue holding the ball
        - "ball_holder": the index of the blue player who starts with the ball
        - "red_ball_holder": the index of the red player who starts with the ball
        - "red_policy": red's policy for this game (RED_POLICIES), instead of config.red_policy

        Returns (observation, info).
        """
        if seed is not None:
            self.rng.seed(seed)
        options = dict(options or {})
        unknown = set(options) - RESET_OPTIONS
        if unknown:
            raise ValueError(f"unknown reset option(s) {sorted(unknown)}")
        holders = [key for key in ("ball_holder", "blue_has_ball", "red_ball_holder") if key in options]
        if len(holders) > 1:
            raise ValueError(f"give at most one of {holders}")
        cfg = self.config
        blue_holder = options.get("ball_holder", 0 if options.get("blue_has_ball") else None)
        red_holder = options.get("red_ball_holder")
        if blue_holder is not None and not 0 <= blue_holder < cfg.n_blue:
            raise ValueError(f"ball_holder must be a blue index below {cfg.n_blue}, got {blue_holder}")
        if red_holder is not None and not 0 <= red_holder < cfg.n_red:
            raise ValueError(f"red_ball_holder must be a red index below {cfg.n_red}, got {red_holder}")
        red_mode = options.get("red_policy", cfg.red_policy)
        if red_mode not in RED_POLICIES:
            raise ValueError(f"red_policy must be one of {RED_POLICIES}, got {red_mode!r}")
        self.red_mode = red_mode
        # a learned red is a player like blue (2026-12-05)
        red_speed = cfg.blue_max_speed if red_mode == "learned" else cfg.red_max_speed

        c = self.client
        if self.render_mode == "human":
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=c)  # don't draw while rebuilding
        p.resetSimulation(physicsClientId=c)
        Entity.clear_registry(c)  # only this game's entities (goals included)

        self.field = Field(length=cfg.field_length, width=cfg.field_width, physics_client=c,
                           goals=self.goal_specs)
        blue_starts = self._team_spawn(options, "blue", -cfg.kickoff_distance, cfg.n_blue)
        red_starts = self._team_spawn(options, "red", cfg.kickoff_distance, cfg.n_red)
        if blue_holder is not None:
            ball_start = blue_starts[blue_holder].copy()
        elif red_holder is not None:
            ball_start = red_starts[red_holder].copy()
        elif "ball_position" in options:
            ball_start = np.array([*options["ball_position"][:2], 0.0], dtype=float)
        else:
            ball_start = np.zeros(3)

        self.blues = [Player(team=Team.BLUE, radius=cfg.player_radius, initial_position=start,
                             maxJointVelocity=cfg.blue_max_speed, physics_client=c) for start in blue_starts]
        self.reds = [Player(team=Team.RED, radius=cfg.player_radius, initial_position=start,
                            maxJointVelocity=red_speed, physics_client=c) for start in red_starts]
        self.ball = Ball(initial_position=ball_start, maxJointVelocity=cfg.max_kick_speed,
                         linear_damping=cfg.ball_damping, physics_client=c)
        self.ball.rng = self.rng
        self.ball.allow_teammate_handoff = False  # only a kick releases the ball (ICD §8)
        self.ball.play_area = (cfg.field_length / 2, cfg.field_width / 2)  # kicks stay inside the walls...
        self.ball.goal_lanes = list(self.goal_specs)  # ...or go into a goal
        if blue_holder is not None:
            self.ball._player_takes_possession(self.blues[blue_holder])
        elif red_holder is not None:
            self.ball._player_takes_possession(self.reds[red_holder])
        for entity in (*self.blues, *self.reds, self.ball):
            entity.sync_from_pybullet()

        self.game_steps = 0
        self.winner = Team.NONE
        self.last_goal = None
        self.score = {Team.BLUE: 0, Team.RED: 0}
        # Every change of ball holder during the last step() call, as (physics step, old holder,
        # new holder), like KeepAwayEnv.possession_events
        self.possession_events = []
        self._last_holder = self.ball.possession_player
        self.kicks_applied = [False] * len(self.blues)
        self.red_kicks_applied = [False] * len(self.reds)
        self.fouls_on = cfg.fouls and red_mode == "learned"  # 2026-12-05
        self.contacts = {}
        self.fouls = []

        if self.render_mode == "human":
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=c)  # hide the side panels
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=c)
            # Looking straight down with +x to the right and +y up the screen, matching the joystick
            p.resetDebugVisualizerCamera(cameraDistance=self._camera_distance(), cameraYaw=0,
                                         cameraPitch=-89.9, cameraTargetPosition=[0, 0, 0],
                                         physicsClientId=c)
        return self.get_observation(), self._info()

    def step(self, action, kicks=None, red_action=None, red_kicks=None):
        """
        action: one (vx, vy) per blue player in m/s, in index order (a single (vx, vy) for a team
        of one). Each is capped at blue_max_speed and scaled by possession_speed_multiplier while
        that player has the ball (free_speed_multiplier while it doesn't).

        kicks: None (nobody kicks), or one entry per blue player: None for no kick, or the ball's
        velocity (kx, ky) in m/s, capped at max_kick_speed. A kick only happens if that player
        holds the ball at the start of the step. info["kicks"] says which players kicked.

        red_action, red_kicks (2026-12-05): the same for the red players, only when this game's red
        policy is "learned" (red_action is required then, red_kicks optional), None otherwise. A
        learned red moves under blue's rules: capped at blue_max_speed, scaled by the same
        multipliers. info["red_kicks"] says which reds kicked.

        Returns (observation, reward, terminated, truncated, info):
        - reward is +1 when blue scores, -1 when red scores (an own goal by blue included), else 0.
        - terminated is True on a goal. truncated is True when time ran out first (a draw).
        """
        if self.winner != Team.NONE or self.game_steps >= self.max_game_steps:
            raise RuntimeError("The game is over, call reset() to start a new one")
        cfg = self.config
        commands = np.asarray(action, dtype=float)
        if commands.ndim == 1:
            commands = commands[None, :]
        if commands.ndim != 2 or commands.shape[0] != len(self.blues) or commands.shape[1] < 2:
            raise ValueError(f"expected one (vx, vy) per blue player ({len(self.blues)}), got shape {commands.shape}")
        blue_commands = [KeepAwayEnv._clip_speed(command[:2], cfg.blue_max_speed) for command in commands]
        if kicks is None:
            kicks = [None] * len(self.blues)
        if len(kicks) != len(self.blues):
            raise ValueError(f"expected one kick (or None) per blue player ({len(self.blues)}), "
                             f"got {len(kicks)}")
        red_commands = self._red_commands(red_action, red_kicks)  # 2026-12-05
        if red_kicks is None:
            red_kicks = [None] * len(self.reds)
        self.possession_events = []
        self.fouls = []  # 2026-12-05

        # Kicks happen before the physics steps, so "holds the ball" means at the start of the step
        self.kicks_applied = self._kick(self.blues, kicks)
        self.red_kicks_applied = self._kick(self.reds, red_kicks)  # 2026-12-05

        for _ in range(cfg.action_repeat):
            for player, command in zip(self.blues, blue_commands):
                self._move_like_blue(player, command)
            for j, player in enumerate(self.reds):
                if red_commands is not None:  # 2026-12-05: a learned red, under blue's rules
                    self._move_like_blue(player, red_commands[j])
                    continue
                red_velocity = self.red_policy(player)
                player.apply_velocity(red_velocity[0], red_velocity[1])

            p.stepSimulation(physicsClientId=self.client)
            self.ball.sync_from_pybullet()
            for player in (*self.blues, *self.reds):
                player.sync_from_pybullet()
            # an opponent already touching the carrier takes the ball too (see Ball.check_held_contacts)
            self.ball.check_held_contacts()

            self.game_steps += 1
            if self.fouls_on:  # 2026-12-05
                self._update_fouls()
            self._update_rules()
            if self.winner != Team.NONE:
                break  # stop the moment someone scores, even partway through the action

        terminated = self.winner != Team.NONE
        truncated = not terminated and self.game_steps >= self.max_game_steps
        reward = {Team.BLUE: 1.0, Team.RED: -1.0}.get(self.winner, 0.0)
        return self.get_observation(), reward, terminated, truncated, self._info()

    # 2026-12-05: shared by blue and a learned red
    def _kick(self, players: list, kicks: list) -> list:
        """Apply each player's kick (the ball's velocity, or None) if they hold the ball; returns
        which players kicked."""
        applied = [False] * len(players)
        for i, (player, kick) in enumerate(zip(players, kicks)):
            if kick is not None and self.ball.possession_player is player:
                kick_velocity = KeepAwayEnv._clip_speed(np.asarray(kick, dtype=float)[:2],
                                                        self.config.max_kick_speed)
                self.ball.kick_ball(kick_velocity[0], kick_velocity[1])
                applied[i] = True
        return applied

    def _move_like_blue(self, player: Player, command: np.ndarray) -> None:
        """One physics tick of a commanded velocity (already capped at blue_max_speed), slowed by
        possession_speed_multiplier while the player holds the ball, free_speed_multiplier
        otherwise."""
        cfg = self.config
        factor = (cfg.possession_speed_multiplier if self.ball.possession_player is player
                  else cfg.free_speed_multiplier)
        player.apply_velocity(command[0] * factor, command[1] * factor)

    def _red_commands(self, red_action, red_kicks) -> Optional[list]:
        """A learned red's commands, capped at blue_max_speed (None for a scripted red). Checks
        that red's actions come exactly when this game's red policy is "learned"."""
        if self.red_mode != "learned":
            if red_action is not None or red_kicks is not None:
                raise ValueError(f"red's actions are only for red_policy 'learned'; this game's is "
                                 f"{self.red_mode!r}")
            return None
        n_red = len(self.reds)
        if red_action is None and n_red:
            raise ValueError("red_policy 'learned' needs red_action, one (vx, vy) per red")
        commands = (np.asarray(red_action, dtype=float).reshape(-1, 2) if n_red
                    else np.zeros((0, 2)))
        if commands.shape[0] != n_red:
            raise ValueError(f"expected one (vx, vy) per red player ({n_red}), "
                             f"got {commands.shape[0]}")
        if red_kicks is not None and len(red_kicks) != n_red:
            raise ValueError(f"expected one kick (or None) per red player ({n_red}), "
                             f"got {len(red_kicks)}")
        return [KeepAwayEnv._clip_speed(command, self.config.blue_max_speed) for command in commands]

    def close(self):
        """Disconnects this game's simulation, once (pybullet reuses freed connection ids)."""
        if self._connected:
            self._connected = False
            Entity.clear_registry(self.client)
            if p.isConnected(self.client):
                p.disconnect(self.client)

    def __del__(self):
        try:
            self.close()
        except Exception:  # pylint: disable=broad-except
            pass  # e.g. a constructor that failed before connecting, or interpreter shutdown

    # ---------- Fouls (2026-12-05, docs/foul_plan.md) ----------

    def contact_times(self) -> dict:
        """How long (s) each pair of players now in contact has been, keyed by (player, player)
        in index order (blues first, then reds). Only pairs that can foul: opponents, and
        teammates with config.teammate_fouls. Empty when this game calls no fouls."""
        return {pair: (self.game_steps - c.start + 1) * self.time_step
                for pair, c in self.contacts.items()}

    def _update_fouls(self) -> None:
        """Once per physics step: track every contact that can foul, and call the fouls."""
        cfg = self.config
        players = [*self.blues, *self.reds]
        index = {id(q): k for k, q in enumerate(players)}
        touching = set()
        for a in players:
            for other in a.collided_entities:
                k = index.get(id(other))
                if k is None:
                    continue
                b = players[k]
                if a.team == b.team and not cfg.teammate_fouls:
                    continue
                touching.add((a, b) if index[id(a)] < k else (b, a))
        for a, b in touching:
            c = self.contacts.get((a, b))
            if c is None:
                holder = self.ball.possession_player
                c = self.contacts[(a, b)] = Contact(
                    start=self.game_steps, last=self.game_steps,
                    ball_team=Team.NONE if holder is None else holder.team)
            c.last = self.game_steps
            gap = np.asarray(b.position[:2]) - np.asarray(a.position[:2])
            dist = float(np.linalg.norm(gap))
            if dist > 1e-9:
                u = gap / dist
                c.push_a += float(np.dot(a.velocity[:2], u))
                c.push_b += float(np.dot(b.velocity[:2], -u))
            c.ticks += 1
        grace = round(cfg.foul_grace / self.time_step)
        for pair in [pair for pair, c in self.contacts.items() if self.game_steps - c.last > grace]:
            del self.contacts[pair]

        due = [(self.game_steps - c.start + 1, pair) for pair, c in self.contacts.items()
               if (self.game_steps - c.start + 1) * self.time_step >= cfg.foul_time - 1e-9]
        moved: set = set()
        for _, pair in sorted(due, key=lambda d: -d[0]):  # the longest contact first
            if pair not in self.contacts or moved & {id(pair[0]), id(pair[1])}:
                continue  # a restart this step already broke this contact up
            foul = self._call_foul(pair, self.contacts.pop(pair))
            moved |= {id(q) for q in foul.moved}
            self.fouls.append(foul)

    def _call_foul(self, pair: tuple, contact: Contact) -> Foul:
        """Decide who fouled (see the module docstring) and restart play."""
        cfg = self.config
        a, b = pair
        holder = self.ball.possession_player
        teammates = a.team == b.team
        push_a, push_b = contact.push_a / max(contact.ticks, 1), contact.push_b / max(contact.ticks, 1)
        if not teammates and holder in pair:  # the harder pusher; even: the one without the ball
            carrier_push, other_push = (push_a, push_b) if holder is a else (push_b, push_a)
            charged = [holder if carrier_push - other_push >= cfg.push_margin
                       else (b if holder is a else a)]
        elif abs(push_a - push_b) < cfg.push_margin:
            charged = [a, b]
        else:
            charged = [a] if push_a > push_b else [b]
        foul = Foul(players=pair, charged=charged, teammates=teammates,
                    team=a.team if teammates else (charged[0].team if len(charged) == 1 else Team.NONE),
                    carrier=holder in pair and holder not in charged,
                    contact_time=(self.game_steps - contact.start + 1) * self.time_step)
        victim = None if teammates or len(charged) == 2 else (b if charged[0] is a else a)
        if victim is not None and cfg.free_kicks == "possession":  # 2026-12-06
            if contact.ball_team != victim.team and holder is not charged[0]:
                victim = None  # a loose ball or the fouler's: no free kick
        if victim is None:
            foul.moved = self._separate(a, b)
        else:
            foul.free_kick = victim
            foul.moved = self._free_kick(victim)
        return foul

    def _free_kick(self, victim: Player) -> list:
        """The fouled player gets the ball where it stands; every opponent within
        free_kick_distance is moved straight out to it. Returns the players moved."""
        cfg = self.config
        if self.ball.possession_player is not victim:
            self.ball._player_takes_possession(victim)
        here = np.asarray(victim.position[:2], dtype=float)
        moved = [victim]
        for q in (self.reds if victim.team == Team.BLUE else self.blues):
            gap = np.asarray(q.position[:2], dtype=float) - here
            dist = float(np.linalg.norm(gap))
            if dist >= cfg.free_kick_distance:
                continue
            if dist < 1e-9:  # straight back toward its own goal
                gap, dist = np.array([1.0 if q.team == Team.RED else -1.0, 0.0]), 1.0
            self._teleport(q, here + gap / dist * cfg.free_kick_distance)
            moved.append(q)
        return moved

    def _separate(self, a: Player, b: Player) -> list:
        """Move two players foul_separation apart along the line between them."""
        gap = np.asarray(b.position[:2], dtype=float) - np.asarray(a.position[:2], dtype=float)
        dist = float(np.linalg.norm(gap))
        u = gap / dist if dist > 1e-9 else np.array([0.0, 1.0])
        half = self.config.foul_separation / 2
        self._teleport(a, np.asarray(a.position[:2], dtype=float) - u * half)
        self._teleport(b, np.asarray(b.position[:2], dtype=float) + u * half)
        return [a, b]

    def _teleport(self, player: Player, xy) -> None:
        """Put a player at (x, y), kept inside the walls, standing still. A carrier keeps the ball."""
        cfg = self.config
        x = float(np.clip(xy[0], -cfg.field_length / 2 + cfg.player_radius, cfg.field_length / 2 - cfg.player_radius))
        y = float(np.clip(xy[1], -cfg.field_width / 2 + cfg.player_radius, cfg.field_width / 2 - cfg.player_radius))
        # the slider joints are relative to the body's base (as in Ball._player_takes_possession)
        bx, by, _ = p.getBasePositionAndOrientation(player.body_id, physicsClientId=self.client)[0]
        p.resetJointState(player.body_id, 0, targetValue=x - bx, targetVelocity=0, physicsClientId=self.client)
        p.resetJointState(player.body_id, 1, targetValue=y - by, targetVelocity=0, physicsClientId=self.client)
        player.sync_from_pybullet()
        if self.ball.possession_player is player:
            self.ball._player_takes_possession(player)  # snap the ball back above it
            self.ball.sync_from_pybullet()

    # ---------- Red's fixed policy ----------

    def red_policy(self, player: Player) -> np.ndarray:
        """Red's velocity (m/s), with keep-away's P-controller. Every red chases the ball; a red
        holding it is on top of it, so under "chase" it keeps still. Under "dribble" a red holding
        the ball runs it into blue's goal instead, through the waypoints of
        GoalSpec.dribble_waypoint (the same rule as blue's scripted dribble baseline). A red
        carrying the ball moves at red_max_speed x red_carry_speed_multiplier (2026-11-24)."""
        cfg = self.config
        target = self.ball.position
        max_speed = cfg.red_max_speed
        if self.ball.possession_player is player:
            max_speed *= cfg.red_carry_speed_multiplier  # AI GENERATED (2026-11-24)
            if self.red_mode == "dribble":  # 2026-12-05: this game's policy
                target = self._red_target.dribble_waypoint(player.position, cfg.player_radius)
        return KeepAwayEnv.chase_velocity(player.position, target, cfg.red_gain, max_speed)

    # ---------- Goals ----------

    @property
    def blue_goal(self):
        """The goal blue defends (west); a ball in it is a point for red."""
        return self.field.goal_defended_by(Team.BLUE)[0]

    @property
    def red_goal(self):
        """The goal red defends (east), the one blue attacks."""
        return self.field.goal_defended_by(Team.RED)[0]

    # ---------- Observations ----------

    def get_observation(self) -> dict:
        """Every player's observables (with wall distances), the ball's, the goals, the score and
        the game clock."""
        return {
            "blues": [self._player_observation(player) for player in self.blues],
            "reds": [self._player_observation(player) for player in self.reds],
            "ball": self.ball.get_observables(),
            "goals": [{"name": goal.spec.name, "center": goal.spec.center, "normal": goal.spec.normal,
                       "defending_team": goal.defending_team} for goal in self.field.goals],
            "score": dict(self.score),
            "game": {
                "time": self.game_steps * self.time_step,
                "time_remaining": (self.max_game_steps - self.game_steps) * self.time_step,
                "winner": self.winner,
            },
        }

    # ---------- Internals ----------

    def _update_rules(self):
        """Record changes of ball holder, then check both goals (once per physics step)."""
        holder = self.ball.possession_player
        if holder is not self._last_holder:
            self.possession_events.append((self.game_steps, self._last_holder, holder))
            self._last_holder = holder
        for goal in self.field.goals:
            event = goal.update(self.ball)
            if event is not None and self.winner == Team.NONE:
                self.last_goal = event
                self.winner = event.scoring_team
                self.score[event.scoring_team] += 1

    def _team_spawn(self, options: dict, team: str, x: float, count: int) -> list:
        """Start positions (x, y, 0) for one team, from the reset options or the default line-up."""
        single, many = f"{team}_position", f"{team}_positions"
        if single in options and many in options:
            raise ValueError(f"give {single} or {many}, not both")
        if single in options:
            if count != 1:
                raise ValueError(f"{single} is for a team of one; this team has {count} players, use {many}")
            points = [options[single]]
        elif many in options:
            points = list(options[many])
            if len(points) != count:
                raise ValueError(f"{many} needs {count} positions, got {len(points)}")
        else:
            spacing = self.config.spawn_separation
            points = [(x, (i - (count - 1) / 2) * spacing) for i in range(count)]
        return [np.array([*point[:2], 0.0], dtype=float) for point in points]

    def _player_observation(self, player: Player) -> dict:
        observation = player.get_observables()
        walls = self.field.get_wall_vectors(player.position, radius=player.radius)
        observation["wall_distances"] = {name: info["distance"] for name, info in walls.items()}
        return observation

    def _camera_distance(self, margin: float = 1.04) -> float:
        """How far above the field the GUI camera has to be for the field, its walls and the goal
        pockets to just fill the window (as KeepAwayEnv._camera_distance)."""
        cfg = self.config
        half_length = cfg.field_length / 2 + max(self.field.wall_thickness, cfg.goal_depth + PANEL_THICKNESS)
        half_width = cfg.field_width / 2 + self.field.wall_thickness
        proj = p.getDebugVisualizerCamera(physicsClientId=self.client)[3]
        if not proj or proj[0] <= 0 or proj[5] <= 0:
            return max(cfg.field_length, cfg.field_width * 1.6)
        distance = max(half_width * proj[5], half_length * proj[0]) * margin
        return distance + self.field.wall_height

    def _info(self) -> dict:
        return {
            "winner": self.winner,
            "game_time": self.game_steps * self.time_step,
            "kicks": list(self.kicks_applied),
            "red_kicks": list(self.red_kicks_applied),  # 2026-12-05
            "fouls": list(self.fouls),  # 2026-12-05
            "goal": self.last_goal,
            "score": dict(self.score),
        }


def main() -> None:
    """
    Play soccer as blue with an on-screen joystick against red (--red-policy chase, the default,
    or dribble). Space kicks the ball the way the joystick points; pushing the knob further kicks
    harder. Every goal is printed, and a new game starts after each goal or time-out.
    """
    import argparse  # pylint: disable=import-outside-toplevel
    import tkinter as tk  # pylint: disable=import-outside-toplevel
    from joystick import Joystick  # pylint: disable=import-outside-toplevel

    parser = argparse.ArgumentParser(description="Play soccer as blue with an on-screen joystick.")
    parser.add_argument("--red-policy", choices=("chase", "dribble"), default="chase",
                        help="red chases the ball (chase) or carries it into your goal (dribble)")
    args = parser.parse_args()

    env = SoccerEnv(SoccerConfig(red_policy=args.red_policy), render_mode="human")
    env.reset()
    tally = {Team.BLUE: 0, Team.RED: 0, Team.NONE: 0}

    root = tk.Tk()
    root.title("Blue joystick")
    joystick = Joystick(root, max_speed=env.config.blue_max_speed)
    joystick.pack(padx=10, pady=10)
    status = tk.Label(root, font=("Consolas", 10), justify=tk.LEFT)
    status.pack(padx=10, pady=(0, 10))

    window_open = True
    kick_requested = False

    def on_close():
        nonlocal window_open
        window_open = False

    def on_space(_event=None):
        nonlocal kick_requested
        kick_requested = True

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.bind("<space>", on_space)

    while window_open and p.isConnected(env.client):
        frame_start = time.time()
        kicks = None
        if kick_requested:
            kicks = [joystick.velocity / env.config.blue_max_speed * env.config.max_kick_speed]
            kick_requested = False
        try:
            observation, _, terminated, truncated, info = env.step(joystick.velocity, kicks=kicks)
        except p.error:
            break  # the pybullet window was closed mid-step

        if terminated or truncated:
            tally[info["winner"]] += 1
            goal = info["goal"]
            if goal is not None:
                how = "carried in" if goal.carried else "kicked in"
                who = goal.scorer_team.name.title() if goal.scorer is not None else "nobody"
                own = " (own goal)" if goal.own_goal else ""
                print(f"GOAL for {goal.scoring_team.name.title()}: {how} by {who}{own} "
                      f"after {info['game_time']:.1f} s")
            else:
                print(f"Time ran out after {info['game_time']:.1f} s: a draw")
            observation, info = env.reset()

        status.config(text=f"time   {observation['game']['time']:5.1f} s\n"
                           f"games  blue {tally[Team.BLUE]} - {tally[Team.RED]} red "
                           f"({tally[Team.NONE]} drawn)\n"
                           f"space  kick")
        root.update()
        time.sleep(max(0.0, env.control_dt - (time.time() - frame_start)))

    root.destroy()
    env.close()


if __name__ == "__main__":
    main()
### END AI GENERATED
