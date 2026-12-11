# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-10-10
# Author:  JC Stinson III (LifeHackerIII)
# Usage:
#   - 2026-10-10: Generated this entire file: the seeded, pure spawn sampler
#     (start type draw + rejection sampling under the design #17 / ICD §8-§9
#     constraints).
#   - 2026-11-07: The max_ball_dist reset option: a free ball spawns within that
#     distance of a blue player (0 = anywhere); the curriculum grows it. The
#     passing_drill spawn (blues on a circle around red, one of them holding the
#     ball) and the drill_radius option; the pass_practice spawn (teammates
#     pass_distance from the holder, no red), also used by pass_practice_moving,
#     and the pass_distance option; the catch_start_mix option (a share of
#     keepaway resets use the pass practice layout, plus red); claim_ball always
#     has a loose ball. Pylint cleanup: wrapped lines over 100 characters; no
#     behaviour change. (Austin Beinder)
#   - 2026-11-23: soccer: drawn exactly like keepaway. (Austin Beinder)
#   - 2026-11-24: soccer kickoff layouts (soccer_start_mix and its options):
#     the ball near a spot, a team on the ball, blues sometimes caught upfield
#     but able to get back. (Austin Beinder)
#   - 2026-11-25: Citation cleanup (backlog task 9): one Usage entry per PR,
#     oldest first; no behaviour change.
#   - 2026-11-28: Repaired this header after the soccer merges (#49's merged
#     11-07 entry back, the 11-23 entry after it).
#     Usage entries put in date order.
#   - 2026-12-05: The mirror_share option (soccer self-play): a share of resets
#     rotated 180 deg with the teams swapped, so a red may start holding the ball
#     (Spawn.red_holder). Then the halfway-line formation (formation_share and
#     its options): each team lined up across the field on its own side of the
#     halfway line, the ball a little toward one team. (Austin Beinder)
# ==============================================================================
"""Reference spawn sampler (design #17, ICD §8-§9).

A pure function: (random generator, scenario + field parameters, reset options)
-> positions. numpy only (no torch), so the env owner can use it unchanged.

Start types:

* ``possession`` -- the ball starts on a blue player (held at step 0).
* ``free_ball``  -- the ball starts loose, closer to some blue than to any red
  (if ``require_blue_closer``), and outside every player's possession radius.
* ``target``     -- goto_target only: the ball is an immobile target.

passing_drill (2026-11-08) always starts with a blue holding the ball (``possession``), and its
own layout: the blues spread evenly round a circle of about ``drill_radius`` metres (radius
+-15%, each angle +-15 deg) with red near the middle (within 30% of the radius). Only
``min_clearance`` and ``drill_radius`` apply; ``start_mix``, ``require_blue_closer``,
``min_red_ball_dist`` and ``max_ball_dist`` don't (red always starts about one radius from the
carrier).

pass_practice and pass_practice_moving (2026-11-09) also always start with a blue holding the
ball, with no red. Every other blue stands ``pass_distance`` metres (+-15%) from the holder, in a
random direction. Only ``min_clearance`` and ``pass_distance`` apply.

``catch_start_mix`` (keepaway only, 2026-11-11): the share of resets that start like pass
practice -- a random blue holding the ball, every other blue ``pass_distance`` (+-15%) from it --
with each red anywhere at least ``min_red_ball_dist`` from the ball (and ``min_clearance`` from
everyone). The other resets are the usual keepaway starts (``start_mix``, ``max_ball_dist``, ...).
A curriculum steps it from 1 down to 0, so a policy trained on pass practice meets red in the
layout it knows first. With 0 the draws are exactly the same as before the option existed.

``soccer_start_mix`` (soccer only, 2026-11-24): the share of resets that use a kickoff layout
(``_kickoff_spawn``): a loose ball near the centre spot or a quarter spot, one player of the team
"on the ball" about ``near_ball_dist`` from it, everyone else on their own side of the ball, and,
when red is on the ball, sometimes blues caught upfield who can still get back in time. Its start
types are ``KICKOFF_START_TYPES``; red may be nearest the ball, unlike every other start. With 0
the draws are exactly the same as before the option existed.

Constraints (all other start types): every player is inside the walls; any two players
are at least ``min_clearance`` apart; every red is at least
``min_red_ball_dist`` (> possession radius) from the ball, so no reset starts
with red possession or an unavoidable instant loss.

``formation_share`` (soccer only, 2026-12-08): the share of resets that start like a real
kickoff (``_formation_spawn``): each team lined up across the field ``formation_distance`` from
the halfway line on its own side (blues west, reds east), ``formation_spacing`` apart, and the
ball loose on the halfway line's centre but ``formation_ball_offset`` toward one team, drawn
50/50, which gets the head start. Everything moves up to ``formation_jitter`` in x and y. Its
start types are ``FORMATION_START_TYPES`` (named for the team nearer the ball). It is drawn
before ``soccer_start_mix``, which applies to the other resets. With 0 the draws are exactly the
same as before the option existed.

``mirror_share`` (soccer only, n_blue = n_red, 2026-12-05, docs/self_play_plan.md §4.1): the
share of resets whose spawn, drawn as above, is then rotated 180 degrees about the centre spot
with the teams swapped: blue i starts where red i would have, mirrored, and the other way round.
A blue holder becomes a red holder (``Spawn.red_holder``). So every start the options describe is
as likely from red's side as from blue's, which self-play needs. A mirrored kickoff layout reports
the start type of its mirror image from blue's side (red on the ball <-> blue on the ball;
``kickoff_red_upfield`` becomes ``kickoff_blue``); a mirrored possession start reports
``free_ball`` (no blue holds the ball), and ``Spawn.mirrored`` is True. With 0 the draws are
exactly the same as before the option existed (the coin is drawn last, and only when it's on).

``max_ball_dist`` (free-ball starts only, 2026-11-07): if > 0, the ball spawns
uniformly in a disc of that radius around a random blue player, instead of
anywhere on the field. Small values make the start easy (the ball is right
there); 0 means anywhere, the real task. The curriculum
(``curriculum/runner.py``) grows it, like the goal radius in CACTUS (Phan et
al. 2024). With 0, the draws are exactly the same as before the option existed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

START_POSSESSION = "possession"
START_FREE_BALL = "free_ball"
START_TARGET = "target"

RESET_OPTION_KEYS = frozenset(
    {"start_mix", "require_blue_closer", "min_clearance", "min_red_ball_dist",
     # AI GENERATED (max_ball_dist)
     "max_ball_dist",
     "drill_radius",  # AI GENERATED (2026-11-08)
     "pass_distance",  # AI GENERATED (2026-11-09)
     "catch_start_mix",  # AI GENERATED (2026-11-11)
     # AI GENERATED (2026-11-24): soccer kickoff layouts
     "soccer_start_mix", "ball_spot_weights", "red_ball_share", "near_ball_dist",
     "opponent_ball_dist", "upfield_share",
     "mirror_share",  # AI GENERATED (2026-12-05)
     # AI GENERATED (2026-12-08): the halfway-line formation
     "formation_share", "formation_distance", "formation_spacing", "formation_ball_offset",
     "formation_jitter"}
)
### AI GENERATED (2026-11-24: soccer kickoff layouts)
START_KICKOFF_BLUE = "kickoff_blue"  # a blue is nearest the loose ball
START_KICKOFF_RED = "kickoff_red"  # a red is nearest it, every blue goal-side of the ball
START_KICKOFF_RED_UPFIELD = "kickoff_red_upfield"  # ...with 1 to n_blue blues past the ball
KICKOFF_START_TYPES = (START_KICKOFF_BLUE, START_KICKOFF_RED, START_KICKOFF_RED_UPFIELD)
### END AI GENERATED
### AI GENERATED (2026-12-08: the halfway-line formation)
START_FORMATION_BLUE = "formation_blue"  # lined up at the halfway line, the ball toward blue
START_FORMATION_RED = "formation_red"  # ...the ball toward red
FORMATION_START_TYPES = (START_FORMATION_BLUE, START_FORMATION_RED)
# every start type that isn't one of the usual starts (the ones eval.csv plays by default)
LAYOUT_START_TYPES = KICKOFF_START_TYPES + FORMATION_START_TYPES
### END AI GENERATED


@dataclass(frozen=True)
class Spawn:
    start_type: str
    blue_pos: tuple[tuple[float, float], ...]
    red_pos: tuple[tuple[float, float], ...]
    ball_pos: tuple[float, float]
    holder: int | None  # index of the blue holding the ball (possession starts only)
    ### AI GENERATED (2026-12-05: mirror_share)
    red_holder: int | None = None  # index of the red holding the ball (a mirrored possession start)
    mirrored: bool = False  # rotated 180 deg with the teams swapped
    ### END AI GENERATED


### AI GENERATED (2026-12-05: mirror_share)
# A mirrored kickoff layout's start type, from blue's side
_MIRRORED_START_TYPE = {START_KICKOFF_BLUE: START_KICKOFF_RED,
                        START_KICKOFF_RED: START_KICKOFF_BLUE,
                        START_KICKOFF_RED_UPFIELD: START_KICKOFF_BLUE,
                        START_POSSESSION: START_FREE_BALL,
                        # 2026-12-08: the ball toward the other team
                        START_FORMATION_BLUE: START_FORMATION_RED,
                        START_FORMATION_RED: START_FORMATION_BLUE}


def mirror_spawn(sp: Spawn) -> Spawn:
    """The spawn rotated 180 deg about the centre spot with the teams swapped (needs as many
    blues as reds). Its own inverse, up to the start type and the ``mirrored`` flag."""
    if len(sp.blue_pos) != len(sp.red_pos):
        raise ValueError(f"mirroring a spawn needs n_blue = n_red, got {len(sp.blue_pos)} and "
                         f"{len(sp.red_pos)}")

    def neg(points):
        return tuple((-x, -y) for x, y in points)

    return Spawn(start_type=_MIRRORED_START_TYPE.get(sp.start_type, sp.start_type),
                 blue_pos=neg(sp.red_pos), red_pos=neg(sp.blue_pos),
                 ball_pos=(-sp.ball_pos[0], -sp.ball_pos[1]),
                 holder=sp.red_holder, red_holder=sp.holder, mirrored=not sp.mirrored)
### END AI GENERATED


def sample_spawn(
    rng: np.random.Generator,
    *,
    scenario: str,
    n_blue: int,
    n_red: int,
    field_size: tuple[float, float],
    player_radius: float,
    possession_radius: float,
    options: dict[str, Any],
    max_tries: int = 10_000,
    soccer_speeds: tuple[float, float, float] | None = None,  # AI GENERATED (2026-11-24)
) -> Spawn:
    """Sample one start state. Deterministic for a given generator state.

    ``soccer_speeds`` (2026-11-24): (a free blue's, a free red's, a carrying red's speed) in m/s,
    needed only when a soccer kickoff layout is drawn (its upfield blues must be able to get
    back in time).

    Raises ``ValueError`` for bad options and ``RuntimeError`` if the constraints
    can't be met (e.g. too many players for the field).
    """
    ### AI GENERATED (2026-12-05: mirror_share, drawn after everything else)
    sp = _sample_spawn(rng, scenario=scenario, n_blue=n_blue, n_red=n_red, field_size=field_size,
                       player_radius=player_radius, possession_radius=possession_radius,
                       options=options, max_tries=max_tries, soccer_speeds=soccer_speeds)
    share = float(options["mirror_share"])
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"mirror_share must be in [0, 1], got {share}")
    if share > 0 and (scenario != "soccer" or n_blue != n_red):
        raise ValueError(f"mirror_share needs the soccer scenario and n_blue = n_red, got "
                         f"{scenario!r} with {n_blue} blue and {n_red} red")
    if share > 0 and rng.random() < share:
        return mirror_spawn(sp)
    return sp


def _sample_spawn(rng, *, scenario, n_blue, n_red, field_size, player_radius, possession_radius,
                  options, max_tries, soccer_speeds) -> Spawn:
    """``sample_spawn`` before the mirror (2026-12-05: was its body)."""
    ### END AI GENERATED
    unknown = set(options) - RESET_OPTION_KEYS
    missing = RESET_OPTION_KEYS - set(options)
    if unknown or missing:
        raise ValueError(f"reset options: unknown {sorted(unknown)}, missing {sorted(missing)}")
    # AI GENERATED (drills)
    if scenario not in ("keepaway", "goto_target", "passing_drill", "pass_practice",
                        "pass_practice_moving",
                        "claim_ball",  # AI GENERATED (2026-11-14)
                        "soccer"):  # AI GENERATED (2026-11-23): drawn exactly like keepaway
        raise ValueError(f"unknown scenario {scenario!r}")

    clearance = float(options["min_clearance"])
    red_ball = float(options["min_red_ball_dist"])
    ### AI GENERATED
    max_ball = float(options["max_ball_dist"])  # 0 = anywhere
    if max_ball < 0:
        raise ValueError(f"max_ball_dist must be >= 0 (0 = anywhere), got {max_ball}")
    ### END AI GENERATED
    half = np.asarray(field_size, dtype=float) / 2.0
    lo, hi = -half + player_radius, half - player_radius
    ### AI GENERATED (2026-11-08)
    if scenario == "passing_drill":
        return _drill_spawn(rng, n_blue, n_red, lo, hi, clearance,
                            float(options["drill_radius"]), max_tries)
    if scenario in ("pass_practice", "pass_practice_moving"):  # 2026-11-09
        return _practice_spawn(rng, n_blue, n_red, lo, hi, clearance,
                               float(options["pass_distance"]), max_tries)
    ### END AI GENERATED
    ### AI GENERATED (2026-11-11: catch_start_mix)
    catch_mix = float(options["catch_start_mix"])
    if not 0.0 <= catch_mix <= 1.0:
        raise ValueError(f"catch_start_mix must be in [0, 1], got {catch_mix}")
    # Drawn only when the option is on, so catch_start_mix = 0 leaves every other draw unchanged
    if scenario == "keepaway" and catch_mix > 0 and rng.random() < catch_mix:
        return _practice_spawn(rng, n_blue, n_red, lo, hi, clearance,
                               float(options["pass_distance"]), max_tries,
                               red_ball=red_ball)
    ### END AI GENERATED
    ### AI GENERATED (2026-12-08: the halfway-line formation)
    formation = float(options["formation_share"])
    if not 0.0 <= formation <= 1.0:
        raise ValueError(f"formation_share must be in [0, 1], got {formation}")
    if formation > 0 and scenario != "soccer":
        raise ValueError(f"formation_share needs the soccer scenario, got {scenario!r}")
    # Drawn only when the option is on, so formation_share = 0 leaves every other draw unchanged
    if formation > 0 and rng.random() < formation:
        return _formation_spawn(rng, n_blue, n_red, lo, hi, clearance, possession_radius,
                                options, max_tries)
    ### END AI GENERATED
    ### AI GENERATED (2026-11-24: soccer kickoff layouts)
    kickoff_mix = float(options["soccer_start_mix"])
    if not 0.0 <= kickoff_mix <= 1.0:
        raise ValueError(f"soccer_start_mix must be in [0, 1], got {kickoff_mix}")
    if kickoff_mix > 0 and scenario != "soccer":
        raise ValueError(f"soccer_start_mix needs the soccer scenario, got {scenario!r}")
    # Drawn only when the option is on, so soccer_start_mix = 0 leaves every other draw unchanged
    if kickoff_mix > 0 and rng.random() < kickoff_mix:
        if soccer_speeds is None:
            raise ValueError("a soccer kickoff layout needs soccer_speeds")
        return _kickoff_spawn(rng, n_blue, n_red, float(field_size[0]), lo, hi, clearance,
                              possession_radius, options, soccer_speeds, max_tries)
    ### END AI GENERATED

    # Draw the start type FIRST, so it depends only on the seed (ICD §2).
    if scenario == "goto_target":
        start_type, holder = START_TARGET, None
    # AI GENERATED (2026-11-14): always a loose ball (start_mix doesn't apply)
    elif scenario == "claim_ball":
        start_type, holder = START_FREE_BALL, None
    elif rng.random() < float(options["start_mix"]):
        start_type, holder = START_POSSESSION, int(rng.integers(n_blue))
    else:
        start_type, holder = START_FREE_BALL, None

    for _ in range(max_tries):
        players = rng.uniform(lo, hi, size=(n_blue + n_red, 2))
        blue, red = players[:n_blue], players[n_blue:]
        ### AI GENERATED (the max_ball_dist branch)
        if holder is not None:
            ball = blue[holder].copy()
        elif start_type == START_FREE_BALL and max_ball > 0:
            ball = _ball_near(rng, blue, max_ball)
            if np.any(ball < lo) or np.any(ball > hi):
                continue  # outside the walls
        else:
            ball = rng.uniform(lo, hi)
        ### END AI GENERATED
        if _ok(start_type, blue, red, ball, clearance, red_ball, possession_radius, options):
            return Spawn(
                start_type=start_type,
                blue_pos=tuple((float(x), float(y)) for x, y in blue),
                red_pos=tuple((float(x), float(y)) for x, y in red),
                ball_pos=(float(ball[0]), float(ball[1])),
                holder=holder,
            )
    raise RuntimeError(
        f"no valid {start_type} spawn after {max_tries} tries; the constraints are too tight "
        f"for field_size={tuple(field_size)} with {n_blue} blue + {n_red} red"
    )


### AI GENERATED
DRILL_RADIUS_JITTER = 0.15  # the circle's radius varies +-15%
DRILL_ANGLE_JITTER = np.radians(15.0)  # each blue's angle varies +-15 deg from even spacing
DRILL_RED_SPREAD = 0.3  # red starts within 30% of the radius from the circle's centre


def _drill_spawn(rng, n_blue, n_red, lo, hi, clearance, radius, max_tries) -> Spawn:
    """passing_drill: blues round a circle, red near its centre, a random blue holding the ball."""
    if radius <= 0:
        raise ValueError(f"drill_radius must be > 0, got {radius}")
    holder = int(rng.integers(n_blue))  # drawn first, like the start type in sample_spawn
    for _ in range(max_tries):
        r = radius * rng.uniform(1 - DRILL_RADIUS_JITTER, 1 + DRILL_RADIUS_JITTER)
        angles = (rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(n_blue) / n_blue
                  + rng.uniform(-DRILL_ANGLE_JITTER, DRILL_ANGLE_JITTER, size=n_blue))
        center = rng.uniform(lo, hi)
        blue = center + r * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        spread = DRILL_RED_SPREAD * r * np.sqrt(rng.random(n_red))
        red_angles = rng.uniform(0, 2 * np.pi, size=n_red)
        red = center + spread[:, None] * np.stack([np.cos(red_angles), np.sin(red_angles)], axis=-1)
        players = np.concatenate([blue, red])
        if np.any(players < lo) or np.any(players > hi):
            continue  # outside the walls
        d = np.linalg.norm(players[:, None, :] - players[None, :, :], axis=-1)
        if d[np.triu_indices(len(players), k=1)].min() < clearance:
            continue
        ball = blue[holder]
        return Spawn(
            start_type=START_POSSESSION,
            blue_pos=tuple((float(x), float(y)) for x, y in blue),
            red_pos=tuple((float(x), float(y)) for x, y in red),
            ball_pos=(float(ball[0]), float(ball[1])),
            holder=holder,
        )
    raise RuntimeError(
        f"no valid passing_drill spawn after {max_tries} tries; drill_radius={radius} doesn't fit "
        f"{n_blue} blue + {n_red} red at min_clearance={clearance}"
    )


PASS_DISTANCE_JITTER = 0.15  # 2026-11-09: each teammate stands pass_distance +-15% from the holder


def _practice_spawn(rng, n_blue, n_red, lo, hi, clearance, distance, max_tries,
                    red_ball=None) -> Spawn:
    """pass_practice (2026-11-09): a random blue holds the ball; every other blue stands about
    ``distance`` m from it (+-15%) in a random direction. No red.

    With ``red_ball`` (2026-11-11, keepaway's catch_start_mix) the reds are placed too: anywhere
    at least ``red_ball`` from the ball and ``clearance`` from every player."""
    if distance <= 0:
        raise ValueError(f"pass_distance must be > 0, got {distance}")
    if n_red and red_ball is None:
        raise ValueError(f"pass_practice has no red players, got n_red={n_red}")
    holder = int(rng.integers(n_blue))  # drawn first, like the start type in sample_spawn
    for _ in range(max_tries):
        origin = rng.uniform(lo, hi)
        n_other = n_blue - 1
        dist = distance * rng.uniform(1 - PASS_DISTANCE_JITTER, 1 + PASS_DISTANCE_JITTER,
                                      size=n_other)
        angles = rng.uniform(0, 2 * np.pi, size=n_other)
        others = origin + dist[:, None] * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        blue = np.insert(others, holder, origin, axis=0)
        if np.any(blue < lo) or np.any(blue > hi):
            continue  # outside the walls
        ### AI GENERATED (2026-11-11: reds for catch_start_mix; none drawn without them)
        red = rng.uniform(lo, hi, size=(n_red, 2)) if n_red else np.zeros((0, 2))
        if n_red and np.linalg.norm(red - origin, axis=-1).min() < red_ball:
            continue  # red starts too close to the ball
        players = np.concatenate([blue, red])
        d = np.linalg.norm(players[:, None, :] - players[None, :, :], axis=-1)
        if len(players) > 1 and d[np.triu_indices(len(players), k=1)].min() < clearance:
            continue
        ### END AI GENERATED
        return Spawn(
            start_type=START_POSSESSION,
            blue_pos=tuple((float(x), float(y)) for x, y in blue),
            red_pos=tuple((float(x), float(y)) for x, y in red),  # AI GENERATED (2026-11-11)
            ball_pos=(float(origin[0]), float(origin[1])),
            holder=holder,
        )
    raise RuntimeError(
        f"no valid pass_practice spawn after {max_tries} tries; "
        f"pass_distance={distance} doesn't fit "
        f"{n_blue} blue + {n_red} red at min_clearance={clearance}"
    )


KICKOFF_SPOT_JITTER = 1.0  # 2026-11-24: the ball starts uniformly within 1 m of its spot
KICKOFF_NEAR_JITTER = 0.2  # the near player stands near_ball_dist +-20% from the ball...
KICKOFF_NEAR_ANGLE = np.pi / 3  # ...within 60 deg of straight behind it (its own side)
KICKOFF_SIDE_GAP = 0.5  # m: everyone else starts at least this far on their side of the ball line
GET_BACK_MARGIN = 0.5  # s: an upfield blue reaches its goal mouth at least this much before red


def _kickoff_spawn(rng, n_blue, n_red, length, lo, hi, clearance, possession_radius, options,
                   speeds, max_tries) -> Spawn:
    """A soccer kickoff layout (2026-11-24). The ball starts loose near one of three spots
    (``ball_spot_weights``: blue's quarter x = -L/4, the centre, red's quarter x = +L/4). One
    player of the team on the ball (red with probability ``red_ball_share``) stands about
    ``near_ball_dist`` from it, on its own side (red attacks west, so red's side of the ball is
    east). Every opponent is at least ``opponent_ball_dist`` from the ball, and the near player is
    nearer to it than anyone else. Everyone else starts on their own side of the ball's x: blues
    west (goal side), reds east.

    When red is on the ball, with probability ``upfield_share``, 1 to n_blue blues start upfield
    (east of the ball) instead, each of them able to reach the middle of its goal mouth at a free
    blue's speed ``GET_BACK_MARGIN`` s before red's near player could reach the ball and carry it
    there. That is never possible past a ball at blue's own quarter, so upfield starts use only
    the centre and red's quarter (their weights, renormalized); without either, no blue starts
    upfield."""
    blue_speed, red_speed, red_carry = speeds
    spots_x = np.array([-length / 4, 0.0, length / 4])
    weights = np.asarray(options["ball_spot_weights"], dtype=float)
    red_on = bool(rng.random() < float(options["red_ball_share"])) and n_red > 0
    n_up = 0
    if red_on and n_blue and rng.random() < float(options["upfield_share"]) and weights[1:].sum() > 0:
        n_up = int(rng.integers(1, n_blue + 1))
        weights = np.array([0.0, weights[1], weights[2]])
    spot = int(rng.choice(3, p=weights / weights.sum()))
    near = int(rng.integers(n_red if red_on else n_blue))  # which player of that team
    near_dist = float(options["near_ball_dist"])
    far = float(options["opponent_ball_dist"])
    goal = np.array([-length / 2, 0.0])  # the middle of blue's goal mouth
    start_type = (START_KICKOFF_BLUE if not red_on
                  else START_KICKOFF_RED_UPFIELD if n_up else START_KICKOFF_RED)

    def side(n, east, ball_x):
        """n points on one side of the ball line, inside the walls (east: x > ball_x)."""
        x_lo, x_hi = ((ball_x + KICKOFF_SIDE_GAP, hi[0]) if east
                      else (lo[0], ball_x - KICKOFF_SIDE_GAP))
        return np.stack([rng.uniform(x_lo, x_hi, size=n), rng.uniform(lo[1], hi[1], size=n)],
                        axis=-1).reshape(n, 2)

    for _ in range(max_tries):
        r = KICKOFF_SPOT_JITTER * np.sqrt(rng.random())
        a = rng.uniform(0.0, 2.0 * np.pi)
        ball = np.array([spots_x[spot], 0.0]) + r * np.array([np.cos(a), np.sin(a)])
        d = near_dist * rng.uniform(1 - KICKOFF_NEAR_JITTER, 1 + KICKOFF_NEAR_JITTER)
        a = (0.0 if red_on else np.pi) + rng.uniform(-KICKOFF_NEAR_ANGLE, KICKOFF_NEAR_ANGLE)
        near_pos = ball + d * np.array([np.cos(a), np.sin(a)])
        if red_on:
            red = side(n_red, True, ball[0])
            red[near] = near_pos
            blue = np.concatenate([side(n_up, True, ball[0]), side(n_blue - n_up, False, ball[0])])
            opponents = blue
        else:
            blue = side(n_blue, False, ball[0])
            blue[near] = near_pos
            red = side(n_red, True, ball[0])
            opponents = red
        players = np.concatenate([blue, red])
        if np.any(ball < lo) or np.any(ball > hi) or np.any(players < lo) or np.any(players > hi):
            continue  # outside the walls
        if len(players) > 1:
            gaps = np.linalg.norm(players[:, None, :] - players[None, :, :], axis=-1)
            if gaps[np.triu_indices(len(players), k=1)].min() < clearance:
                continue
        to_ball = np.linalg.norm(players - ball, axis=-1)
        near_i = (n_blue + near) if red_on else near
        if np.delete(to_ball, near_i).min(initial=np.inf) <= to_ball[near_i]:
            continue  # the near player must be the nearest
        if len(opponents) and np.linalg.norm(opponents - ball, axis=-1).min() < far:
            continue
        if to_ball.min() <= possession_radius:
            continue  # the ball starts loose
        if n_up:
            red_time = (np.linalg.norm(near_pos - ball) / red_speed
                        + np.linalg.norm(ball - goal) / red_carry)
            blue_times = np.linalg.norm(blue[:n_up] - goal, axis=-1) / blue_speed
            if blue_times.max() > red_time - GET_BACK_MARGIN:
                continue  # an upfield blue couldn't get back in time
        return Spawn(
            start_type=start_type,
            blue_pos=tuple((float(x), float(y)) for x, y in blue),
            red_pos=tuple((float(x), float(y)) for x, y in red),
            ball_pos=(float(ball[0]), float(ball[1])),
            holder=None,
        )
    raise RuntimeError(f"no valid {start_type} spawn after {max_tries} tries; the constraints are "
                       f"too tight for field length {length} with {n_blue} blue + {n_red} red")


### AI GENERATED (2026-12-08: the halfway-line formation)
def _formation_spawn(rng, n_blue, n_red, lo, hi, clearance, possession_radius, options,
                     max_tries) -> Spawn:
    """A real kickoff's layout (2026-12-08). Each team stands in a line across the field
    ``formation_distance`` from the halfway line on its own side (blues at x = -d, reds at
    x = +d), its players ``formation_spacing`` apart and centred on y = 0. The ball starts loose
    on the halfway line's centre spot moved ``formation_ball_offset`` toward one team (50/50),
    whose players are then nearer it: that team gets the head start, and names the start type.
    Every player and the ball then move uniformly up to ``formation_jitter`` in x and y; a draw
    is kept only if everyone is inside the walls and ``min_clearance`` apart, the ball is loose,
    and the favoured team is still strictly nearer the ball."""
    d = float(options["formation_distance"])
    spacing = float(options["formation_spacing"])
    offset = float(options["formation_ball_offset"])
    jitter = float(options["formation_jitter"])
    blue_on = bool(rng.random() < 0.5)
    start_type = START_FORMATION_BLUE if blue_on else START_FORMATION_RED

    def line(n, x):
        ys = (np.arange(n) - (n - 1) / 2.0) * spacing
        return np.stack([np.full(n, x), ys], axis=-1).reshape(n, 2)

    blue0, red0 = line(n_blue, -d), line(n_red, d)
    ball0 = np.array([-offset if blue_on else offset, 0.0])
    for _ in range(max_tries):
        blue = blue0 + rng.uniform(-jitter, jitter, size=blue0.shape)
        red = red0 + rng.uniform(-jitter, jitter, size=red0.shape)
        ball = ball0 + rng.uniform(-jitter, jitter, size=2)
        players = np.concatenate([blue, red])
        if np.any(ball < lo) or np.any(ball > hi) or np.any(players < lo) or np.any(players > hi):
            continue  # outside the walls
        if len(players) > 1:
            gaps = np.linalg.norm(players[:, None, :] - players[None, :, :], axis=-1)
            if gaps[np.triu_indices(len(players), k=1)].min() < clearance:
                continue
        to_blue = np.linalg.norm(blue - ball, axis=-1).min(initial=np.inf)
        to_red = np.linalg.norm(red - ball, axis=-1).min(initial=np.inf)
        if min(to_blue, to_red) <= possession_radius:
            continue  # the ball starts loose
        if (to_blue >= to_red) if blue_on else (to_red >= to_blue):
            continue  # the favoured team must be nearer the ball
        return Spawn(
            start_type=start_type,
            blue_pos=tuple((float(x), float(y)) for x, y in blue),
            red_pos=tuple((float(x), float(y)) for x, y in red),
            ball_pos=(float(ball[0]), float(ball[1])),
            holder=None,
        )
    raise RuntimeError(f"no valid {start_type} spawn after {max_tries} tries; check the "
                       f"formation options for {n_blue} blue + {n_red} red")
### END AI GENERATED


def _ball_near(rng: np.random.Generator, blue: np.ndarray, radius: float) -> np.ndarray:
    """A point uniform in the disc of this radius around a random blue player."""
    center = blue[int(rng.integers(len(blue)))]
    # sqrt: uniform over the disc's area, not bunched at the centre
    r = radius * np.sqrt(rng.random())
    angle = rng.uniform(0.0, 2.0 * np.pi)
    return center + r * np.array([np.cos(angle), np.sin(angle)])
### END AI GENERATED


def _ok(
    start_type: str,
    blue: np.ndarray,
    red: np.ndarray,
    ball: np.ndarray,
    clearance: float,
    red_ball: float,
    possession_radius: float,
    options: dict[str, Any],
) -> bool:
    players = np.concatenate([blue, red])
    if len(players) > 1:
        d = np.linalg.norm(players[:, None, :] - players[None, :, :], axis=-1)
        if d[np.triu_indices(len(players), k=1)].min() < clearance:
            return False
    d_red = np.linalg.norm(red - ball, axis=-1)
    if d_red.size and d_red.min() < red_ball:
        return False
    d_blue = np.linalg.norm(blue - ball, axis=-1)
    if start_type == START_FREE_BALL:
        if d_blue.min() <= possession_radius:  # genuinely loose, not an instant pickup
            return False
        if options["require_blue_closer"] and d_red.size and not d_blue.min() < d_red.min():
            return False
    elif start_type == START_TARGET:
        if d_blue.min() < clearance:  # don't start on top of the target
            return False
    return True
