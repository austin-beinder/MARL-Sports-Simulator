<!--
AI CITATION
Tool:    Claude Code (Claude Opus 5.5)
Date:    2026-12-05
Author:  Austin Beinder
Usage:
  - 2026-12-05: Drafted this plan for soccer fouls (sustained contact with an opponent):
    measured how long opposing players stay in contact today, and designed the rule, its
    reward, the restart and the PR breakdown. The idea (a foul for too long in contact,
    charged to the player doing the pushing, worth a fraction of a goal to the other team) is
    the student's; the decisions in §9 are left to the student.
-->

# Foul plan: no more scrums

Status: **draft**, waiting on the decisions in §9. Soccer only (PyBullet).

## 0. Summary

- **The problem:** in 2v2 the four players spend much of the game pressed together. In the
  final self-play actor's games against itself, some blue is touching some red 34% of the time;
  against the scripted dribbling red, 56% (§1).
- **The rule:** a blue and a red who stay in contact longer than `foul_time` (1 s) commit a
  **foul**. The env calls it, like a goal: it decides who fouled, reports a `foul` event and
  restarts play. The RL side pays for it, as the ICD already splits the work.
- **Who is at fault:** if one of the two has the ball, the other one (your suggestion: the
  player without the ball). If neither has it, the one doing the pushing: whoever was moving
  harder toward the other during the contact. If they pushed about equally, both are charged
  (offsetting fouls). This second case matters most: about 90% of the long contacts in
  self-play are between two players without the ball (§1).
- **What it costs:** a quarter of a goal to the other team (`foul_value = 0.25`, zero-sum like
  a goal), plus a small extra charge to the fouler alone, so the player who pushed carries
  most of the blame (§4.2). The game goes on; win / loss / draw still count goals only.
- **The restart:** a free kick. The fouled player gets the ball where they stand, and every
  opponent within 2 m is moved out to 2 m. That ends the scrum outright. Without a restart the
  scrum would stay where it is and be called again a second later.
- **The players must be able to see the clock:** an observation option adds each opponent's
  contact time with you, so the actor can learn "let go before 1 s" (§4.3). Without it the
  rule is invisible to a memoryless policy.
- **Order:** env rule → reward, observation and mirror → a curriculum stage. Three PRs (§7).

## 1. What happens now (measured, 2026-12-05)

100 stochastic 2v2 games each, final actors, half-mirrored starts for the self-play games. A
contact is a blue-red pair touching on consecutive physics ticks (a dropout of up to 25 ms
doesn't end it).

| Games | Opposing contact, share of time | Median / 90th / 99th percentile contact (s) | Long contacts with the ball carrier in the pair | Contacts over 0.5 s / 1 s / 2 s per game | Games with a contact over 1 s |
| --- | --- | --- | --- | --- | --- |
| `self_play` final vs itself | 34% | 0.15 / 0.76 / 1.93 | 9% | 2.4 / 1.0 / 0.1 | 35% |
| `self_play` final vs the scripted dribbling red | 56% | 0.33 / 1.67 / 3.43 | 33% | 6.3 / 3.7 / 0.8 | 59% |
| `two_v_two` final vs the scripted dribbling red | 44% | 0.35 / 1.86 / 4.24 | 27% | 3.8 / 2.1 / 0.8 | 58% |

What this says:

- **A tackle is short.** The steal roll happens on the first tick of a contact
  (`Ball.check_held_contacts`; a second roll needs the two to separate and touch again). So
  any contact past a fraction of a second can't win the ball; it only blocks and pushes.
  Typical contacts are 0.15-0.35 s.
- **`foul_time = 1 s`** leaves the ordinary contacts alone (about 90% of them in self-play) and
  catches the sustained pushing: about one foul a game in self-play today, two to four against
  the scripted red.
- **Most long contacts don't involve the ball.** In self-play only 9% have the carrier in the
  pair. They're blocking and marking: a red leaning on a blue defender, two players pressed
  together beside the ball. So the rule needs a way to name the pusher when nobody has the
  ball (§3).

(Script: a hook on `SoccerEnv._update_rules`, run from the scratchpad; the plan's PR 1 adds the
contact timers that make it part of the env.)

## 2. What counts as a contact

- **Per pair.** The env keeps a timer for each (blue i, red j) pair. It reads the same contact
  lists the steal rule uses (`Entity.collided_entities`, refreshed every physics tick by
  `sync_from_pybullet`).
- **Grace:** a contact that drops out for up to `foul_grace` (0.1 s) and comes back is the same
  contact. Two round bodies pushing each other flicker in and out of contact in pybullet, and
  without a grace breaking contact for a single tick would reset the clock.
- **Teammates don't count.** Only blue-red pairs. (The scripted dribble reds clump behind their
  own carrier; that is not a foul. Teammate spacing is a separate problem: §8.)
- **Walls and the ball don't count.**
- **The timers are part of the state.** `s` gets `contact_time`, an `n_blue × n_red` matrix in
  seconds (0 for a pair not touching), so the RL side can observe it (§4.3) and tests can set
  it.

## 3. Who is at fault

At the tick a pair's contact passes `foul_time`:

1. **One of them holds the ball:** the other one fouled (your rule). The carrier is never at
   fault: it can't win the ball by being touched, and the defender has already had its roll.
2. **Neither holds it:** compare how hard each pushed. Each player's *approach speed* is its
   own velocity along the line toward the other (`v_i · (p_j - p_i) / |p_j - p_i|`), averaged
   over the contact. The one with the larger average approach fouled. A player standing still
   or backing away has approach ≤ 0, so a player leaned on is never blamed.
3. **Both pushed about equally** (approach speeds within `push_margin`, 0.2 m/s, of each other):
   **both** are charged, offsetting fouls. Neither team gets a free kick; the two players are
   moved apart instead (each 0.5 m back along the line between them). Each still pays the
   individual charge (§4.2), so pushing back isn't free.

One foul per pair per contact: the pair's timer restarts at 0 after a foul, and the restart (§5)
separates them anyway. If several pairs pass `foul_time` in the same tick, the longest contact
is called first and the restart may break up the rest.

## 4. RL side

### 4.1 The event (ICD §9, v0.4)

```python
{"type": "foul", "agent": ("blue", 1), "victim": ("red", 0),
 "carrier": "victim" | None,   # whether the victim held the ball (rule 1)
 "offsetting": False,          # rule 3: both charged, "victim" was charged too
 "contact_time": 1.0}
```

An offsetting foul is reported as one event with `offsetting: True` (both players named). The
mirror swaps `agent` and `victim` like the other events and transposes `contact_time`.

### 4.2 The reward

- **Team part (the quarter point):** the `goal` base reward also reads `foul` events and pays
  `∓ foul_value / (1 - γ)` per foul (`rl.reward.foul_value`, default 0.25), minus for blue's
  fouls, plus for red's. It's zero-sum, like a goal: red's view through the mirror gets the
  opposite. An offsetting foul is worth 0 to both teams.
- **Individual part (the pusher pays):** `rl.reward.foul_individual` (default 0.25, in the
  same units) is charged to the fouler's own row only, both players in an offsetting foul. The
  buffer gets per-agent extra rewards `[T, A]`, added to the team reward before GAE. They're
  all zero unless this term is on, so other runs stay bit-identical. The critic stays the team
  value; the fouler's advantage carries the extra minus. This is how the player who pushed
  learns the push was its own, not its teammate's. (The team part alone spreads the blame
  over the whole team, and MAPPO is slow to work out which player caused it.)
- **What a foul costs blue, in the learner's units:** a goal is ±1. A blue foul costs the team
  0.25 and the fouler another 0.25, and hands red the ball. A tackle that might steal the ball
  is worth more than that only if it stays short.
- **Logs:** `fouls_for_mean` (blue's fouls per episode), `fouls_against_mean` (red's),
  `offsetting_fouls_mean`, and `contact_share` (share of steps with any blue-red contact) in
  `train.csv` and `eval.csv`. `contact_share` is the number to watch: the goal is fewer
  scrums, not just fewer fouls.

### 4.3 The observation (`rl.contact_obs`, needed with fouls on)

- `o_i` gets one column per opponent slot: that opponent's contact time with you, over
  `foul_time` (0 = not touching, 1 = a foul). The critic's state gets the whole `n_blue ×
  n_red` matrix the same way.
- Without it the policy has no way to tell 0.2 s of contact from 0.9 s: the actor is a
  memoryless MLP, and the rule depends on how long the contact has lasted.
- Warm starts add the columns like new players' (`checkpoint.warm_start`, zero or random by
  `new_player_init`), so the `self_play` actor carries over.
- The mirror transposes the matrix, so red sees its own contacts in the same slots.

## 5. The restart

`[shared.soccer] foul_restart`:

- `"free_kick"` (recommended): the victim takes the ball where it stands (`Ball` gives it
  possession, `contested` cleared). Every player of the fouling team within
  `free_kick_distance` (2 m) of the victim is moved straight away from it to 2 m, kept inside
  the walls. The clock keeps running. The holder change is reported as a `possession_change`
  as usual. If the victim's teammate already had the ball, the ball moves to the victim: the
  free kick is taken where the foul happened.
- `"none"`: only the event and the reward. The pair's timer restarts, so a scrum that holds
  gets called again every `foul_time`.

Offsetting fouls only separate the two players (§3).

A free kick is a jump in the state, like a reset but without ending the episode. PPO copes:
the critic sees the new state. A free kick near a goal hands the fouled team a good chance;
that's what makes fouling there costly, as in real football.

## 6. The scripted red

The scripted reds don't know the rule. Left alone, the chasing reds would foul constantly
(3.7 contacts over 1 s per game against them today) and hand blue free kicks it didn't earn.
Options:

- **(a) recommended:** the scripted red **lets go**. A scripted red in contact with a blue for
  more than half of `foul_time` steers straight away from that blue for 0.3 s, then resumes.
  It still tackles (the first touch's roll), just doesn't lean. This changes the scripted red,
  so its numbers with fouls on aren't comparable to earlier stages (they aren't anyway, once
  blue's fouls are called).
- (b) the rule applies to the scripted red as it is: blue learns to draw fouls from it, which
  says nothing about self-play.
- (c) only learned players can foul: simplest, but a blue leaning on a scripted red is never
  blamed.

## 7. Work breakdown (one PR each)

1. **Env: the foul rule** (`pybulletGame/soccer_env.py`, `marl/envs/pybullet_soccer_env.py`,
   `marl/common/config.py`, `docs/ICD.md` v0.4):
   - contact timers, the fault rule, `foul` events, `s["contact_time"]`, the free kick, the
     scripted red letting go;
   - `[shared.soccer]` `fouls = false`, `foul_time = 1.0`, `foul_grace = 0.1`,
     `push_margin = 0.2`, `foul_restart = "free_kick"`, `free_kick_distance = 2.0`.
   - Tests: `pybulletGame` unit tests that set up a carrier pinned by a defender, two players
     pushing, one leaning and one standing; the conformance tests. Silver: `IDENTICAL`
     (off by default).
2. **RL: reward, observation, mirror** (`marl/rl/reward.py`, `obs.py`, `state.py`,
   `self_play.py`, `buffer.py`, `rollout.py`): `foul_value` in the `goal` base,
   `foul_individual` with per-agent rewards, `rl.contact_obs`, the mirror of `foul` events and
   the matrix, the CSV columns. New silver case `configs/soccer_2v2_fouls.toml` (self-play 2v2,
   `foul_time` short enough that the suite's 3 iterations see a foul). Every other case
   `IDENTICAL`.
3. **Curriculum stage + figures:** a `self_play_fouls` stage after `self_play` in
   `curriculum/soccer_1v1.toml` (fouls on, `contact_obs` on, 1M steps), a fouls panel in the
   soccer figure (fouls per game and `contact_share`), AGENTS.md, results.

## 8. Not in scope

- **Teammates bunching.** Blues touching blues isn't a foul. If the blues still huddle once the
  scrums are gone, the pass stages' `receiver_spacing` term (a pay for blue pairs about
  `spacing_distance` apart) can be switched on in soccer as well.
- Yellow cards, sending players off, advantage, penalty kicks.
- Keep-away: red touching the carrier is already the end of the episode there.

## 9. Decisions needed

1. **What a foul costs:** a quarter goal to the other team plus a quarter to the pusher
   (recommended, §4.2), the team part only, or a full goal that ends the game (your first
   idea; with about one foul a game in self-play today, early training would be mostly
   "goals" from fouls).
2. **Neither player has the ball:** the pusher by approach speed, both charged when it's even
   (recommended, §3), or never a foul without the ball involved (simpler, but it leaves ~90%
   of today's long contacts alone).
3. **The restart:** a free kick (recommended, §5) or none.
4. **`foul_time`:** 1 s (recommended, §1), or start at 2 s and tighten to 1 s over the stage.
5. **The scripted red:** lets go (recommended, §6), plays on and gets called, or never called.
