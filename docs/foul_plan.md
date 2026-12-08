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
  - 2026-12-05: Recorded the decisions (§9), measured teammate contacts (§1), added teammate
    fouls, and brought the rules in line with what was built (the carrier pushing harder is
    the one at fault, §3), the first run's results and who gains from a foul (§10), and
    the fix chosen from them (§10.2), and the second run's results (§10.3).
-->

# Foul plan: no more scrums

Status: **built** in three PRs (§7; decisions in §9). The first run
(`curriculum/soccer_self_play_fouls.toml`, §10) played better against the scripted red, but the
scrums didn't go away: fouls and contact went up as it trained, because being fouled paid
(§10.1). The second run has the fix (§10.2): half the fouls and contact, but its blues stopped
tackling and it lost to the scripted red far more often (§10.3). Soccer self-play only (PyBullet).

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

**Teammates** (the same games, measured afterwards): two teammates touch about 10% of the time in
self-play (each team), with contacts as short as the opposing ones (median 0.15 s). Contacts over
1 s: 0.17-0.18 a game per team (14-16% of games). Against the scripted red the blues touch 18-20%
of the time; the dribbling reds, who trail their own carrier, 41-59%.

| Games | Team | In contact, share of time | Median / 90th / 99th percentile (s) | Over 1 s per game | Games with one |
| --- | --- | --- | --- | --- | --- |
| `self_play` vs itself | blue | 10% | 0.15 / 0.74 / 1.62 | 0.17 | 14% |
| `self_play` vs itself | red | 11% | 0.16 / 0.75 / 1.86 | 0.18 | 16% |
| `self_play` vs the scripted red | blue | 20% | 0.23 / 1.12 / 2.43 | 0.76 | 35% |
| `two_v_two` vs the scripted red | blue | 18% | 0.21 / 1.11 / 2.24 | 0.47 | 29% |

So in self-play a 1 s rule calls about one opposing foul and 0.35 teammate fouls a game today.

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

1. **One of them holds the ball:** the other one fouled (your rule), unless the carrier pushed
   harder by `push_margin` or more. As first planned the carrier was never at fault, but then a
   carrier could drive into a defender who stands still and win a free kick for it; building
   it showed the steal roll often hands the ball over on the first touch, so the "carrier" is
   often the one doing the pushing. So the harder pusher is at fault here too, and only an even
   push goes against the player without the ball.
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

### 7a. Teammate fouls (added with the decisions)

`[shared.soccer] teammate_fouls`: two teammates in contact for `foul_time` foul too, "a slightly
less egregious own goal": the team concedes `rl.reward.teammate_foul_value` (0.2 goals, against
0.25 for fouling an opponent) to the other side, the harder pusher (or both, if even) pays
`foul_individual`, and the two are moved `foul_separation` apart. Nobody gets the ball: a free
kick to the opponents for two blues bumping would be out of all proportion.

## 8. Not in scope
- Yellow cards, sending players off, advantage, penalty kicks.
- Keep-away: red touching the carrier is already the end of the episode there.

## 9. Decisions (Austin Beinder, 2026-12-05)

1. **Cost:** a quarter goal to the other team, plus the individual charge to the pusher.
2. **Neither player has the ball:** the harder pusher; both when it's even.
3. **Restart:** the free kick ("more like real soccer").
4. **`foul_time`:** 1 s.
5. **The scripted red:** no fouls at all in a game against it, either way: the rules are for the
   self-play learners only. So `eval.csv`'s games against the scripted red stay comparable with
   the earlier stages, and §6's options are moot.
6. **Teammates** (Austin's addition): extended contact between teammates is a foul too, a
   slightly smaller one (§7a).
7. **The carrier:** a carrier who pushes harder by `push_margin` is the one at fault (§3 rule 1),
   kept after building showed carriers driving into defenders for free kicks.
8. **After the first run** (2026-12-06): option (b) of §10.1, free kicks only to give back a ball
   plus a charge to both players in the contact (§10.2). The fouling team is to be punished and
   the other team rewarded, but not so much that drawing fouls pays.

## 10. First run (seed 0, 2026-12-05)

`curriculum/soccer_self_play_fouls.toml`: 1M steps from `two_v_two`'s final actor and critic,
like the two runs of `docs/self_play_plan.md` §10. Each eval point is 50 stochastic games, so a
single point is good to about ±7 points; the table averages the last third (9 points, about
670k-1M steps).

| Run | vs the scripted red: win / loss / draw | vs the stage's start | Eval game length |
| --- | --- | --- | --- |
| `self_play` (shared, no fouls, 5% scripted) | 61% / 25% / 14% | 71% | 13.2 s |
| `self_play_frozen` (frozen, no fouls) | 69% / 29% / 2% | 69% | 9.4 s |
| `self_play_fouls` (shared, fouls, 15% scripted) | **76% / 22% / 3%** | 62% | 10.3 s |

(The starting actor: 68-72% / 26-28% / 2-4% against the scripted red.) The final stochastic eval
was 84% / 16% / 0%, 68% against the start; the deterministic one 60% / 40% / 0%.

Fouls in the training games against itself (both teams, per game; a game is 9-11 s):

| Iterations | Between opponents | Per minute | Between teammates | Per minute | Offsetting | Blue-red contact share |
| --- | --- | --- | --- | --- | --- | --- |
| 1-97 | 0.68 | 4.4 | 0.81 | 5.2 | 0.03 | 19% |
| 195-291 | 0.88 | 5.5 | 0.62 | 3.9 | 0.04 | 24% |
| 389-485 | 1.10 | 6.0 | 0.78 | 4.2 | 0.06 | 33% |

What this says:

- **Against the scripted red it's the best self-play run yet**, and draws stayed low (the shared
  run's rose to 14% as its games got longer). But it also had three times the scripted games
  (decision in `docs/self_play_plan.md` §10), and the run that would have separated the two
  (`soccer_self_play_scripted15.toml`) was stopped for this one. So the gain can't be put down
  to the fouls yet.
- **The fouls didn't break up the scrums.** Fouls between opponents rose by half per minute and
  blue-red contact went from 19% to 33% of steps; only teammate fouls fell (5.2 to 4.2 a
  minute). The actors see their contact clocks (`rl.contact_obs`), so it isn't that they can't
  tell.
- **A likely reason: being fouled pays.** Most long contacts have no carrier in them (§1), and
  every one-player foul between opponents is a free kick: the fouled player's team gains a
  quarter goal *and* the ball with 2 m of room. Standing in the way and getting pushed is then
  a good move, and both teams are the same policy, so they learn to do both. The fouler's
  charge (0.25 + 0.25) is small next to possession.
- **Against its start it gained less** (62% against 69-71%), but these head-to-head games call
  fouls and the others' don't, so the numbers don't compare directly.

### 10.1 Who gains from a foul (2026-12-06)

1000 games of the final actor against itself (stochastic, half the starts mirrored, fouls on):
656 one-player fouls between opponents (0.66 a game), 30 offsetting, 445 between teammates.
Each opponent foul's worth to the fouled player's team is measured by who scores the next goal
(+1 if it does, -1 if the fouler's team does, 0 for none): after the foul, against what the same
situation (who had the ball, which third it was in) is usually worth when the contact began,
from every step of the 1000 games.

| Ball when the contact began | Fouls | Fouled team scores next | Next-goal worth to it: after the foul | Usual | Gain |
| --- | --- | --- | --- | --- | --- |
| loose | 428 (65%) | 62% | +0.26 | -0.12 | **+0.38** |
| the fouler's team | 137 (21%) | 59% | +0.20 | -0.14 | **+0.35** |
| the fouled player's team | 91 (14%) | 65% | +0.34 | +0.18 | +0.16 |
| all | 656 | 62% | +0.26 | -0.08 | **+0.34** |

By where it happened, with the ball loose or the fouler's: 40% of all fouls are in the
**fouler's attacking third** (the fouled team's worth goes from -0.44 to +0.02), 31% in the
middle (+0.29), 15% in the fouler's own third (+0.34; the fouled team then scores within 3 s
73% of the time).

So:

- **Fouling doesn't pay.** The fouling team loses about a third of a goal of position from the
  free kick on top of the quarter goal it pays, and the fouler another quarter. The one case
  where a foul could pay, stopping a carrier near your own goal (a "professional foul"), is 11
  fouls of 656, and even there the position saved (0.14) is less than the quarter goal.
- **Being fouled pays a lot:** about 0.6 of a goal to the fouled team (0.25 + 0.34), most of it
  from the free kick handing over a ball nobody had (65% of fouls start with it loose). The
  commonest foul is an attacker pushing a defender near the defender's goal: the defender who
  holds still is never the harder pusher, so standing in the way of a scrum and getting pushed
  is a good move. Both teams are the same actor, so it learns to stand in the way and to push,
  and contact goes up (19% to 33% of steps).

The fouler is punished and the other team rewarded, as intended; the trouble is the size of the
reward to the team that draws the foul, mostly the free kick's possession. Options:

- **(a)** A free kick only when the fouled player's team had the ball when the contact began (the
  foul took it away, so give it back); otherwise separate the two, as for offsetting fouls. The
  fouled team still gets the quarter goal, but a loose-ball scrum no longer hands it the ball.
- **(b)** (a), plus a small individual charge to *both* players in a contact that reaches
  `foul_time` (the fouler still pays more), so lingering in contact costs the player leaned on
  too.
- **(c)** A bigger `foul_individual`: makes pushing cost more, but doesn't touch the reward for
  drawing the foul, which is the part that grew the contact.

### 10.2 The fix (option (b), 2026-12-06)

- **`[shared.soccer] free_kicks = "possession"`** (default `"always"`, the first run's rule): a
  one-player foul between opponents is a free kick only if the fouled player's team had the ball
  when the contact began (the push took it, so it goes back), or the player at fault holds the ball
  (a carrier charging a defender loses it, as before; without this a carrier could buy a metre of
  room for the price of a foul). Every other foul moves the two `foul_separation` apart, like
  offsetting fouls, and the ball stays where it is. Of the first run's fouls, about 85% (the loose-
  ball and fouler's-ball ones, less the carriers') stop being free kicks.
- **`rl.reward.contact_individual = 0.25`** (default 0): both players of a called foul's contact pay
  a quarter goal on their own rows, at fault or not; the one at fault still pays
  `foul_individual` on top. So the player leaned on gains nothing by lingering (its team's
  quarter goal is matched by its own charge) while the pusher pays 0.5 and its team 0.25. It
  applies to teammate and offsetting fouls too: every contact that reaches 1 s costs both.
- Same stage otherwise (`curriculum/soccer_self_play_fouls.toml`, same warm start, 1M steps). The
  first run is kept in `runs/curriculum_soccer_self_play_fouls_pybullet_seed0_v1/`.

### 10.3 Second run: fewer scrums, but the blues stopped tackling (2026-12-06)

The same stage with §10.2's rules, seed 0, 1M steps (`runs/curriculum_soccer_self_play_fouls_pybullet_seed0/`).
Last third of each run (iterations 340-488: 9 evals of 50 games each; training rows for fouls and contact):

| Run | vs scripted red W / L | vs start W / L | vs lag W | Opponent fouls / min | Teammate fouls / min | Blue-red contact (training) | Contact, head-to-head |
| --- | --- | --- | --- | --- | --- | --- | --- |
| self_play, shared, no fouls | 0.61 / 0.25 | 0.71 / 0.29 | 0.49 | - | - | - | - |
| frozen opponents, no fouls | 0.69 / 0.29 | 0.69 / 0.30 | 0.53 | - | - | - | - |
| fouls, first run (§10) | **0.76 / 0.22** | 0.62 / 0.38 | 0.50 | 6.0 | 4.2 | 32% | 15% |
| fouls, second run | 0.53 / 0.46 | 0.48 / 0.51 | 0.46 | **2.8** | **2.3** | **17%** | **10%** |

All runs start at 68-72% wins against the scripted red (the same two_v_two actor). The rules worked
as meant: opponent fouls fell to about half and stayed there (2.2 a minute in the first quarter, 1.3,
2.4, 2.8 in the last), teammate fouls fell from 6.3 to 2.1 a minute, and contact stopped growing.
But the team got worse: against the scripted red it slid to 42-52% wins by about 300k steps and
recovered only to 52-62%, and it never beat its own starting actor (48% at the end).

Why: 150 games of each final actor against the scripted (dribbling) red, normal starts:

| Actor | W / L | Steps red holds the ball | Blue steals a game | While red holds: nearest blue (median) | ... within 0.7 m |
| --- | --- | --- | --- | --- | --- |
| two_v_two (the start) | 0.75 / 0.24 | 30% | 4.1 | 0.64 m | 54% |
| fouls, first run | 0.77 / 0.21 | 30% | 4.1 | 0.59 m | 60% |
| frozen opponents | 0.79 / 0.19 | 36% | 4.1 | 0.51 m | 67% |
| fouls, second run | 0.58 / 0.39 | 38% | **2.5** | **1.00 m** | **39%** |

The second run's blues stand a metre off the red carrier and win the ball back about half as often
as every other actor. The scripted red never fouls, so nothing in these games costs a contact: the
blues have learned in self-play to stay out of contact with a carrier. That is what
`contact_individual` pays for. A tackle is a contact with the carrier, and if it lasts a second the
tackler pays the quarter goal even when it isn't at fault. `free_kicks = "possession"` doesn't make
tackling riskier: a tackler who takes the ball and is then pushed off it for a second gets no free
kick under either rule, and one who keeps pushing the carrier it robbed gives the ball back under
both.

Next (not yet run): option (a) alone, `free_kicks = "possession"` with `contact_individual = 0`,
which keeps drawing a foul from paying a free kick on a loose ball but doesn't charge a tackle; or
a smaller charge (0.1).
