<!--
AI CITATION
Tool:    Claude Code (Claude Opus 5.5)
Date:    2026-12-05
Author:  Austin Beinder
Usage:
  - 2026-12-05: Drafted this plan for a self-play curriculum stage (red as a learned policy):
    literature review, the mirrored-perspective design, the opponent pool, the PR breakdown.
    The two variants (red = past blue snapshot; all players learning at once) are the
    student's ideas; the decisions in §9 are left to the student.
  - 2026-12-05: Brought §4 in line with what was built (the pool is in memory only, the
    eval and train.csv columns), recorded the decisions in §9, and wrote up the first runs
    in §10; the halfway-line formation as the training starts (§10.1); the formation-only
    run and the changes after it (§10.2).
-->

# Self-play stage plan: red as a learned policy

Status: **built** in five PRs (§7), decisions in §9, first results in §10. Soccer only (keep-away is not symmetric: see §8).

## 0. Summary

- **Your two ideas are the two standard ends of one dial.** "Red is an old copy of blue" is
  *fictitious / population self-play*. "Everyone learns at once" is *naive (latest-vs-latest)
  self-play*. Most published systems mix them: red is the **current** policy most of the time,
  and an **older snapshot** the rest of the time (OpenAI Five used 80% current / 20% past).
  Playing only the current policy tends to go round in circles (strategy A beats B, C beats A, B
  beats C). Playing only frozen snapshots wastes half the game's experience.
- **One mechanism covers both ideas.** Build (1) a *mirror* that shows red the game from its own
  side, so the same network can drive either team, and (2) an *opponent pool* of frozen actor
  snapshots. Then `latest_share = 0` is idea 1, and `latest_share = 1` with red's data in the
  buffer is idea 2. The recommended default is in between (§4.4).
- **On the coordinate worry:** blue's inputs are correct today *for blue* (§2). But a red player
  fed the same network on the raw state would think it was blue attacking east. That is exactly
  backwards. The mirror (§3) is what makes red's input mean the same thing as blue's.
- **Recommended order:** env accepts red actions → mirror → frozen-opponent pool (idea 1) → red
  also learns (idea 2) → curriculum stage. Five small PRs (§7).

## 1. What the literature does

| Work | Opponent scheme | What we take from it |
| --- | --- | --- |
| Heinrich, Lanctot & Silver 2015 (*Fictitious Self-Play in Extensive-Form Games*, ICML); Heinrich & Silver 2016 (NFSP) | Best-respond to the **average** of all past policies | The theory: in a two-player zero-sum game, playing the average of past selves converges. Playing the latest self has no such guarantee |
| Bansal et al. 2018 (*Emergent Complexity via Multi-Agent Competition*, ICLR, arXiv 1710.03748) | Both sides train with PPO. Each rollout's opponent is **sampled from old versions** (the δ parameter: 1 = latest only, 0 = uniform over all history) | Latest-only was worse. Sampling old opponents was more stable and gave more robust policies. Reported best δ: about 0.5 for the humanoids, 0 for the ants (that figure is from a secondary summary, so check the paper's tables before quoting it) |
| Baker et al. 2020 (*Emergent Tool Use from Multi-Agent Autocurricula*, ICLR) | Hide-and-seek. **Both teams learn at the same time**, with PPO and a centralized value function | Close to our setup (PPO, team rewards, central critic). Latest-vs-latest can work, but with a very large batch |
| Berner et al. 2019 (*Dota 2 with Large Scale Deep RL*, OpenAI Five, arXiv 1912.06680) | **80% of games vs the current self, 20% vs past versions**, past versions weighted by how often they still win | The standard "mostly latest, some past" mix, and the 80/20 default |
| Vinyals et al. 2019 (*AlphaStar*, Nature) | A **league**: main agents, exploiters, prioritized fictitious self-play (PFSP: face past opponents you lose to more often) | The full-scale version. Too much for a course project, but PFSP weighting is a cheap add-on later |
| Lanctot et al. 2017 (*A Unified Game-Theoretic Approach to MARL*, PSRO, NeurIPS); Balduzzi et al. 2019 (*Open-ended Learning in Symmetric Zero-sum Games*, ICML) | Populations and meta-strategies | Why pools help: these games are often **non-transitive** (they have cycles), so a single opponent can be beaten by a policy that is not actually better |
| Liu et al. 2019 (*Emergent Coordination Through Competition*, ICLR); Liu et al. 2022 (*From Motor Control to Team Play in Simulated Humanoid Football*, Science Robotics) | 2v2 MuJoCo soccer. A **population** of agents trained against each other (population-based training), with shaping rewards that are annealed away | Soccer-specific. Shaping helps early, but the win/loss reward has to carry the competitive phase |
| Haarnoja et al. 2024 (*Learning Agile Soccer Skills for a Bipedal Robot with Deep RL*, Science Robotics, arXiv 2304.13653) | Skills trained alone first, then 1v1 self-play against earlier versions of the agent | Same shape as our curriculum: skills stages, then self-play last. (Check §Methods for the exact snapshot rule before citing it in the report.) |
| Kurach et al. 2020 (*Google Research Football*, AAAI); Lin et al. 2023 (*TiZero*, AAMAS, arXiv 2302.07515) | 11v11 football. TiZero: a **curriculum, then self-play with a managed opponent pool** to handle non-transitivity | The closest "curriculum + self-play" recipe for team football |
| Hernandez et al. 2019 (*A Generalized Framework for Self-Play Training*, IEEE CoG) | Compares δ-uniform and other opponent samplers | Useful framing for the report's methods section |

**What most of them agree on:**

1. Don't play only the newest self. Keep a pool of past selves and sample from it, either
   uniform over the recent part of the history (Bansal's δ) or 80/20 latest/past (OpenAI Five).
2. In a symmetric game, **share the parameters across both sides** and make the inputs
   side-agnostic. This doubles the experience per simulated step.
3. **Self-play win rate is not a progress measure.** Against yourself it sits near 50% by
   construction. Measure against fixed anchors: scripted opponents, frozen checkpoints, or Elo
   / TrueSkill over a fixed set.
4. Learn skills before self-play. Two random policies playing each other learn very slowly.
   That's what our curriculum already does.

## 2. What blue sees today, and whether it's "wrong"

From `marl/rl/obs.py` and `marl/rl/state.py`:

- `o_i` is a **mixed frame**. The self block is in **world** coordinates (absolute position over
  half the field, velocity). Teammates, reds and the ball are relative to the agent. The soccer
  `goals` block gives the attacking goal (east, `+Lx/2`) and the defending goal (west), both
  relative to the agent.
- The critic's state is in world coordinates: blues first, then reds, then the ball.
- `pbrs_ball_to_goal` pays for moving the ball toward `x = +Lx/2`.

For blue this is **consistent**: blue always attacks east, so absolute `x` and the goals block
agree. "Run to the other side" isn't a frame bug. It is what the goal reward and
`pbrs_ball_to_goal` ask for, against a red that only dribbles straight in.

The problem only appears once red uses the same network. Fed the raw state, a red player would:

- read its own team as the `reds` block and the opponents as `teammates`;
- see a goals block that says "attack east", which is **its own goal**;
- send move and kick vectors in the world frame, when it should be acting from its own side.

So red must see a **transformed** game in which it is "blue attacking east". That is §3.

## 3. The mirror (team-swap transform)

One function turns the game into red's view. Applied twice, it gives back the original:

```
mirror(s):   swap the "blue" and "red" lists (ids keep their order within a team),
             negate every position and velocity (x, y) -> (-x, -y), the ball's too.
mirror(a):   negate move and kick_vec (red's action in its own frame -> world frame).
mirror(info): swap team labels in every event (kick agent, possession_change from/to, goal
             team and scorer) and swap the per-team lists (kick_applied).
```

- **Rotate by 180°** (negate x and y), rather than reflecting x only. A rotation keeps
  left and right the same way round, the way real teams swap ends at half-time. The field,
  goals, walls and physics are symmetric under both, so either would work. Rotation is the
  conventional choice. (§9 Q1)
- With the mirror, red's input is just `featurize(mirror(s))` through the unchanged `ObsBuilder`
  / `StateFlattener`. Red's action goes to the env as `mirror(actor_output)`. Red's reward is
  `reward_fn.parts(mirror(s), mirror(a), mirror(s'), ..., mirror(info))`. `goal` then pays red
  `-1` when blue scores, and `pbrs_ball_to_goal` pays red for moving the ball west. None of the
  obs, critic or reward code changes.
- **The mirror requires `n_blue == n_red`.** A shared network has one input layout, and red's
  `teammates` / `reds` blocks must be the same size as blue's.
- **Blue-only fields:** `s["ball"]["passer"]` and `calling` exist only for blues. The soccer
  stages don't use `passer_obs` or `call_enabled`, so self-play rejects them at config load for
  now. Mirroring them would need the env to track red's passer and calls too (a later PR).
- **Tests:** `mirror(mirror(x)) == x` for `s`, actions and info. On a point-symmetric scene, blue
  `i`'s `o_i` equals red `i`'s mirrored `o_i`. Red's `goal` reward is minus blue's.

## 4. Design

### 4.1 Env side: red takes actions (ICD v0.3)

- `shared.soccer.red_policy = "learned"` (alongside `"chase"` and `"dribble"`). `SoccerEnv.step`
  takes red commands and red kicks, exactly as it does blue's, and skips `red_policy()`.
- ICD §6 gets an optional `"red"` list, with the same per-player dict as `"blue"`. It is required
  when `red_policy = "learned"` and rejected otherwise. Kicks by red raise `kick` events with
  `"agent": ("red", j)`. `info["kick_applied"]` becomes per team (or a new `kick_applied_red`,
  which keeps blue-only consumers unchanged).
- **Remove the asymmetries.** A learned red moves under blue's speed rules (`max_speed`,
  `free_speed_factor`, `carry_speed_factor`), so the two sides really are equal. Config load
  rejects `red_max_speed` / `red_carry_speed_factor` values that don't match (§9 Q4). The
  physics and the steal roll (`Ball.contested`, 50/50) are already symmetric.
- **Starts:** the spawns and the kickoff layouts favour one side (blue holder, "red on the ball
  at blue's quarter"). Add `[shared.start] mirror_share`, the share of resets whose spawn is
  rotated 180° with the teams swapped. In self-play, 0.5 makes every layout equally likely from
  either side. Reset's `info` says whether it was mirrored, so start-type logging stays correct.
- MockEnv: nothing (soccer is PyBullet only). Conformance tests: red actions are accepted and
  applied, rejected without `"learned"`, and red kicks only while holding the ball.

### 4.2 RL side: one module, `marl/rl/self_play.py`

Following the team's preference for few modules, all of this lives in one file:

- the mirror functions (§3);
- `OpponentPool`: frozen actor snapshots (deep copies in memory, small at 64×64; as built,
  not written to disk: `train()` has no resume, and `checkpoints/iter_*.pt` already keep the
  same actors), plus `"scripted"`, which hands red back to the game's `dribble` policy for
  that episode;
- `OpponentPool.pick(rng)`, which returns `latest`, a snapshot, or `scripted`, following §4.4.

### 4.3 Rollout changes (`marl/rl/rollout.py`)

The opponent is chosen **per episode**. A 2048-step rollout spans several 300-step-max episodes,
so one rollout mixes opponents. Each step:

1. blue: `obs = featurize(s)` → `actor.act` (as today);
2. red: `obs_r = featurize(mirror(s))` → the episode's opponent actor (the current actor, or a
   snapshot) → `mirror(actions_r)`;
3. `env.step({"blue": ..., "red": ...})`;
4. the reward as today for blue. In shared mode (§4.4), also red's reward from the mirrored
   view.

A scripted opponent episode sends no `"red"` actions; that episode runs with
`red_policy = "dribble"` (a per-reset option, so the env needn't be rebuilt).

### 4.4 The two modes = your two ideas

`[rl.self_play]` config table (strict, like every other table):

| key | default | meaning |
| --- | --- | --- |
| `mode` | `"off"` | `"frozen"`: idea 1, red is always a frozen snapshot and only blue's rows train. `"shared"`: idea 2, when red is the latest self its rows go in the buffer too |
| `latest_share` | 0.8 | share of episodes against the current policy (OpenAI Five's 80/20). In `"frozen"` red's rows never train either way; set 0 for pure idea 1 |
| `scripted_share` | 0.05 | share against the scripted `dribble` red, so blue doesn't forget how to stop a straight dribble |
| `snapshot_every` | 10 | PPO iterations between snapshots added to the pool |
| `pool_size` | 50 | most snapshots kept (oldest dropped) |
| `pool_recent` | 0.5 | Bansal's δ: past opponents are drawn uniformly from the newest `pool_recent` fraction of the pool (1.0 = the whole pool) |

The pool starts with the warm-start actor (the previous stage's `final.pt`), so there's always
someone to play.

**On "every 100 iterations":** an iteration is `rollout_steps = 2048` control steps, so 100
iterations is about 205k steps. A 1M-step stage would make only ~5 snapshots. Every ~10
iterations (~20k steps, ~50 per 1M) gives the pool enough variety.

**Shared mode, buffer changes** (`marl/rl/buffer.py`, `ppo.py`):

- the buffer gets `n_blue + n_red` agent rows per step;
- `rewards` becomes `[T, A]` (blue's and red's rewards are no longer one team number);
- a `valid[T, A]` mask (like the existing `call_valid`) marks red rows from episodes where red
  was a snapshot or scripted. Their actions came from a different policy, so they are dropped
  from the loss. Blue rows are always valid;
- GAE runs per column. The critic is the same network, given each side's own (mirrored) input,
  so its value is "how well is *my* team doing";
- the minibatch divisibility check uses the number of valid rows, or `(n_blue + n_red)`.

Cost: the same env steps per iteration and up to twice the samples per update. Updates take a
little longer; the simulation cost doesn't change.

**Recommendation:** build `"frozen"` first (it's simpler, and it already answers "can blue beat its
old self?"), then `"shared"` with `latest_share = 0.8`, which most of the literature favours. Run
both from the same warm start and compare them in the report.

### 4.5 Evaluation (`eval.csv`)

Training win rate against the latest self drifts toward 50% and means nothing on its own. Eval
should report:

1. **vs the scripted dribble red** (the current `win_rate` / `loss_rate` / `draw_rate`, the
   absolute anchor that compares with the earlier stages);
2. **vs the stage's starting actor** (`win_rate_vs_start`): should rise above 50%;
3. **vs the snapshot from K iterations back** (`win_rate_vs_lag`, K = `eval_lag` = 50; the
   snapshot's iteration is `lag_iteration`): stays above 50% if training keeps improving rather
   than cycling.

As built, the head-to-head games (2 and 3) use half-mirrored starts, so two equal actors draw
level.

Optionally, later: Elo over the saved snapshots from a round-robin after training, a
`scripts/` tool rather than part of training.

`train.csv` adds the episode count and win / loss rates per opponent kind
(`ep_n_vs_<kind>`, `ep_win_rate_vs_<kind>`, `ep_loss_rate_vs_<kind>`) and, in shared mode,
`red_rows_trained`.

## 5. Curriculum integration

- The new stage is just a `train()` run with overrides, as the runner already supports. No new
  runner logic, except that the pool's seed is the stage's `init_from`, which `train()` already
  has.
- Proposed stage 5 in `curriculum/soccer_1v1.toml`, after `two_v_two`:

  ```toml
  [[stage]]
  name = "self_play"
  total_steps = 2_000_000
  [stage.overrides.shared]
  n_blue = 2
  n_red = 2
  [stage.overrides.shared.soccer]
  red_policy = "learned"
  [stage.overrides.shared.start]
  mirror_share = 0.5
  [stage.overrides.rl.self_play]
  mode = "shared"
  ```

  with `red_max_speed` / `red_carry_speed_factor` back to matching blue's. The `two_v_two`
  `[stage.train_start]` kickoff mix can stay. With `mirror_share = 0.5` its red-favouring
  layouts now favour blue half the time.
- The critic carries over from `two_v_two` (same scenario, same reward), as the runner already
  allows.
- Eval and `watch.py` need a red: `watch.py --red-from CHECKPOINT` (default: the same run's
  actor) shows self-play in the GUI.

## 6. Risks

- **Cycling / forgetting:** the pool and the scripted slice. Watch `win_rate_vs_lag` and the
  scripted-red win rate.
- **Collapse into passivity** (both sides defend, every game a draw): the soccer stages already
  slid toward passive play under a constant lr. Keep `lr_decay = "linear"` and watch
  `draw_rate`. If draws dominate, a small `pbrs_ball_to_goal` keeps pushing both sides forward
  (it's potential-based, so it doesn't change the optimal policy).
- **Shaping isn't zero-sum:** both teams get their own PBRS. Since PBRS doesn't change the
  optimal policy, that's fine, but the base `goal` reward must stay the dominant signal.
- **Bugs in the mirror** would quietly teach red nonsense. That's why §3's symmetry tests come
  before any training, plus one GUI sanity check: red playing the blue actor's mirror should
  attack west.

## 7. Work breakdown (one PR each)

1. **Env: learned red** (`pybulletGame/soccer_env.py`, `marl/envs/pybullet_env.py`,
   `pybullet_soccer_env.py`, `marl/common/config.py`, `marl/common/spawn.py`, `docs/ICD.md`
   v0.3): `red_policy = "learned"`, red actions and kicks, red kick events, speed-rule checks,
   `mirror_share`. Tests: conformance plus `pybulletGame` unit tests. Silver: should stay
   `IDENTICAL` (nothing on by default).
2. **Mirror** (`marl/rl/self_play.py`): the transform and its symmetry tests. Silver:
   `IDENTICAL`.
3. **Frozen opponents (idea 1)**: `OpponentPool`, the rollout changes, `[rl.self_play]` with
   `mode = "frozen"`, the eval columns. New silver case `configs/soccer_2v2_self_play.toml`
   (a short config copied from the stage), checked to reach a pool opponent within the suite's 3
   iterations (`snapshot_every = 1`).
4. **Shared learning (idea 2)**: the `[T, A]` buffer, the valid mask, red rows, per-column GAE.
   A second silver case, or the same config with `mode = "shared"`. Blue-only runs must stay
   `IDENTICAL`.
5. **Curriculum stage + docs**: the `self_play` stage, `watch.py --red-from`, AGENTS.md, and the
   soccer figure's extra panels.

## 8. Not in scope

- **Keep-away self-play.** The roles differ (holders vs chasers), so it would need **two
  networks** (asymmetric self-play), or a role flag in the input. The pool code would carry
  over; the mirror wouldn't.
- Uneven teams (`n_blue != n_red`) in shared mode.
- A full league or PSRO, and exploiters.

## 9. Decisions (Austin Beinder, 2026-12-05)

1. **Mirror:** 180° rotation.
2. **Parameter sharing between teams:** one network for both sides ("they can all get better").
3. **Opponent mix defaults:** 80% latest / 15% pool / 5% scripted, a snapshot every 10
   iterations; re-evaluate if they don't work well.
4. **Speeds:** a learned red follows blue's speed rules outright ("it should be playing a player
   *like* itself"); the `red_*` speed keys apply only to the scripted red.
5. **Runs:** the literature's mix of the two ideas (`shared`, 80/15/5), and idea 1 alone
   (`frozen`, no latest-self games) as the comparison, both from the same warm start
   (`two_v_two`'s final actor).

## 10. First results (seed 0, 2026-12-05)

Both runs start from `two_v_two`'s final actor and critic and train 1M steps (488 iterations),
2v2 with equal speeds, `lr_decay = "linear"`, the `two_v_two` kickoff mix for training starts plus
`mirror_share = 0.5`. Eval is every 20 iterations, 50 stochastic games per measure (one standard
error is about 7 points). One seed only.

| | `two_v_two` (scripted red) | `self_play` (shared, 80/15/5) | `self_play_frozen` (0/95/5) |
| --- | --- | --- | --- |
| Eval vs the scripted dribbling red, last-quarter mean W / L / D | 72 / 26 / 2% | 60 / 25 / 15% | 71 / 28 / 1% |
| Eval vs the stage's starting actor, last-quarter mean W / L | (50 / 50) | 72 / 28% | 69 / 31% |
| Eval vs the snapshot 50 iterations back, last-quarter mean W / L | | 49 / 51% | 52 / 48% |
| Training vs pool snapshots, 1st / 2nd half wins | | 52 / 62% | 52 / 58% |
| Training vs the scripted red, 1st / 2nd half wins | | 64 / 32% | 66 / 69% |
| Episode length, first / last 20 iterations | 18.6 / 11.4 s | 9.7 / 13.2 s | 8.6 / 9.3 s |

Final actors against each other afterwards (200 stochastic games each, half-mirrored starts, eval
seed 777; one standard error is about 3.5 points):

| Blue | Red | W / L / D |
| --- | --- | --- |
| shared | frozen | 59.5 / 40.5 / 0% |
| shared | `two_v_two` | 78.0 / 21.5 / 0.5% |
| frozen | `two_v_two` | 71.5 / 28.0 / 0.5% |

What this says:

- **Self-play works.** Both runs beat the actor they started from, about 70-78% of games by the
  end. Shared climbed from the start; frozen sat just under 50% for ~550k steps, then caught up.
- **Shared (the literature's mix) is the strongest.** It beats frozen 59.5% head to head, and
  `two_v_two` more often than frozen does. Red's rows train 78% of the time
  (`red_rows_trained`), so it learns from nearly twice the data per step.
- **No sign of cycling**, and none of steady progress per 50 iterations either: against the
  snapshot 50 iterations back both sit at about 50%, while the gap to the starting actor grows.
  The gains are small per step and add up.
- **The cost is the scripted red.** Shared got worse against the straight dribble: wins 72% ->
  60%, draws 2% -> 15%, and in its second half it lost more training games to the scripted red
  than it won (32% wins). Its games also got longer (9.7 -> 13.2 s): against itself it learned
  a more defensive game, which stalls rather than beats a red that just runs at goal. Frozen,
  whose opponents are all snapshots of strong attackers that stay fixed, kept its scripted
  record.
- **Still the weak spot:** kickoffs with red on the ball and blues upfield. Both runs win only
  15-35% of those in training.

Next things to try, cheapest first: raise `scripted_share` (0.05 -> 0.15) to keep the anchor in
the mix (now part of `curriculum/soccer_self_play_fouls.toml`, with the fouls of
`docs/foul_plan.md`); seeds 1-2 before trusting the 59.5% (it is one seed); and an Elo round-robin over the
saved `iter_*.pt` snapshots (§4.5) for a cleaner progress curve than 50-game evals.

### 10.1 Training starts: the halfway-line formation (2026-12-08)

From 2026-12-08 the self-play stages' training games (`soccer_1v1.toml`'s `self_play`, and the
frozen and fouls curricula) all start like a real kickoff instead of two_v_two's kickoff layouts:
each team lined up across the field 1 m from the halfway line on its own side, the ball loose
0.5 m from the centre spot toward one team (50/50), which gets the head start
(`[shared.start] formation_share = 1.0`, `marl/common/spawn.py` `_formation_spawn`). Decision by
Austin Beinder. eval.csv keeps the usual starts, so its numbers still compare with the runs above,
which trained from the kickoff layouts.

### 10.2 The formation-only run, and what changed after it (2026-12-10)

`soccer_1v1.toml` from scratch, seed 0, 2026-12-09: `two_v_two` passed its gate (50%, the lr
annealed over its first 200k steps) at 246k steps, 68-82% wins in eval. `self_play` then trained
1M steps from the formation alone. Training games, 50-iteration blocks:

| Iterations | Draws | Kicks per step | Commanded speed | Wins vs the scripted red |
| --- | --- | --- | --- | --- |
| 1-150 | 40-60% | ~0.10 | 0.91-0.96 | 60-100% |
| 251-400 | 85-92% | ~0.006 | 0.64-0.70 | 55-80% |
| 401-488 | 69-82% | 0.01-0.02 | 0.73-0.76 | 25-58% |

Eval against the scripted red fell from 74% wins to 50%; against its starting actor it never
clearly won, and the last eval was 22% wins, 74% losses. The two teams stopped kicking, slowed
down and ran most games to the time limit: from an even start few games end in a goal, a draw
pays 0 and a goal against -1, so sitting back is the safe play, and the 5% of games against the
scripted red didn't punish it. The §10 runs, which trained from two_v_two's kickoff layouts,
didn't stall.

Changes (decision by Austin Beinder; the same in the frozen and fouls curricula, apart from their
opponent schemes):

1. Training starts: `formation_share = 0.3`; the rest two_v_two's kickoff layouts, with
   `mirror_share = 0.5`.
2. `scripted_share = 0.15`, `latest_share = 0.7` (the pool keeps 15%), in `self_play`.
3. `rl.reward.time_cost = 0.02`: every second of play costs both teams 0.02 of a goal, so a
   full 30 s draw costs 0.6. A step cost rather than a draw penalty: `s` has no clock, so a
   penalty at the time limit would reach the critic only on the last step. Stalling forever is
   worth -0.2 goals at the 10 s horizon, so conceding never beats defending.
4. The lr anneals over the first 400k steps to 10% (`lr_decay_steps`, `lr_floor`), then holds,
   as `two_v_two`'s now does over 200k.
