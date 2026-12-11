<!--
AI CITATION
Tool:    Claude Code (Claude Opus 5.5)
Date:    2026-10-25
Author:  Austin Beinder
Usage:
  - 2026-10-25: Rewrote this file for the repo as it stands after PRs #22 and #23
    (marl/ RL layer, pybulletGame/ rename, PyBullet adapter). The issue #10
    version described a YAML/runner infrastructure that was never merged.
  - 2026-10-31: PyBulletEnv now runs N blue vs M red and goto_target; updated
    the limits, the expected test skips and the dynamics test file. Replaced
    the one-simulation-per-process constraint: every env has its own pybullet
    connection.
  - 2026-11-01: PyBullet is now the default run.env; updated the Configuration
    notes, the run-name convention and the command examples (backlog task 3).
    (JC Stinson III)
  - 2026-11-03: Added scripts/regress.py and the regression-record rule
    (backlog task 4). (JC Stinson III)
  - 2026-11-15: The AI CITATION format drops the Prompt summary and Human
    review lines. (Austin Beinder)
  - 2026-11-24: Wrote the team's citation and docstring rules into Code
    conventions; repaired this header (a merge had spliced the 2026-11-15
    entry into the 2026-11-01 one). Regression rules for agents (run it before
    handing work over, never --update alone, new behaviour needs a suite case);
    red_gain 20 -> 240 in Architecture; regress.py takes ~3 min. With the
    citation sweep done, dropped the note on older files' leftover lines.
    Layout: the reporting modules, every script, the configs and results/.
    Python 3.13+ (the team runs 3.13 and 3.14); how to run pylint.
    (JC Stinson III)
  - 2026-11-26: Golden v1 archived to results/archive/golden_v1/ (Layout and
    run-name notes). (JC Stinson III)
  - 2026-11-27: Layout: one golden record per experiment set (results/golden/
    renamed golden_1v1_initial/; tests/test_golden.py guards every golden*
    folder); the team-size record; scripts queue_runs.py and
    plot_team_size.py. (JC Stinson III)
  - 2026-11-28: Repaired the soccer merges: two lost lines back
    (soccer_1v1.toml in Layout, its runner command) and four repeated lines
    or phrases removed. Layout: the reporting modules' own row,
    marl/reporting/. (JC Stinson III)
  - 2026-11-29: soccer_1v1.toml starts with keep-away's go_to_target and
    free_ball stages instead of init_from; a stage's own base config (config
    key).
  - 2026-12-05: The Self-play section (docs/self_play_plan.md): learned red,
    the mirror, the opponent pool, shared training, soccer_1v1.toml's
    self_play stage, its frozen comparison; layout and commands. The Fouls
    section (docs/foul_plan.md) and its fouls stage. Soccer stages gate on the
    win rate; soccer_1v1.toml's dribbling_red and two_v_two use it. The
    halfway-line formation, the self-play stages' training starts.
-->

# AGENTS.md

## Project orientation

MARL-Sports-Simulator is a WashU CSE 5106 (Multi-Agent Systems) course project:
multi-agent reinforcement learning on a PyBullet soccer-style simulation.

Milestone 1, the current state: **keep-away, 1 blue (learner) vs 1 scripted
red, movement only**, trained with PPO / MAPPO-style centralized critic. Both
envs also run N blue vs M red and the `goto_target` sanity check. Kicking is
built in the PyBullet env only (`rl.kick_enabled = true`, which needs
`run.env = "pybullet"`); the mock has no ball physics.

## Layout

| Path | What it is |
| --- | --- |
| `pybulletGame/` | The PyBullet games: `KeepAwayEnv`, `SoccerEnv`, `Entity`/`Player`/`Ball`/`Field`/`Goal`, joystick tool, unittest tests |
| `marl/common/` | Config schema + TOML loading (`config.py`), spawn sampling (`spawn.py`). Torch-free. |
| `marl/envs/` | `make_env` selector, `MockEnv` (pure-numpy ICD env), `PyBulletEnv` (ICD adapter around `KeepAwayEnv`), `PyBulletSoccerEnv` (its subclass around `SoccerEnv`) |
| `marl/rl/` | PPO: networks, rollout, buffer, GAE, rewards, observations, training loop, evaluation, checkpoints, CSV logging |
| `marl/` (top level) | `baselines.py` (random/still/flee/oracle), `calibrate.py`, `watch.py` |
| `marl/reporting/` | `results.py` (reads runs), `plots.py` (figures), `manifest.py` + `record.py` (results records), `regression.py` (the silver regression harness) |
| `curriculum/` | Curriculum training: `runner.py` (everything) and curriculum TOMLs such as `keepaway_1v1.toml`, `soccer_1v1.toml`, `soccer_self_play_frozen.toml` |
| `scripts/` | Thin CLI wrappers: `train.py`, `evaluate.py`, `watch.py`, `calibrate.py`, `plot.py`, `freeze.py` (freeze a results record), `regress.py` (regression check), `plot_episode_length.py`, `plot_team_size.py` (ad-hoc team-size figures for a record; see `scripts/README.md`), `queue_runs.py` (a restartable queue of `train.py` jobs, a few at a time) |
| `configs/` | Experiment configs: `keepaway_1v1.toml` (+ `_pbrs`), `goto_target.toml`, `soccer_1v0.toml`, `soccer_1v1.toml`, `soccer_2v2_self_play.toml`, `soccer_2v2_fouls.toml`, `claim_ball.toml`, `pass_practice_moving.toml` |
| `results/` | Frozen, committed results records: the for-score PyBullet results, one `golden_<set>/` per experiment set (`golden_1v1_initial/` = golden v2, keep-away 1v1 survival vs PBRS; `golden_teams_and_goto_ball_warm_starts/`, keep-away 1v1-3v3 with kicking, from scratch vs a goto_target warm start, plus `figures_adhoc/`); `archive/golden_v1/` (the midterm mock results, legacy); `tests/test_golden.py` guards every `golden*/` folder in both places. And `silver/` (the regression record) |
| `docs/ICD.md` | Env ↔ RL interface control document (DRAFT v0.2) |
| `docs/*_plan.md` | Design plans, one per PR (e.g. `goal_plan.md`, `soccer_env_plan.md`) |
| `tests/` | pytest suite for `marl/`, including ICD conformance tests run against both envs |
| `examples/` | Early PyBullet prototypes, not used by the project code |
| `papers/` | Reference papers and the project proposal |
| `_env_setup.py`, `*.ps1`, `Other_OS_Setup_Scripts/` | One-click venv setup scripts |

## Architecture

```
configs/*.toml -> marl.common.config.Config
               -> marl.envs.make_env(cfg)  -- run.env = "mock"     -> MockEnv
                                           -- run.env = "pybullet" -> PyBulletEnv -> pybulletGame.KeepAwayEnv
                                              (scenario "soccer")   -> PyBulletSoccerEnv -> pybulletGame.SoccerEnv
               -> marl.rl.train (featurize s -> obs, compute rewards, PPO update)
```

- **The ICD (`docs/ICD.md`) is the contract.** The env reports a global state
  `s`, events, and `terminated`/`truncated`. The RL layer builds per-agent
  observations and computes **all rewards**; the env never does.
  `step(actions)` returns `(s, terminated, truncated, info)`, with no reward and
  no auto-reset.
- `KeepAwayEnv` is the raw game and still has its own Gymnasium-style
  `step(action) -> (obs, reward, terminated, truncated, info)` with its own
  reward and observation. `PyBulletEnv` drops those and translates to the ICD:
  ICD actions in [-1, 1] → m/s, `SharedConfig` → `KeepAwayConfig`, spawns from
  `marl.common.spawn.sample_spawn`, red possession terminal after one tick,
  blue's "hold for 20 s" win switched off, teammate handoff off (only a kick
  releases the ball, ICD §8), and for `goto_target` an untouchable, immobile
  ball (`KeepAwayConfig.ball_is_target`). Kicks: `kick_vec` → the ball's
  velocity (`max_kick_speed`-capped), passed as `KeepAwayEnv.step(action,
  kicks=...)`. No re-grab cooldown. `Ball.play_area` keeps a kicked ball
  inside the walls; a point-blank kick into a wall rebounds to the kicker.
- The loose ball slows by `dv/dt = -ball_damping · v · (1 + |v|)` (pybullet's
  link damping), so a kick at `v` rolls `ln(1 + v) / ball_damping` m. Walls
  stop it dead.
- Kick heads (`marl/rl/networks.py`): a Bernoulli `kick_trigger` (starts at
  ~5% per step) and a Beta `kick_vec`. They are masked by the agent's own
  possession flag in `o_i` and by the trigger, so heads that can't affect the
  env add nothing to the PPO ratio.
- Possession in PyBullet is contact-based (player touching the ball, or an
  opponent touching the carrier), not `possession_radius`. So the same policy
  survives longer there than in the mock. That difference is accepted.
  `Ball.check_held_contacts` runs every physics tick so a contact that began
  before blue got the ball still steals (`on_new_collision` only fires on a
  contact's first tick). Each contact gets one roll (`Ball.contested`); the
  ball changes hands at most once per tick. Red's
  P-controller (`KeepAwayConfig.red_gain = 240`) only slows within
  `red_max_speed / red_gain` = 7.5 mm of the ball, so in practice it chases at
  full speed, like the mock's red.
- `MockEnv` implements the same ICD in numpy. It's fast, so most tests and quick
  experiments use it (tests set `run.env = "mock"` explicitly, since the default
  is PyBullet). The ICD conformance tests run against both envs.

## Soccer

- `scenario = "soccer"` (PyBullet only; plan: `docs/soccer_env_plan.md`). `pybulletGame/soccer_env.py`
  is its own game, not a keep-away scenario: a goal in each end wall (`goal.standard_goals`, sized by
  `[shared.soccer]` `goal_width` / `goal_depth`), blue defends west and attacks east. Red possession
  is not terminal; either team takes the ball by touching the carrier. The first goal ends the
  episode (`terminated`), any team, own goals included; no goal by the time limit is a draw
  (`truncated`). Spawns are keepaway's.
- Red's fixed policy (`SoccerEnv.red_policy`) is `[shared.soccer] red_policy` (plan:
  `docs/red_dribble_plan.md`). `"chase"` (default): every red chases the ball, so a red holding it
  stands still and red never scores. `"dribble"`: a red with the ball carries it into blue's goal at
  its full 1.8 m/s (slower than a free blue); every other red keeps chasing the ball, its own carrier
  included, so they clump behind it. No shooting. The carrier's route is
  `GoalSpec.dribble_waypoint` (a point 0.5 m in front of the mouth until lined up between the posts,
  then the pocket), the same rule blue's scripted `dribble` baseline uses for the east goal. A
  curriculum stage turns it on with `[stage.overrides.shared.soccer] red_policy = "dribble"`.
  `[shared.soccer] red_carry_speed_factor` (default 1.0) slows a red carrier to `red_max_speed ×`
  the factor, as `carry_speed_factor` does blue.
- `PyBulletSoccerEnv` subclasses `PyBulletEnv` through two hooks, `_make_game` and `_game_events`
  (which adds the ICD `goal` event). `Ball.goal_lanes` lets a kick at a goal's mouth go in instead
  of being clamped back by `play_area`; keep-away leaves it empty.
- RL side: base reward `goal` pays ±1 / (1 − γ), so the learner sees ±1 per goal after the
  (1 − γ) scale. `rl.reward.time_cost` (goals per second, default 0) charges every step, both
  teams in self-play, so a stalled game costs something; `time_cost × horizon_seconds` must stay
  under 1 goal. `pbrs_ball_to_goal` (soccer only) is potential-based on the ball's distance to
  red's goal. In soccer `pbrs_ball_acquisition` treats a red-held ball like a loose one. `o_i` ends
  with a `goals` block (attacking and defending goal centres relative to the agent), so keep-away
  actors warm-start into soccer like a growing team. `train.csv` / `eval.csv` log `win_rate`,
  `loss_rate` and `draw_rate` (NaN in other scenarios). The scripted `dribble` baseline is soccer's
  reference (`watch.py --baseline dribble`).
- `configs/soccer_1v0.toml` (an empty net, the smoke test), `configs/soccer_1v1.toml` and
  `configs/soccer_1v1_dribble.toml` (against a dribbling red; `python pybulletGame/soccer_env.py
  --red-policy dribble` plays it by hand).
- `curriculum/soccer_1v1.toml` is the first soccer curriculum. It trains from a fresh network: its
  stages 1-2 are `keepaway_1v1.toml`'s `go_to_target` and `free_ball`, with the same settings
  (their own base config, `configs/keepaway_1v1.toml`) but a 400k cap on `free_ball`, so soccer starts from a 1v1 keep-away
  actor that keeps its red columns (a 1v0 empty-net stage first was dropped: 1v1 → 1v0 → 1v1
  throws red's columns away). `dribbling_red` and `two_v_two` gate on a 70% and a 50% win rate (a
  soccer stage's gate scores wins, not survival: below) and stop at 500k steps if it never passes (they
  were 1M each, then 200k with no gate; the results below are from the 1M runs); `self_play` has
  no gate and runs 1M:
  3. `dribbling_red`: 1v1 against the dribbling red. Its first run reached ~85% wins by 200k steps,
     then settled near 70–75%.
  4. `two_v_two`: 2v2, two dribbling reds with blue's speeds: `red_max_speed = 2.0` and
     `red_carry_speed_factor = 0.75` (2.0 m/s free, 1.5 m/s carrying), `new_player_init =
     "random"`, `rl.ppo.lr_decay = "linear"` over its first 200k steps to a 10% floor
     (`lr_decay_steps`, `lr_floor`: decayed over the whole 500k cap, it stalled near 15% wins).
     With a constant lr it peaked, then slid: red carrying
     at 2.0 m/s, ~65% wins at ~250k steps down to ~56%; carrying at 1.5 m/s, ~73% through ~330k
     down to ~60%, both times as the blues' movement grew more random and passive. With lr decay
     it held ~69-71% to 560k, but losses crept up (25% -> 30%): the usual starts always favour
     blue. So it now trains mostly from kickoff layouts (`[stage.train_start]`, below): 80% of
     training games, red on the ball in 65% of them, mostly at blue's quarter or the centre.
- Kickoff layouts (`[shared.start] soccer_start_mix` and its options, `_kickoff_spawn` in
  `marl/common/spawn.py`): the ball loose within 1 m of blue's quarter, the centre or red's
  quarter, one player of the team on the ball ~`near_ball_dist` from it, every opponent at least
  `opponent_ball_dist` away, everyone else on their own side of the ball. With red on the ball,
  `upfield_share` of them put 1 to n_blue blues past the ball, each able to reach its goal mouth
  0.5 s before red could carry the ball in (never at blue's quarter). Reset's info names them
  (`kickoff_blue`, `kickoff_red`, `kickoff_red_upfield`), and soccer runs log `win_rate_<start>` /
  `loss_rate_<start>` / `n_<start>` per start type (`normal` = the usual starts) in the CSVs; the
  soccer figure's fifth panel plots them.
- The halfway-line formation (`[shared.start] formation_share` and its options, `_formation_spawn`):
  a real kickoff's layout. Each team in a line across the field `formation_distance` (1 m) from
  the halfway line on its own side, teammates `formation_spacing` (3 m) apart, the ball loose
  `formation_ball_offset` (0.5 m) from the centre spot toward one team (50/50), which is then
  nearer it; everything jittered up to `formation_jitter` (0.25 m). Drawn before
  `soccer_start_mix`. Start types `formation_blue` / `formation_red` (the team nearer the ball),
  in reset's info; their CSV columns appear only in runs whose starts can draw it (`train()`
  checks the config and the curriculum's training starts), so other runs' CSVs are unchanged.

## Self-play

Plan and literature: `docs/self_play_plan.md`. Soccer only, PyBullet only, `n_blue = n_red`.

- Env side: `[shared.soccer] red_policy = "learned"` makes the reds learners: `actions` must also
  have `"red"` (ICD §6, blue's format without `call`, world frame), and learned reds move and
  kick under blue's speed rules (`red_max_speed` / `red_carry_speed_factor` then apply only to a
  scripted red). A red's kick is a `("red", j)` kick event; `kick_applied` stays blue's. Reset's
  `"red_policy"` option sets one episode's red (a scripted game in a self-play run).
  `[shared.start] mirror_share` rotates that share of spawns 180° with the teams swapped (a red
  may start holding the ball; `info["mirrored"]`).
- The mirror (`marl/rl/self_play.py`): `mirror_state` / `mirror_info` rotate `s` and `info` 180°
  and swap the teams, so red sees itself as blue attacking east and the unchanged `Featurizer`
  and `RewardModule` give red's observations, critic input and reward; `red_actions` rotates the
  actor's output back. Red's view has no passer and no calls, so self-play rejects
  `rl.passer_obs` and `rl.call_enabled`.
- `[rl.self_play]` (`mode = "off"` by default; a learned red and a mode other than off go
  together): every episode draws its red from an `OpponentPool`: the current actor
  (`latest_share`, 0.8), the scripted red (`scripted_share`, 0.05, `scripted_policy`) or a frozen
  snapshot uniformly from the newest `pool_recent` (0.5) of the pool (a snapshot every
  `snapshot_every` = 10 iterations, the newest `pool_size` = 50 kept, plus the stage's starting
  actor). The draw has its own seed stream (`SeedSequence.spawn(3)`; the first two streams are
  unchanged). `mode = "frozen"`: only blue's rows train. `mode = "shared"`: the buffer also holds
  red's rows (after blue's; `RolloutBuffer(n_blue=...)`), with red's own reward, and they train
  while red is the latest actor; rows a snapshot or the scripted red played are masked out
  (`buffer.valid`; minibatches split only the valid rows, so runs without them shuffle as
  before). `red_rows_trained` in `train.csv` is their share.
- Metrics: training win rate against yourself means little (about 50%). `train.csv` has
  `ep_n_vs_<kind>` / `ep_win_rate_vs_<kind>` / `ep_loss_rate_vs_<kind>` per opponent kind
  (`latest`, `pool`, `scripted`). `eval.csv` still plays the scripted red (comparable with the
  scripted stages), plus head-to-head `win_rate_vs_start` / `_vs_lag` (and loss, draw) against
  the starting actor and the snapshot `eval_lag` (50) iterations back (`lag_iteration`), on
  half-mirrored starts.
- `curriculum/soccer_1v1.toml` stage 5, `self_play`: 2v2, `mode = "shared"` with
  `latest_share = 0.7` and `scripted_share = 0.15` (pool 15%), 1M steps, `lr_decay = "linear"`
  over the first 400k steps to a 10% floor, `rl.reward.time_cost = 0.02`, `eval_every = 20`.
  `train_start`: `formation_share = 0.3` (the halfway-line formation, below), the rest
  two_v_two's kickoff layouts with `mirror_share = 0.5`. Trained from the formation alone
  (2026-12-08), the games stalled (85-92% draws by mid-run, kicks nearly gone,
  `docs/self_play_plan.md` §10.2). eval.csv keeps the usual starts. The frozen and fouls curricula
  use the same training starts, time cost and lr schedule. `curriculum/soccer_self_play_frozen.toml` is the comparison
  (`mode = "frozen"`, `latest_share = 0`) from the same warm start (`init_from`, that
  curriculum's `two_v_two` final.pt); first results in `docs/self_play_plan.md` §10.
  `configs/soccer_2v2_self_play.toml` is the regression case.

## Fouls

Plan, measurements and decisions: `docs/foul_plan.md`. Soccer self-play only: `[shared.soccer]
fouls = true` needs `red_policy = "learned"`, and a game against a scripted red (eval.csv's, the
`scripted_share` training games) calls none.

- The game (`SoccerEnv._update_fouls`): every blue-red pair in contact (and teammates, with
  `teammate_fouls`) has a timer; a gap of up to `foul_grace` (0.1 s) doesn't end a contact. At
  `foul_time` (1 s) it's a foul by the harder pusher (its velocity toward the other, averaged over
  the contact); pushes within `push_margin` (0.2 m/s) are even: the one without the ball fouled,
  or both if neither has it (offsetting). One player's foul between opponents is a free kick: the
  fouled player gets the ball where it stands, its opponents within `free_kick_distance` (2 m) are
  moved out to it. With `free_kicks = "possession"` (default `"always"`) only if the fouled
  team had the ball when the contact began, or the player at fault holds it; other fouls only move
  the two apart. Offsetting and teammate fouls move the two `foul_separation` (1 m) apart.
  `SoccerEnv._teleport` moves players (slider joints are relative to the body's base).
- ICD: `foul` events (`kind`, `players`, `charged`, `team`, `free_kick`, `carrier`,
  `contact_time`; the free kick's `possession_change` comes before it) and every player's
  `contact_opponents` / `contact_teammates` (seconds) in `s`, only with fouls on.
- RL: the `goal` base pays a foul as a fraction of a goal to the other side
  (`rl.reward.foul_value` 0.25, `teammate_foul_value` 0.2, offsetting 0), zero-sum through the
  mirror; the player at fault also pays `foul_individual` (0.25) on its own row
  (`RewardModule.individual`, `RolloutBuffer(individual=True)` adds it before GAE), and both
  players of the contact pay `contact_individual` (default 0).
  `rl.contact_obs` adds each teammate's and red's contact time (over `foul_time`) to their slots
  in `o_i`, and each player's two longest contacts to the critic's state; a warm start adds the
  columns like new features. Logs: `fouls_blue`, `fouls_red`, `teammate_fouls_blue` / `_red`,
  `offsetting_fouls` (per game) and `contact_share` in train.csv (`ep_`), and `fouls_blue`,
  `teammate_fouls_blue`, `contact_share` `_vs_start` / `_vs_lag` in eval.csv; the soccer figure's
  fouls panel plots them.
- `curriculum/soccer_self_play_fouls.toml`: the self_play stage with fouls, teammate fouls,
  `contact_obs`, `new_player_init = "random"` and `scripted_share = 0.15`, from two_v_two's final
  actor like the frozen comparison. Since its first run (`docs/foul_plan.md` §10: being fouled paid
  ~0.6 of a goal, and contact rose) it has `free_kicks = "possession"` and `contact_individual =
  0.25`. `configs/soccer_2v2_fouls.toml` is the regression case (an
  8 x 5 m field and 0.25 s fouls, so 3 iterations from scratch call every kind).

## Hard constraints

- **Never name a directory `pybullet`.** It shadows the third-party `pybullet`
  library. That is why the game lives in `pybulletGame/`.
- **`pybulletGame/` imports.** Files inside it use bare sibling imports
  (`from ball import Ball`) so they still run as scripts; its `__init__.py`
  puts the folder on `sys.path`. Code outside the folder must import from the
  package (`from pybulletGame import KeepAwayEnv, KeepAwayConfig, Entity, Team`),
  **not** from submodules like `pybulletGame.entity`, which would load a second
  copy of the module whose classes and settings the game never sees.
- **One PyBullet simulation per env.** Each `KeepAwayEnv` opens its own
  pybullet connection, and every pybullet call in `pybulletGame/` passes
  `physicsClientId` (the `physics_client` / `.client` of `Entity`, `Ball`,
  `Player`, `Field`, `Wall`). `Entity._registry` is keyed by
  `(client, body_id)`, since body ids restart in every simulation. Keep both
  when adding pybullet code: a call without `physicsClientId` silently acts on
  connection 0. Any number of envs can run in one process (training evaluates
  in-process), but pybullet allows only one GUI per process. Close envs you
  create: `KeepAwayEnv.close()` frees the connection, and runs only once
  because pybullet reuses freed connection ids.
- **`marl/common/config.py` stays torch-free** so the env side can import it.

## Curriculum

- `curriculum/` holds only curriculum TOMLs, `__init__.py` and `runner.py`.
  Keep all curriculum logic in `runner.py`, in plain classes; the team
  prefers that over many small modules.
- A curriculum is a list of stages. Each stage is a normal `train()` run with
  its own overrides and step cap, warm-started (`init_from`) from the previous
  stage's `final.pt`.
- A stage can step one reset option through `levels`: CACTUS-style, from
  `papers/currcilum.pdf`. `max_ball_dist` starts the free ball near blue and
  grows to 0, which means anywhere. It moves up a level when a confidence gate
  passes on the training episodes' survival fraction: the mean minus
  `confidence` standard errors must reach `threshold`, over `window` episodes.
- `train()` exposes two hooks for this: `init_from` and `curriculum` (an
  object with `reset_options()`, `update(episodes)` and `finished`).
  `eval.csv` still measures the stage's real task.
- Warm starts work across team sizes (`checkpoint.warm_start`). Each
  input is built from per-player blocks (`obs_blocks`, `state_blocks`). Old
  columns move to their slot in the new layout, and new players' columns get
  zero weight, so a grown 2v1 network first acts exactly like the 1v1 one.
  A team can also shrink (1v1 -> 3v0 for pass practice): the removed slots'
  columns are dropped. `rl.new_player_init = "random"` (default `"zero"`)
  starts the new players' columns at the fresh network's random init
  instead, so the network sees them from the start: with zero columns a
  1v0 `go_to_target` actor grown to 3v0 still barely saw its teammates
  after 180k steps. `passing_3v1.toml` sets it for every stage.
- `curriculum/keepaway_1v1.toml` has these stages:
  1. `go_to_target`: goto_target warm-up, no gate, fixed budget.
  2. `possession`: 1v1. Commented out for now.
  3. `free_ball`: 1v1, `max_ball_dist` 1, 2, then 3 m. Red (1.8 m/s) is
     faster than the carrier (1.5 m/s), so longer distances were nearly
     unwinnable.
  4. `two_v_one`: `n_blue = 2`, mixed starts.
  5. `slow_two_v_one`: the same 2v1 with `free_speed_factor = 0.875`, so
     blue is slower than red even without the ball (1.75 vs 1.8 m/s).

  Kicking is on in every stage, so it needs PyBullet.
- `curriculum/passing_3v1.toml` aims at monkey in the middle: `go_to_target`,
  `claim_ball` (3v0, call practice, 500k steps, no gate), `free_ball`, `catch_moving` (moving pass practice for the full 15 s,
  teammates start 3.9 m away, `kicker_clearance` and `receiver_spacing`,
  minimum pass 2 m), then `catch_moving_longer` / `_longest` (minimum pass
  2, 3 m, length bonus on), all three with both terms (blues 4 m apart in
  the 3 m stage; with no minimum the blues huddled and tapped the ball)
  and `rl.ppo.ent_coef = 0.01` (10x the default: movement had stopped
  exploring after `free_ball`, and the blues stayed bunched) and
  `return_pass_factor = 0.5` (at 1M steps 88% of passes went straight
  back, the third blue idle) and `call_accuracy` (coef 1); `rl.passer_obs`
  and `rl.call_enabled` are on in every stage (`free_ball`
  and `go_to_target_again` are commented out for now), then
  `keepaway_from_catch` (3v1 keep-away whose resets start in the catch
  layout, `shared.start.catch_start_mix` stepped 1, 0.5, 0), then a short
  `go_to_target_again` (1v0), then 3v1 keep-away from a loose ball 1, 2,
  then 3 m away, with `free_speed_factor = 0.875`.
- `shared.start.catch_start_mix` (keepaway only, default 0): the share of
  resets that use the pass practice layout (a blue holding the ball,
  teammates `pass_distance` away) with each red anywhere at least
  `min_red_ball_dist` from the ball. At 0 the spawn draws are unchanged.
- The `pass_practice` scenario (PyBullet only, needs kicking): 3 frozen blues,
  no red, one kick per episode. Each teammate stands
  `shared.start.pass_distance` (±15%) from the holder. `PyBulletEnv` ends the
  episode (`terminated`) once the kick has played out: a blue holds the ball
  again, or the ball can't roll as far as the nearest teammate any more.
  Reward `rl.reward.base = "pass_practice"`, paid once at the end: 1 for a
  catch, else `0.5 · exp(-gap / 1 m)` for the ball's closest approach
  (`PassMemory.closest`), 0 without a kick. Two options, off by default:
  `rl.reward.pass_length_bonus` pays a catch `0.75 + 0.25 · min(1, length /
  4 m)` (kick point to catch point; every catch still beats every miss), and
  `rl.reward.min_pass_distance` d (m, any scenario) makes a catch nearer
  than d to the kick point no pass, and so is a catch by a blue who stood
  nearer than d to the kick point when the ball was kicked (no chasing down
  a ball kicked ahead of a pack). It also drops teammates within d + 0.5 m
  of the kick point from the closest approach. The `kicker_clearance` shaping term
  (coef c) charges the kicker `c · (1 - d / 1.5 m)` a step while its kick is
  in play (d = its distance to the ball) and `10 c` for taking the ball
  back, so it stops chasing its own pass. The actor isn't told who kicked.
  These stages gate on the pass completion rate
  (`StageCurriculum(catch_gate=True)`: each episode scores passes / kicks,
  0 without a kick) instead of survival. `train.csv` / `eval.csv` log
  `passes_mean`, `frac_passed` and `pass_rate` (passes per kick) for every
  scenario.
- `pass_practice_moving`: the same spawn, but the blues can move (not in
  `FROZEN_SCENARIOS`; both are in `PASS_PRACTICE_SCENARIOS`), and there is
  no one-kick limit: the episode runs to the time limit (300 steps) with as
  many passes as the blues make. Reward `rl.reward.base = "pass_catch"`:
  each catch pays on the step it happens (1, or the length bonus), nothing
  for a miss. The `receiver_spacing` shaping term pays, every step, the
  mean over blue pairs of the tent `max(0, 1 - |d - target| / target)`, target
  `rl.reward.spacing_distance` (default 3 m, centre to centre). A pass
  between blues d apart travels about d - 0.8 m, so the spacing has to be
  about 0.8 m more than `min_pass_distance`. While the ball is dead (loose,
  below 0.3 m/s) it leaves out the blue nearest the ball (3+ blues), so
  fetching it doesn't cost the spacing pay.
  `rl.reward.return_pass_factor` (default 1) is what a pass straight back to
  the blue who passed to the kicker (A -> B -> A) pays, as a fraction; with
  three blues and a minimum pass distance, full pay for every pass means
  rotating A -> B -> C -> A in a triangle. Who passed comes from the env:
  `s["ball"]["passer"]` (ICD §5, PyBullet; always None in the mock), and
  `rl.passer_obs = true` adds a "passed to the holder" flag to the self
  block and each teammate slot of `o_i` and to each blue in the critic's
  state, so the blues can tell the passes apart (a warm start adds the flag
  columns like new players'). `return_share` in `train.csv` / `eval.csv` is
  returns per pass.
  `rl.call_enabled` adds a "got it" call: a Bernoulli `call` head (never
  masked), the optional `call` action (ICD §6), echoed by both envs as each
  blue's `calling` in `s` (ICD §5; in the PyBullet GUI a calling blue turns a
  brighter blue, `Player.show_calling`), and a calling flag after the passer flag
  in `o_i` and the critic's state. `call_accuracy` (needs `call_enabled`)
  is not part of the team reward: the call head gets its own per-blue
  reward instead (as a team term the blues' calls cancelled out, and calling
  fell to 3% of steps). `reward.call_values` scores each call in hindsight:
  +1 to blue i for a call at step t if the next blue pickup in steps
  t+1..t+10 is i's, -0.5 if it's a teammate's, 0 if nobody picks up in time,
  minus 0.02 for calling (with -1 and 0.1, calling lost on average and the
  head fell silent in 20k steps). The buffer turns that into `A = q · (a - p)`
  (`compute_call_advantages`; a = called, p = the rollout's call
  probability), and `PPOUpdater(call_coef=...)` gives the call head its own
  clipped surrogate (`Actor.evaluate_split`), weighted by the term's coef;
  the other heads keep the team advantage. Steps whose window runs past the
  rollout end are left out. With `call_accuracy` off the call head stays
  in the team ratio. `called_share` and `miscalled_per_pickup` in the CSVs
  measure it (the term function, `call_loss` in `train.csv`). `kicker_clearance` stops once the kicked ball has
  stopped loose (below 0.3 m/s), so the kicker may fetch its own miss: dead
  balls used to sit a median 8 s.
  `curriculum/passing_only_3v1.toml` runs it as `catch_moving` (plain
  reward), then `catch_moving_long` (1 m minimum pass, length bonus).
- The `claim_ball` scenario (both envs, `n_red = 0`): a loose ball anywhere
  (`max_ball_dist` applies, `start_mix` doesn't), `terminated` when a blue
  picks it up. Base reward `claim`: -1 a step until then. The `call_yield`
  shaping term (needs `call_enabled`) charges each blue that isn't calling,
  while a teammate is (read from `s`), `1 - d / 1.5 m` a step for being near
  the loose ball, and 10 for taking it. With `call_accuracy` it is call
  practice: the blue who'll get there first calls, the others leave it.
  The catch stages of `passing_3v1.toml` keep both ideas, scaled down:
  `call_yield` (coef 0.01) and the `dead_ball` shaping term (any scenario):
  -1 a step while the ball is loose and below 0.3 m/s, coef 0.003. The blues
  had hovered ~1.5 m off a stopped ball half of every episode. Every dead
  step also makes a miss cost more, so keep the coef small, or holding the
  ball forever beats kicking it.
- The `passing_drill` scenario (PyBullet only, needs kicking): the blues
  are frozen on a circle of `shared.start.drill_radius` round red, and one
  starts with the ball. `PyBulletEnv` zeroes their `move`. The actor masks
  the movement head out of the log-prob and entropy (`Actor.move_enabled`),
  so a warm-started movement skill doesn't drift. Its reward is
  `rl.reward.base = "passing_drill"`: each step a blue holds the ball pays
  the number of passes completed so far this episode (0 before the first
  catch, then 1, 2, ...). The `pass_progress` and
  `pass_completed` shaping terms add credit for kicks toward a teammate and
  for completed passes; they are not potential-based. These terms need
  memory across steps (`PassMemory`), so every episode loop passes its own
  `RewardModule.new_episode()` to `parts()`. One `RewardModule` is shared
  by training and the in-process evaluator, which can both be mid-episode.
- A soccer stage's gate scores each training game 1 for a win, else 0, counting only games
  from the usual starts (eval.csv's; a `[stage.train_start]` kickoff layout doesn't count).
  `soccer_1v1.toml` uses `window = 50`, `confidence = 1.0`, so a 0.7 threshold needs ~76% over
  the window, and `two_v_two`'s 0.5 ~57% (0.7 never passed: lr decay runs over the 500k cap, so
  the lr stayed high and the blues stalled near 15% wins in eval; the 2026-12-08 run). A self-play stage can't have a gate (`run_curriculum` refuses it).
- A stage without `threshold` has no gate and runs to its step cap. The
  critic carries into the next stage only if the scenario and reward match;
  otherwise only the actor does.
- Output goes to `runs/curriculum_<name>[_<env>]_seed<seed>/<NN>_<stage>/`,
  plus `curriculum.csv`.
- `--start-at N` (a stage number or name) restarts a curriculum at stage N
  after editing the TOML: stages before N are skipped, stage N warm-starts
  from `<N-1>_<name>/checkpoints/final.pt` in the same folder (that stage's
  name in the current TOML), and their `curriculum.csv` rows are kept. Stage
  N onward needs `--overwrite` if it already ran. `--init-from CHECKPOINT`
  starts the first trained stage from any checkpoint instead.
- A stage's `[stage.train_start]` table (any `[shared.start]` keys) applies to its training
  resets only; its config, and so `eval.csv`, keeps the usual starts. A key a stage steps through
  `levels` can't be in it.
- A stage's optional `config` (repo-relative) is its own base config instead of the
  curriculum's; the curriculum's top-level overrides still apply, then the stage's. The soccer
  curriculum's keep-away stages use it.
- A curriculum TOML's optional top-level `init_from` (repo-relative) is the
  checkpoint stage 1 starts from, e.g. another curriculum's stage in `runs/`.
  It applies only when the run starts at stage 1; `--init-from` overrides it.

## Configuration

- TOML, three sections: `[shared]` (values env and RL must agree on, ICD §10,
  including `[shared.start]` reset options), `[rl]` (PPO, reward, critic
  input, observation options), `[run]` (seeds, budget, eval schedule,
  `out_dir`, `env`).
- Loading is strict: unknown keys or option values raise `ValueError`; options
  that exist in the interface but aren't built yet raise `NotImplementedError`
  (see `OPTIONS` in `config.py`).
- `run.env` defaults to `"pybullet"`, the real sim. Pass `--env mock` (or set
  `run.env = "mock"`) for the fast stand-in. Override any key with
  `--set section.key=value`.
- `rl.ppo.lr_decay` (default `"none"`): `"linear"` anneals both optimizers' lr from `rl.ppo.lr` to
  0 over the run and adds an `lr` column to `train.csv`. `lr_decay_steps` (default 0 = the run)
  sets the decay's length in env steps, and `lr_floor` (a fraction of `lr`, default 0) where it
  ends; the lr then stays there.
- Run directories always name their env: `runs/<config>_<env>_seed<N>/`
  (e.g. `keepaway_1v1_pybullet_seed0`, `keepaway_1v1_mock_seed0`), and
  calibration tables are `calibration_<config>_<env>.csv`. Runs from before
  2026-11-01 (e.g. `runs/Old_mock_env/`, `results/archive/golden_v1/`) have the old names:
  no suffix for the mock.
- A saved run whose config has no `run.env` (saved before 2026-10-18, when the
  mock was the only env) loads as the mock: `saved_config_from_dict` in
  `config.py`, used by `load_actor`, so `evaluate.py`/`watch.py` on old runs
  rebuild the env they trained on.
- `KeepAwayConfig`'s own defaults (21 × 13.6 m field, blue 3.0 m/s, etc.)
  are only used when running `keep_away_env.py` directly. Training uses
  `SharedConfig` values (16 × 10 m, 2.0 m/s, `control_k = 12`). Red's
  1.8 m/s is the same in both.
- Blue's speed is `max_speed × carry_speed_factor` with the ball and
  `max_speed × free_speed_factor` without it (default 1.0). Slow blue down
  with `free_speed_factor`, not `max_speed`: `max_speed` is also the
  velocity unit in every observation and the action scale.
- Both envs support `keepaway`, `goto_target` and `claim_ball` and any team sizes the config
  allows; only `PyBulletEnv` runs `passing_drill`, `pass_practice` and
  `pass_practice_moving`, and only `PyBulletSoccerEnv` runs `soccer`. Only `PyBulletEnv` kicks; `MockEnv` raises on a kick it would have
  to apply. `PyBulletEnv` also needs `physics_dt = 1/240` (pybullet's fixed
  time step).

## Common commands

Run from the repo root with the venv active.

```bash
python scripts/train.py --config configs/keepaway_1v1.toml --env pybullet --seed 0
python scripts/train.py --config configs/goto_target.toml          # mock env (add --env pybullet for the sim)
python scripts/train.py --config configs/soccer_1v0.toml --seed 0  # soccer, empty net (PyBullet)
python curriculum/runner.py curriculum/keepaway_1v1.toml --seed 0  # PyBullet only (it kicks)
python curriculum/runner.py curriculum/passing_3v1.toml --seed 0   # the passing drill, then 3v1
python curriculum/runner.py curriculum/passing_3v1.toml --seed 0 --start-at 3 --overwrite  # keep stages 1-2
python curriculum/runner.py curriculum/soccer_1v1.toml --seed 0    # go_to_target, free_ball, then soccer 1v1, 2v2, self-play
python curriculum/runner.py curriculum/soccer_1v1.toml --seed 0 --start-at self_play  # self-play from two_v_two
python curriculum/runner.py curriculum/soccer_self_play_frozen.toml --seed 0  # frozen-opponent comparison
python curriculum/runner.py curriculum/soccer_self_play_fouls.toml --seed 0   # self-play with fouls
python scripts/evaluate.py runs/keepaway_1v1_pybullet_seed0
python scripts/watch.py runs/keepaway_1v1_pybullet_seed0           # newest checkpoint in the GUI
python scripts/watch.py --baseline flee
python scripts/calibrate.py --config configs/keepaway_1v1.toml     # -> runs/calibration_keepaway_1v1_pybullet.csv
python scripts/plot.py
python scripts/regress.py                                          # regression check vs results/silver (~3 min)
python scripts/plot.py --curriculum runs/curriculum_passing_3v1_pybullet_seed0  # a curriculum run's progress (scripts/README.md)
python pybulletGame/keep_away_env.py                               # play blue with the on-screen joystick
python pybulletGame/soccer_env.py                                  # the same, playing soccer
```

`train.py` also takes `--render` (GUI on the training env), `--debug` (sim
collision prints), `--total-steps`, `--out-dir`, `--overwrite` and
`--init-from CHECKPOINT` (warm start). Each script has `--help`.

## Outputs

Training writes `runs/<config name>[_<env>]_seed<seed>/` with `config.json`,
`train.csv`, `eval.csv` and `checkpoints/` (`iter_*.pt`, `final.pt`).
Figures go to `runs/figures/`. `runs/` is gitignored; never commit run output.

## Tests

Both suites are GUI-free.

```bash
python -m pytest
python -m unittest discover -s pybulletGame/tests -p "*_test.py" -t pybulletGame
```

- **Regression record:** `python scripts/regress.py` retrains the cases in
  `results/silver/suite.toml` (seeds 90-91, short runs) and compares them with the
  frozen outputs bit for bit. A change that shouldn't affect results must come back
  all `IDENTICAL`; commit the rewritten `results/silver/report.md` with it. For an
  intended change, `--update --reason "..."` and commit `results/silver/`. See the
  README's "Regression tests (silver record)".
  - **Agents run it before handing work over:** before a push, a PR, or calling a
    task done, if the branch changes code or configs (`marl/`, `pybulletGame/`,
    `curriculum/`, `configs/`, `scripts/`). Docs-only changes skip it. Commit the
    report with the work.
  - **Never `--update` on your own.** Report the deltas and say which change you
    think caused them; the human decides and writes the reason. If a change meant
    to be result-neutral isn't all `IDENTICAL`, stop and find out why first.
  - **New behaviour needs a case.** A new scenario, reward base, shaping term,
    action head or observation option must be switched on by some case in
    `suite.toml`. If none does, propose one, usually a small config in `configs/`
    copied from the curriculum stage that uses it. Then check two things:
    - the case reaches the new code in the suite's 3 PPO iterations. Look at its
      `train.csv`: `claim_ball` needed `max_ball_dist = 1` before any blue got to
      the ball;
    - a re-run after the `--update` comes back `IDENTICAL` (the case is
      deterministic).
- `pytest` covers `tests/` only (`pyproject.toml`). It takes about 2 minutes.
  The 11 skips are expected: the kick-with-possession conformance test on the
  mock, which doesn't kick, and 10 conformance tests the soccer adapter
  sits out (red possession isn't terminal there, and it runs no goto_target).
- `tests/test_env_dynamics.py` checks the game rules both envs share, through
  each env's `set_state_for_testing` hook; `tests/test_mock_env.py` pins the
  mock's exact kinematics.
- The `pybulletGame` tests are `unittest`-style `*_test.py` files and are not
  collected by pytest.

## Environment

- Python 3.13+ (the team runs 3.13 and 3.14; the code needs ≥ 3.11 for
  `tomllib`). The team venv is
  `.venv-CSE-5106-Project-Beinder-Stinson-Wang/`, created by
  `__DevEnvSetup.ps1` / `_env_setup.py`. A plain `.venv/` also works.
- Dependencies: `requirements.in` → `pip-compile` → `requirements.txt`. See
  `Update_Requirements.md`.
- The repo is often checked out under OneDrive on Windows. OneDrive can make
  folders read-only, which is why `--overwrite` empties `checkpoints/` rather
  than deleting it.

## Code conventions

### AI citations (required)

The course allows AI tools only with a clear account of how they were used.
Team format (agreed in the review of #37-#40):

- **A file that is mostly AI-written starts with an `AI CITATION` header:**
  Tool (the tool and model actually used), Date (when the file was created),
  Author (who prompted the AI), and a Usage log. No `Prompt summary` or
  `Human review` lines.
- **Usage: one entry per PR, oldest first, newest at the bottom.** Say briefly
  what the AI did. If the same PR changes the file again, edit its entry
  instead of adding another. If you aren't the header's Author, end your
  entry with your name in parentheses.
- **No citations or changelogs on functions or classes.** What changed goes in
  the file's Usage entry.
- **AI edits inside a human-written file** (one with no header) are wrapped in
  `### AI GENERATED (<date>: <what>)` … `### END AI GENERATED`, or marked with
  a trailing `# AI GENERATED` on a single line.
- When you change a file, keep its header and markers and add your entry. A
  cleanup may merge one PR's entries into one, as long as it keeps what they
  say.

**Python: the citation is a `#` block; `"""` is only for docstrings.** Only
the first string in a file is its docstring (`__doc__`, what `help()` shows),
so a `"""` citation would push out the real description. The module docstring
comes right after the header and says what the file is, does and uses.
Functions, methods and classes get docstrings where they need explaining.

```python
# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-11-07
# Author:  Austin Beinder
# Usage:
#   - 2026-11-07: Generated this file: <what it does>.
#   - 2026-11-20: <what a later PR changed>. (JC Stinson III)
# ==============================================================================
"""What this file is, what it does, and what it uses."""
```

**Other files** use their own comment syntax with the same fields: `<!-- -->`
in Markdown and HTML (see the top of this file), `#` in TOML, YAML and shell
scripts. Files that can't hold comments (JSON, CSV) are cited in the commit
message and PR description instead.

### Style

- In functions longer than about 5 lines, leave a blank line after each block
  ends (where the indentation steps back out), so the blocks are easy to see.
- Comments cite design decisions by number (`#21`, `#23`) and ICD sections
  (`ICD §7`). Keep those references when editing nearby code.
- Lint with pylint, a dev tool (not in `requirements.in`), from the repo root:
  `python -m pylint $(git ls-files '*.py')`. Its settings, and which checks
  are turned off and why, are in `pyproject.toml`. No linter checks the
  blank-line rule above.

## Known stale spots

- `README.md` says `python example.py`; the file is now `examples/example.py`.
- `_env_setup.py`'s `DEMO_SCRIPT` still points at a root `example.py` (TODO in
  the file), so the `_SetupAndRunDemo` scripts don't find a demo.
- `requirements.txt` was not regenerated after `requirements.in` gained `torch`,
  `pytest` and `matplotlib`, and `Update_Requirements.md` mentions
  `requirements-dev.*` files that don't exist.
- `docs/ICD.md` is still a draft with **[OPEN]** items (§12).
