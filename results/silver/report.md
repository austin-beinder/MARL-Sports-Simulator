```
Regression check: 10 cases x seeds [90, 91] vs results/silver
Run: 2026-11-28 at commit a67979e + uncommitted changes
Re-frozen by this run: soccer eval tables add win/loss/draw columns (task 19)
Comparison: exact

IDENTICAL  keepaway_1v1_mock
IDENTICAL  keepaway_1v1_pybullet
IDENTICAL  keepaway_1v1_pbrs_mock
IDENTICAL  keepaway_1v1_pbrs_pybullet
IDENTICAL  goto_target_mock
IDENTICAL  goto_target_pybullet
IDENTICAL  claim_ball_mock
IDENTICAL  claim_ball_pybullet
IDENTICAL  pass_practice_moving_pybullet
SCHEMA     soccer_2v2_kickoff_pybullet  (final len_mean 135.25 -> 135.25)
           eval_soccer_2v2_kickoff_pybullet_seed90.csv: +columns ['win_rate', 'win_rate_seed_std', 'loss_rate', 'loss_rate_seed_std', 'draw_rate', 'draw_rate_seed_std']

Summary: 9 identical, 1 schema
```
