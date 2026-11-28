```
Regression check: 10 cases x seeds [90, 91] vs results/silver
Run: 2026-11-28 at commit 8929ac1 + uncommitted changes
Re-frozen by this run: Soccer PRs #44-#53: schema only for the 9 old cases (win/loss/draw columns, kickoff start options, lr_decay); new case soccer_2v2_kickoff (soccer 2v2, dribbling red, kickoff layouts)
Comparison: exact

SCHEMA     keepaway_1v1_mock  (final len_mean 85.45 -> 85.45)
           keepaway_1v1_mock_seed90/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           keepaway_1v1_mock_seed91/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           keepaway_1v1_mock_seed90/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           keepaway_1v1_mock_seed90/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           keepaway_1v1_mock_seed91/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           keepaway_1v1_mock_seed91/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           eval_keepaway_1v1_mock_seed90_per_run.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
SCHEMA     keepaway_1v1_pybullet  (final len_mean 86.95 -> 86.95)
           keepaway_1v1_pybullet_seed90/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           keepaway_1v1_pybullet_seed91/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           keepaway_1v1_pybullet_seed90/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           keepaway_1v1_pybullet_seed90/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           keepaway_1v1_pybullet_seed91/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           keepaway_1v1_pybullet_seed91/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           eval_keepaway_1v1_pybullet_seed90_per_run.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
SCHEMA     keepaway_1v1_pbrs_mock  (final len_mean 85.75 -> 85.75)
           keepaway_1v1_pbrs_mock_seed90/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           keepaway_1v1_pbrs_mock_seed91/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           keepaway_1v1_pbrs_mock_seed90/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           keepaway_1v1_pbrs_mock_seed90/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           keepaway_1v1_pbrs_mock_seed91/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           keepaway_1v1_pbrs_mock_seed91/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           eval_keepaway_1v1_pbrs_mock_seed90_per_run.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
SCHEMA     keepaway_1v1_pbrs_pybullet  (final len_mean 88.35 -> 88.35)
           keepaway_1v1_pbrs_pybullet_seed90/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           keepaway_1v1_pbrs_pybullet_seed91/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           keepaway_1v1_pbrs_pybullet_seed90/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           keepaway_1v1_pbrs_pybullet_seed90/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           keepaway_1v1_pbrs_pybullet_seed91/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           keepaway_1v1_pbrs_pybullet_seed91/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           eval_keepaway_1v1_pbrs_pybullet_seed90_per_run.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
SCHEMA     goto_target_mock  (final len_mean 300 -> 300)
           goto_target_mock_seed90/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           goto_target_mock_seed91/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           goto_target_mock_seed90/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           goto_target_mock_seed90/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           goto_target_mock_seed91/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           goto_target_mock_seed91/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           eval_goto_target_mock_seed90_per_run.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
SCHEMA     goto_target_pybullet  (final len_mean 300 -> 300)
           goto_target_pybullet_seed90/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           goto_target_pybullet_seed91/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           goto_target_pybullet_seed90/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           goto_target_pybullet_seed90/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           goto_target_pybullet_seed91/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           goto_target_pybullet_seed91/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           eval_goto_target_pybullet_seed90_per_run.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
SCHEMA     claim_ball_mock  (final len_mean 179.5 -> 179.5)
           claim_ball_mock_seed90/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           claim_ball_mock_seed91/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           claim_ball_mock_seed90/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           claim_ball_mock_seed90/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           claim_ball_mock_seed91/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           claim_ball_mock_seed91/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           eval_claim_ball_mock_seed90_per_run.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
SCHEMA     claim_ball_pybullet  (final len_mean 209.1 -> 209.1)
           claim_ball_pybullet_seed90/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           claim_ball_pybullet_seed91/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           claim_ball_pybullet_seed90/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           claim_ball_pybullet_seed90/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           claim_ball_pybullet_seed91/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           claim_ball_pybullet_seed91/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           eval_claim_ball_pybullet_seed90_per_run.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
SCHEMA     pass_practice_moving_pybullet  (final len_mean 300 -> 300)
           pass_practice_moving_pybullet_seed90/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           pass_practice_moving_pybullet_seed91/config.json: +shared.start.soccer_start_mix=0.0; +shared.start.ball_spot_weights=[1.0, 1.0, 1.0]; +shared.start.red_ball_share=0.5; +shared.start.near_ball_dist=1.0; +shared.start.opponent_ball_dist=3.0; ... (6 more)
           pass_practice_moving_pybullet_seed90/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           pass_practice_moving_pybullet_seed90/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           pass_practice_moving_pybullet_seed91/train.csv: +columns ['ep_win_rate', 'ep_loss_rate', 'ep_draw_rate']
           pass_practice_moving_pybullet_seed91/eval.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
           eval_pass_practice_moving_pybullet_seed90_per_run.csv: +columns ['win_rate', 'loss_rate', 'draw_rate']
NEW        soccer_2v2_kickoff_pybullet  (not in the record yet; this freeze adds it)

Summary: 9 schema, 1 new
```
