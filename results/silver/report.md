```
Regression check: 12 cases x seeds [90, 91] vs results/silver
Run: 2026-12-11 at commit 95a3d92 + uncommitted changes
Comparison: exact
This machine's environment differs from the record's; deltas may come from the machine, not the code:
  numpy: 2.5.3 -> 2.5.5
  processor: AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD -> Intel64 Family 6 Model 94 Stepping 3, GenuineIntel
  python: 3.14.7 -> 3.13.1
  torch: 2.14.1+cpu -> 2.15.0+cpu

CHANGED    keepaway_1v1_mock  (final len_mean 85.45 -> 85.45)
           keepaway_1v1_mock_seed90/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           keepaway_1v1_mock_seed91/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           keepaway_1v1_mock_seed90/train.csv: 31 of 117 cells differ; first: row 1 (iteration=1) commanded_speed 0.6183658137868963 -> 0.6183658134437913; max |delta| 7.42e-07 (rel 1)
           keepaway_1v1_mock_seed90/fingerprint.json: final weights differ
           keepaway_1v1_mock_seed91/train.csv: 31 of 117 cells differ; first: row 1 (iteration=1) commanded_speed 0.6203943630753713 -> 0.6203943631779002; max |delta| 5.47e-07 (rel 1)
           keepaway_1v1_mock_seed91/fingerprint.json: final weights differ
           eval_keepaway_1v1_mock_seed90.csv: 12 of 114 cells differ; first: row 1 (policy=ppo) approach_m_per_step -0.0012457338019423315 -> -0.0012457285618447226; max |delta| 5.86e-07 (rel 8.54e-06)
           eval_keepaway_1v1_mock_seed90_per_run.csv: 12 of 270 cells differ; first: row 1 (policy=ppo) approach_m_per_step 0.0032958607789827063 -> 0.0032958825313992696; max |delta| 7.65e-07 (rel 7.28e-06)
CHANGED    keepaway_1v1_pybullet  (final len_mean 86.95 -> 86.95)
           keepaway_1v1_pybullet_seed90/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           keepaway_1v1_pybullet_seed91/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           keepaway_1v1_pybullet_seed90/train.csv: 31 of 117 cells differ; first: row 1 (iteration=1) commanded_speed 0.6183791304652939 -> 0.618379130241128; max |delta| 3.53e-06 (rel 0.5)
           keepaway_1v1_pybullet_seed90/fingerprint.json: final weights differ
           keepaway_1v1_pybullet_seed91/train.csv: 31 of 117 cells differ; first: row 1 (iteration=1) commanded_speed 0.6203933363649796 -> 0.620393336460481; max |delta| 5.97e-07 (rel 1)
           keepaway_1v1_pybullet_seed91/fingerprint.json: final weights differ
           eval_keepaway_1v1_pybullet_seed90.csv: 13 of 114 cells differ; first: row 1 (policy=ppo) approach_m_per_step 0.0021752104474287667 -> 0.0021755521863230575; max |delta| 5.14e-05 (rel 0.00345)
           eval_keepaway_1v1_pybullet_seed90_per_run.csv: 13 of 270 cells differ; first: row 1 (policy=ppo) approach_m_per_step 0.002638609164751891 -> 0.002639306579636664; max |delta| 7.24e-05 (rel 0.000364)
CHANGED    keepaway_1v1_pbrs_mock  (final len_mean 85.75 -> 85.75)
           keepaway_1v1_pbrs_mock_seed90/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           keepaway_1v1_pbrs_mock_seed91/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           keepaway_1v1_pbrs_mock_seed90/train.csv: 42 of 117 cells differ; first: row 1 (iteration=1) reward_mean 0.013315816849874592 -> 0.013315816849115416; max |delta| 8.44e-07 (rel 1)
           keepaway_1v1_pbrs_mock_seed90/fingerprint.json: final weights differ
           keepaway_1v1_pbrs_mock_seed91/train.csv: 41 of 117 cells differ; first: row 1 (iteration=1) reward_mean 0.012236610622254958 -> 0.012236610622677026; max |delta| 2.38e-07 (rel 1)
           keepaway_1v1_pbrs_mock_seed91/fingerprint.json: final weights differ
           eval_keepaway_1v1_pbrs_mock_seed90.csv: 12 of 114 cells differ; first: row 1 (policy=ppo) approach_m_per_step 0.0010448754109091516 -> 0.0010448775463535011; max |delta| 4.49e-07 (rel 2.16e-06)
           eval_keepaway_1v1_pbrs_mock_seed90_per_run.csv: 12 of 270 cells differ; first: row 1 (policy=ppo) approach_m_per_step 0.0062109197836160085 -> 0.006210928963979139; max |delta| 7.65e-07 (rel 7.6e-06)
CHANGED    keepaway_1v1_pbrs_pybullet  (final len_mean 88.35 -> 88.35)
           keepaway_1v1_pbrs_pybullet_seed90/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           keepaway_1v1_pbrs_pybullet_seed91/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           keepaway_1v1_pbrs_pybullet_seed90/train.csv: 41 of 117 cells differ; first: row 1 (iteration=1) reward_mean 0.013306100917936405 -> 0.01330610066566161; max |delta| 1.69e-06 (rel 0.333)
           keepaway_1v1_pbrs_pybullet_seed90/fingerprint.json: final weights differ
           keepaway_1v1_pbrs_pybullet_seed91/train.csv: 40 of 117 cells differ; first: row 1 (iteration=1) reward_mean 0.012148519741429529 -> 0.012148519741302106; max |delta| 2.38e-07 (rel 1)
           keepaway_1v1_pbrs_pybullet_seed91/fingerprint.json: final weights differ
           eval_keepaway_1v1_pbrs_pybullet_seed90.csv: 13 of 114 cells differ; first: row 1 (policy=ppo) approach_m_per_step 0.0012960333008970933 -> 0.0012960409390823902; max |delta| 5.29e-06 (rel 4.1e-05)
           eval_keepaway_1v1_pbrs_pybullet_seed90_per_run.csv: 13 of 270 cells differ; first: row 1 (policy=ppo) approach_m_per_step 0.005271205892017858 -> 0.005271259850656096; max |delta| 3.93e-06 (rel 4.46e-05)
CHANGED    goto_target_mock  (final len_mean 300 -> 300)
           goto_target_mock_seed90/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           goto_target_mock_seed91/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           goto_target_mock_seed90/train.csv: 40 of 117 cells differ; first: row 1 (iteration=1) ep_mean_reward -4.548295652327499 -> -4.548295649316821; max |delta| 2.38e-07 (rel 1)
           goto_target_mock_seed90/eval.csv: 5 of 115 cells differ; first: row 1 (iteration=0) mean_reward -6.923102559373591 -> -6.9231025501388475; max |delta| 7.07e-07 (rel 1.02e-07)
           goto_target_mock_seed90/fingerprint.json: final weights differ
           goto_target_mock_seed91/train.csv: 40 of 117 cells differ; first: row 1 (iteration=1) ep_mean_reward -5.166683964578861 -> -5.1666839602291805; max |delta| 3.91e-07 (rel 1)
           goto_target_mock_seed91/eval.csv: 5 of 115 cells differ; first: row 1 (iteration=0) mean_reward -6.906429267717779 -> -6.906429267829921; max |delta| 1e-06 (rel 1.46e-07)
           goto_target_mock_seed91/fingerprint.json: final weights differ
           eval_goto_target_mock_seed90.csv: 6 of 114 cells differ; first: row 1 (policy=ppo) mean_reward -6.961967016081443 -> -6.961966896751038; max |delta| 1.2e-06 (rel 0.0025)
           eval_goto_target_mock_seed90_per_run.csv: 6 of 270 cells differ; first: row 1 (policy=ppo) mean_reward -6.920068488351819 -> -6.920069195541305; max |delta| 1e-06 (rel 1.46e-07)
CHANGED    goto_target_pybullet  (final len_mean 300 -> 300)
           goto_target_pybullet_seed90/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           goto_target_pybullet_seed91/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           goto_target_pybullet_seed90/train.csv: 39 of 117 cells differ; first: row 1 (iteration=1) ep_mean_reward -4.545490632059875 -> -4.545490629389064; max |delta| 7.25e-07 (rel 1)
           goto_target_pybullet_seed90/eval.csv: 5 of 115 cells differ; first: row 1 (iteration=0) mean_reward -6.925260594417009 -> -6.9252605784797066; max |delta| 1.11e-06 (rel 1.6e-07)
           goto_target_pybullet_seed90/fingerprint.json: final weights differ
           goto_target_pybullet_seed91/train.csv: 40 of 117 cells differ; first: row 1 (iteration=1) ep_mean_reward -5.160568131770238 -> -5.160577560717856; max |delta| 1.22e-05 (rel 0.556)
           goto_target_pybullet_seed91/eval.csv: 5 of 115 cells differ; first: row 1 (iteration=0) mean_reward -6.908758388937298 -> -6.908758236095352; max |delta| 2.99e-05 (rel 4.32e-06)
           goto_target_pybullet_seed91/fingerprint.json: final weights differ
           eval_goto_target_pybullet_seed90.csv: 6 of 114 cells differ; first: row 1 (policy=ppo) mean_reward -7.0241447899922616 -> -7.024129726366144; max |delta| 2.05e-05 (rel 0.000747)
           eval_goto_target_pybullet_seed90_per_run.csv: 6 of 270 cells differ; first: row 1 (policy=ppo) mean_reward -6.920326902533596 -> -6.9203257960014515; max |delta| 2.99e-05 (rel 4.32e-06)
CHANGED    claim_ball_mock  (final len_mean 179.5 -> 179.5)
           claim_ball_mock_seed90/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           claim_ball_mock_seed91/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           claim_ball_mock_seed90/train.csv: 47 of 123 cells differ; first: row 1 (iteration=1) reward_mean -0.010078563260010456 -> -0.010078563260012607; max |delta| 2.76e-06 (rel 0.5)
           claim_ball_mock_seed90/fingerprint.json: final weights differ
           claim_ball_mock_seed91/train.csv: 45 of 123 cells differ; first: row 1 (iteration=1) reward_mean -0.010050077742588336 -> -0.010050077742764788; max |delta| 3.63e-07 (rel 1)
           claim_ball_mock_seed91/fingerprint.json: final weights differ
           eval_claim_ball_mock_seed90.csv: 12 of 95 cells differ; first: row 1 (policy=ppo) approach_m_per_step -0.004013172425866958 -> -0.004013159741988424; max |delta| 9.4e-07 (rel 1.59e-05)
           eval_claim_ball_mock_seed90_per_run.csv: 12 of 240 cells differ; first: row 1 (policy=ppo) approach_m_per_step -0.004242193868871117 -> -0.004242180327426098; max |delta| 7.97e-07 (rel 6.83e-06)
CHANGED    claim_ball_pybullet  (final len_mean 209.1 -> 209.1)
           claim_ball_pybullet_seed90/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           claim_ball_pybullet_seed91/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           claim_ball_pybullet_seed90/train.csv: 48 of 123 cells differ; first: row 1 (iteration=1) reward_mean -0.010070505241059607 -> -0.010070505533427185; max |delta| 3.26e-05 (rel 1)
           claim_ball_pybullet_seed90/eval.csv: 4 of 115 cells differ; first: row 5 (iteration=3) len_mean 267.4 -> 267.6; max |delta| 0.214 (rel 0.00307)
           claim_ball_pybullet_seed90/fingerprint.json: final weights differ
           claim_ball_pybullet_seed91/train.csv: 47 of 123 cells differ; first: row 1 (iteration=1) reward_mean -0.010058100092834907 -> -0.010058100094179519; max |delta| 2.37e-06 (rel 0.333)
           claim_ball_pybullet_seed91/fingerprint.json: final weights differ
           eval_claim_ball_pybullet_seed90.csv: 20 of 95 cells differ; first: row 1 (policy=ppo) approach_m_per_step -0.003185172850067428 -> -0.003182766326618715; max |delta| 0.141 (rel 0.0258)
           eval_claim_ball_pybullet_seed90_per_run.csv: 18 of 240 cells differ; first: row 1 (policy=ppo) approach_m_per_step -0.003998652702951335 -> -0.003993675154175249; max |delta| 1 (rel 0.0127)
CHANGED    pass_practice_moving_pybullet  (final len_mean 300 -> 300)
           pass_practice_moving_pybullet_seed90/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           pass_practice_moving_pybullet_seed91/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           pass_practice_moving_pybullet_seed90/train.csv: 53 of 129 cells differ; first: row 1 (iteration=1) ep_mean_reward 0.0010546698928408959 -> 0.0010546698935448855; max |delta| 5.22e-06 (rel 1)
           pass_practice_moving_pybullet_seed90/eval.csv: 3 of 115 cells differ; first: row 1 (iteration=0) mean_reward 0.00033065142906728805 -> 0.00033065142913850517; max |delta| 3.23e-10 (rel 4.96e-07)
           pass_practice_moving_pybullet_seed90/fingerprint.json: final weights differ
           pass_practice_moving_pybullet_seed91/train.csv: 51 of 129 cells differ; first: row 1 (iteration=1) reward_mean 0.00015430179560387022 -> 0.00015430179520676673; max |delta| 2.33e-06 (rel 0.333)
           pass_practice_moving_pybullet_seed91/eval.csv: 3 of 115 cells differ; first: row 1 (iteration=0) mean_reward 0.0003307717671632192 -> 0.00033077176719607706; max |delta| 2.71e-09 (rel 8.42e-06)
           pass_practice_moving_pybullet_seed91/fingerprint.json: final weights differ
           eval_pass_practice_moving_pybullet_seed90.csv: 4 of 95 cells differ; first: row 1 (policy=ppo) mean_reward 0.0006517122023606497 -> 0.0006517136554782139; max |delta| 1.78e-09 (rel 3.83e-06)
           eval_pass_practice_moving_pybullet_seed90_per_run.csv: 4 of 240 cells differ; first: row 1 (policy=ppo) mean_reward 0.000981165716637052 -> 0.00098116590878358; max |delta| 2.71e-09 (rel 8.42e-06)
CHANGED    soccer_2v2_kickoff_pybullet  (final len_mean 135.25 -> 164.6)
           soccer_2v2_kickoff_pybullet_seed90/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           soccer_2v2_kickoff_pybullet_seed91/config.json: +shared.start.mirror_share=0.0; +shared.start.formation_share=0.0; +shared.start.formation_distance=1.0; +shared.start.formation_spacing=3.0; +shared.start.formation_ball_offset=0.5; ... (25 more)
           soccer_2v2_kickoff_pybullet_seed90/train.csv: 61 of 162 cells differ; first: row 1 (iteration=1) reward_mean -0.005340886190985576 -> -0.005340886165687504; max |delta| 47 (rel 1)
           soccer_2v2_kickoff_pybullet_seed90/eval.csv: 12 of 175 cells differ; first: row 3 (iteration=2) len_mean 145.2 -> 148.9; max |delta| 16.6 (rel 0.242)
           soccer_2v2_kickoff_pybullet_seed90/fingerprint.json: final weights differ
           soccer_2v2_kickoff_pybullet_seed91/train.csv: 55 of 162 cells differ; first: row 1 (iteration=1) reward_mean -0.006291672741016722 -> -0.0062916736509517224; max |delta| 2 (rel 0.66)
           soccer_2v2_kickoff_pybullet_seed91/eval.csv: 16 of 175 cells differ; first: row 2 (iteration=1) len_mean 141.2 -> 146.7; max |delta| 92.9 (rel 0.647)
           soccer_2v2_kickoff_pybullet_seed91/fingerprint.json: final weights differ
           eval_soccer_2v2_kickoff_pybullet_seed90.csv: 28 of 150 cells differ; first: row 1 (policy=ppo) len_mean 135.25 -> 164.6; max |delta| 30.8 (rel 1)
           eval_soccer_2v2_kickoff_pybullet_seed90_per_run.csv: 34 of 270 cells differ; first: row 1 (policy=ppo) len_mean 137.8 -> 140.7; max |delta| 92.9 (rel 1.49)
NEW        soccer_2v2_self_play_pybullet  (not in the record yet; freeze it with --update)
NEW        soccer_2v2_fouls_pybullet  (not in the record yet; freeze it with --update)

Summary: 10 changed, 2 new
```
