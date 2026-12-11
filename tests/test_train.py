# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-10-11
# Author:  JC Stinson III (LifeHackerIII)
# Usage:
#   - 2026-10-11: Generated this entire file: end-to-end tests of the training
#     loop on tiny configs (outputs, checkpoint reload, determinism,
#     evaluation isolation, the same eval seeds for every training seed,
#     output-directory safety, --set parsing, the CLI script).
#   - 2026-10-14: Added tests for the train.csv shaping column and for enabling
#     a shaping term with --set (the PBRS pilot's command line). The
#     run_episodes spy now passes the new optional on_step argument through.
#   - 2026-10-31: Added a test that training prints a progress line for every
#     iteration (backlog task 1: the old ~50-line throttle was removed).
#   - 2026-11-01: Pinned run.env = "mock" in every test config: PyBullet is the
#     default now, and these test the training loop, not the physics (task 3).
#   - 2026-11-24: A test for rl.ppo.lr_decay = "linear". (Austin Beinder)
#   - 2026-11-25: Citation cleanup (backlog task 9): dropped the Prompt summary
#     and Human review lines; added the module docstring; no behaviour change.
#   - 2026-12-09: A test for rl.ppo.lr_decay_steps and rl.ppo.lr_floor.
#     (Austin Beinder)
# ==============================================================================
"""End-to-end tests of the training loop (marl/rl/train.py) on tiny configs.

The outputs, checkpoint reload, determinism, evaluation isolation, the same eval seeds for every
training seed, output-directory safety, --set parsing, the shaping column in train.csv, and the
CLI script.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import marl.rl.evaluate as evaluate_mod
from marl.common.config import ShapingTerm, config_from_dict, load_config, with_overrides
from marl.rl.checkpoint import load_actor, load_checkpoint
from marl.rl.networks import MOVE
from marl.rl.train import parse_overrides, train

ROOT = Path(__file__).resolve().parents[1]
TINY = {
    "shared": {"scenario": "goto_target", "n_red": 0, "max_episode_steps": 20},
    "rl": {"reward": {"base": "goto_target"}, "ppo": {"rollout_steps": 64, "num_minibatches": 4, "update_epochs": 2}},
    # The mock, not the default PyBullet: these test the training loop, and the mock is fast (task 3).
    "run": {"total_steps": 256, "eval_every": 2, "eval_episodes": 3, "env": "mock"},
}
TIMING = {"sps", "wall_time_s"}


def tiny(**run):
    data = json.loads(json.dumps(TINY))
    data["run"] |= run
    return config_from_dict(data)


def quiet(_msg):
    pass


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def strip_timing(table):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in table]


def test_outputs_and_checkpoint_reload(tmp_path):
    cfg = tiny()
    res = train(cfg, tmp_path / "run", log=quiet)
    out = res.out_dir
    assert config_from_dict(json.loads((out / "config.json").read_text())) == cfg
    tr = rows(out / "train.csv")
    assert [int(r["iteration"]) for r in tr] == [1, 2, 3, 4]
    assert [int(r["env_steps"]) for r in tr] == [64, 128, 192, 256]
    ev = rows(out / "eval.csv")
    assert [(int(r["iteration"]), r["mode"]) for r in ev] == [
        (0, "stochastic"), (2, "stochastic"), (4, "stochastic"), (4, "deterministic")
    ]
    ckpts = sorted(p.name for p in (out / "checkpoints").iterdir())
    assert ckpts == ["final.pt", "iter_00002.pt", "iter_00004.pt"]
    assert load_checkpoint(out / "checkpoints" / "final.pt")["env_steps"] == 256

    _, actor, _ = load_actor(out / "checkpoints" / "final.pt")
    obs = torch.randn(5, actor.trunk[0].in_features)
    for name in ("concentration1", "concentration0"):
        torch.testing.assert_close(
            getattr(actor.distributions(obs)[MOVE], name), getattr(res.actor.distributions(obs)[MOVE], name)
        )
    assert res.final_eval["mode"] == "stochastic" and res.final_eval_deterministic["mode"] == "deterministic"


def test_progress_line_every_iteration(tmp_path):
    # 100 iterations: enough that the old throttle (every n_iters // 50) would have skipped half.
    data = json.loads(json.dumps(TINY))
    data["rl"]["ppo"] |= {"rollout_steps": 8, "num_minibatches": 2}
    data["run"] |= {"total_steps": 800, "eval_every": 1000}
    lines = []
    train(config_from_dict(data), tmp_path / "run", log=lines.append)
    printed = [int(line.split()[1].split("/")[0]) for line in lines if line.startswith("it ")]
    assert printed == list(range(1, 101))


def test_same_seed_same_run(tmp_path):
    a = train(tiny(), tmp_path / "a", log=quiet)
    b = train(tiny(), tmp_path / "b", log=quiet)
    assert strip_timing(rows(a.out_dir / "train.csv")) == strip_timing(rows(b.out_dir / "train.csv"))
    assert rows(a.out_dir / "eval.csv") == rows(b.out_dir / "eval.csv")
    for pa, pb in zip(a.actor.parameters(), b.actor.parameters()):
        assert torch.equal(pa, pb)
    c = train(tiny(seed=1), tmp_path / "c", log=quiet)
    assert strip_timing(rows(c.out_dir / "train.csv")) != strip_timing(rows(a.out_dir / "train.csv"))


def test_evaluation_never_changes_training(tmp_path):
    # Evaluating every iteration vs. only at the end: identical training (RNG and env isolation).
    often = train(tiny(eval_every=1), tmp_path / "often", log=quiet)
    rarely = train(tiny(eval_every=4), tmp_path / "rarely", log=quiet)
    assert strip_timing(rows(often.out_dir / "train.csv")) == strip_timing(rows(rarely.out_dir / "train.csv"))
    for pa, pb in zip(often.actor.parameters(), rarely.actor.parameters()):
        assert torch.equal(pa, pb)


def test_every_training_seed_is_evaluated_on_the_same_episodes(tmp_path, monkeypatch):
    seen = []
    real = evaluate_mod.run_episodes

    def spy(env, policy, cfg, reward_fn, seeds, *rest):
        seen.append(list(seeds))
        return real(env, policy, cfg, reward_fn, seeds, *rest)

    monkeypatch.setattr(evaluate_mod, "run_episodes", spy)
    train(tiny(seed=0, total_steps=64), tmp_path / "s0", log=quiet)
    train(tiny(seed=1, total_steps=64), tmp_path / "s1", log=quiet)
    assert len(seen) == 6 and all(s == seen[0] for s in seen)


def test_keepaway_run_works(tmp_path):
    cfg = config_from_dict({
        "rl": {"ppo": {"rollout_steps": 64, "num_minibatches": 4, "update_epochs": 1}},
        "run": {"total_steps": 128, "eval_every": 2, "eval_episodes": 2, "env": "mock"},
    })
    res = train(cfg, tmp_path / "ka", log=quiet)
    assert res.final_eval["episodes"] == 2 and res.final_eval["len_mean"] > 0


def test_shaping_column_in_train_csv(tmp_path):
    def run(name, shaping):
        cfg = config_from_dict({
            "shared": {"start": {"start_mix": 0.0}},  # free-ball starts: the ball is loose at first
            "rl": {"reward": {"shaping": shaping}, "ppo": {"rollout_steps": 64, "num_minibatches": 4, "update_epochs": 1}},
            "run": {"total_steps": 128, "eval_every": 2, "eval_episodes": 2, "env": "mock"},
        })
        return train(cfg, tmp_path / name, log=quiet).out_dir

    plain = run("plain", [])
    shaped = run("shaped", [{"name": "pbrs_ball_acquisition", "enabled": True, "coef": 1.0}])
    assert all(float(r["reward_shaping_mean_unscaled"]) == 0.0 for r in rows(plain / "train.csv"))
    tr = rows(shaped / "train.csv")
    assert any(float(r["reward_shaping_mean_unscaled"]) != 0.0 for r in tr)
    for r in tr:  # survival base = 1 per step: the column is exactly the rest of the reward
        assert float(r["reward_shaping_mean_unscaled"]) == pytest.approx(float(r["reward_mean_unscaled"]) - 1.0, abs=1e-5)
    # Evaluation reports the task reward only (survival: 1 per step), shaping or not.
    assert all(float(r["mean_reward"]) == 1.0 for r in rows(shaped / "eval.csv"))


### AI GENERATED (2026-11-24: rl.ppo.lr_decay)
def test_linear_lr_decay(tmp_path):
    # 256 steps / 64 = 4 iterations: lr, 3/4 lr, 1/2 lr, 1/4 lr
    cfg = with_overrides(tiny(), {"rl": {"ppo": {"lr_decay": "linear"}}})
    res = train(cfg, tmp_path / "decay", log=quiet)
    lr = cfg.rl.ppo.lr
    assert [float(r["lr"]) for r in rows(res.out_dir / "train.csv")] == pytest.approx(
        [lr, 0.75 * lr, 0.5 * lr, 0.25 * lr])
    # The optimizers really ran at the last lr (it's saved with their state)
    ckpt = load_checkpoint(res.out_dir / "checkpoints" / "final.pt")
    for opt in ("actor_opt", "critic_opt"):
        assert ckpt[opt]["param_groups"][0]["lr"] == pytest.approx(0.25 * lr)
    # The default keeps the lr constant and train.csv has no lr column
    plain = train(tiny(), tmp_path / "plain", log=quiet).out_dir
    assert "lr" not in rows(plain / "train.csv")[0]
    assert load_checkpoint(plain / "checkpoints" / "final.pt")["actor_opt"]["param_groups"][0]["lr"] == lr
    with pytest.raises(ValueError, match="lr_decay"):
        with_overrides(tiny(), {"rl": {"ppo": {"lr_decay": "cosine"}}})
### END AI GENERATED


### AI GENERATED (2026-12-09: rl.ppo.lr_decay_steps, rl.ppo.lr_floor)
def test_lr_decay_over_set_steps_to_a_floor(tmp_path):
    # 4 iterations of 64 steps; the decay takes 2 of them (128 steps) and ends at 0.2 lr, then holds
    cfg = with_overrides(tiny(), {"rl": {"ppo": {"lr_decay": "linear", "lr_decay_steps": 128,
                                                 "lr_floor": 0.2}}})
    res = train(cfg, tmp_path / "decay", log=quiet)
    lr = cfg.rl.ppo.lr
    assert [float(r["lr"]) for r in rows(res.out_dir / "train.csv")] == pytest.approx(
        [lr, 0.6 * lr, 0.2 * lr, 0.2 * lr])
    ckpt = load_checkpoint(res.out_dir / "checkpoints" / "final.pt")
    assert ckpt["actor_opt"]["param_groups"][0]["lr"] == pytest.approx(0.2 * lr)
    # A floor alone: the whole run, down to 0.2 lr (lr, 0.8, 0.6, 0.4 of the way)
    floor = with_overrides(tiny(), {"rl": {"ppo": {"lr_decay": "linear", "lr_floor": 0.2}}})
    res = train(floor, tmp_path / "floor", log=quiet)
    assert [float(r["lr"]) for r in rows(res.out_dir / "train.csv")] == pytest.approx(
        [lr, 0.8 * lr, 0.6 * lr, 0.4 * lr])
    for bad, match in [({"lr_decay_steps": 128}, "need"), ({"lr_floor": 0.1}, "need"),
                       ({"lr_decay": "linear", "lr_floor": 1.0}, "lr_floor"),
                       ({"lr_decay": "linear", "lr_decay_steps": -1}, "lr_decay_steps")]:
        with pytest.raises(ValueError, match=match):
            with_overrides(tiny(), {"rl": {"ppo": bad}})
### END AI GENERATED


def test_set_can_enable_a_shaping_term():
    # The PBRS pilot's command line: the whole shaping list as one TOML array of inline tables.
    over = parse_overrides(['rl.reward.shaping=[{name = "pbrs_ball_acquisition", enabled = true, coef = 2}]'])
    cfg = with_overrides(load_config(ROOT / "configs" / "keepaway_1v1.toml"), over)
    assert cfg.rl.reward.shaping == (ShapingTerm("pbrs_ball_acquisition", True, 2.0),)


def test_output_directory_safety(tmp_path):
    out = tmp_path / "run"
    train(tiny(total_steps=64), out, log=quiet)
    with pytest.raises(FileExistsError, match="--overwrite"):
        train(tiny(total_steps=64), out, log=quiet)
    train(tiny(total_steps=64), out, overwrite=True, log=quiet)  # replaces the run's own files
    (out / "notes.txt").write_text("keep me")
    with pytest.raises(FileExistsError, match="refusing"):
        train(tiny(total_steps=64), out, overwrite=True, log=quiet)
    assert (out / "notes.txt").read_text() == "keep me"  # never deletes unrecognized files


def test_parse_overrides():
    got = parse_overrides(
        ["shared.red_max_speed=1.6", "rl.critic_input=local", "rl.ppo.hidden_sizes=[32, 32]", "run.seed=3", "rl.kick_enabled=false"]
    )
    assert got == {
        "shared": {"red_max_speed": 1.6},
        "rl": {"critic_input": "local", "ppo": {"hidden_sizes": [32, 32]}, "kick_enabled": False},
        "run": {"seed": 3},
    }
    for bad in ["no_equals_sign", "=3", "a..b=1"]:
        with pytest.raises(ValueError):
            parse_overrides([bad])


def test_cli_script(tmp_path):
    out = tmp_path / "cli"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(ROOT / "configs" / "goto_target.toml"),
        "--env", "mock", "--out-dir", str(out), "--total-steps", "128",
        "--set", "rl.ppo.rollout_steps=64", "--set", "rl.ppo.num_minibatches=4", "--set", "rl.ppo.update_epochs=1",
        "--set", "run.eval_episodes=2", "--set", "shared.max_episode_steps=20",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)  # cwd elsewhere: the script finds marl
    assert r.returncode == 0, r.stderr
    assert "[train] done" in r.stdout
    assert len(rows(out / "train.csv")) == 2
