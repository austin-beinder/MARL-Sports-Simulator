# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-10-18
# Author:  Austin Beinder
# Usage:
#   - 2026-10-18: Generated this entire file: watch a trained policy (or a
#     scripted baseline) play keep-away in the PyBullet GUI in real time, with
#     --start free|possession to force the start type.
#   - 2026-11-23: Soccer games end with who scored, not "red got the ball";
#     the --baseline help lists every scenario's baselines. (Austin Beinder)
#   - 2026-11-25: Citation cleanup (backlog task 9): dropped the Prompt summary
#     and Human review lines; one Usage entry per PR, oldest first; no behaviour
#     change. (JC Stinson III)
#   - 2026-12-05: Self-play: a learned-red checkpoint plays red itself (through
#     the mirror) unless --scripted-red; --red-from plays red from another
#     checkpoint, any soccer run with n_blue = n_red.
# ==============================================================================
### AI GENERATED
"""Watch a policy play keep-away in the PyBullet GUI, in real time.

    python scripts/watch.py runs/keepaway_1v1_pybullet_seed0             # newest checkpoint
    python scripts/watch.py runs/keepaway_1v1_pybullet_seed0 --episodes 5 --seed 3
    python scripts/watch.py runs/.../checkpoints/iter_00100.pt --deterministic
    python scripts/watch.py --baseline flee                              # a scripted policy
    python scripts/watch.py runs/keepaway_1v1_pybullet_seed0 --start free  # always a loose ball
    python scripts/watch.py runs/curriculum_soccer_1v1_pybullet_seed0/05_self_play  # vs itself
    python scripts/watch.py runs/.../05_self_play --scripted-red         # vs the dribbling red
    python scripts/watch.py runs/.../05_self_play --red-from runs/.../04_two_v_two  # vs an older actor

A run directory plays its newest checkpoint (``final.pt`` if training finished, else the
highest ``iter_*.pt``), so it also works while that run is still training. Self-play
(2026-12-05): a run whose red is learned plays red with the same actor, seeing the game from
red's side (``--scripted-red`` plays the scripted red instead), and ``--red-from`` plays red from
another run or checkpoint (soccer, with as many blues as reds). The game is
always shown in PyBullet, whichever env the run trained on. Every episode prints its seed,
so ``--seed`` can replay it exactly.
"""

from __future__ import annotations

import argparse
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from marl.baselines import baselines_for, make_baseline
from marl.common.config import Config, load_config, with_overrides
from marl.envs import make_env
from marl.rl.checkpoint import load_actor
from marl.rl.evaluate import Policy, RedPolicy, actor_policy, red_policy  # AI GENERATED (red)

_ITER = re.compile(r"iter_(\d+)\.pt")


def latest_checkpoint(run_dir: Path) -> Path:
    """``final.pt`` if the run finished, else the highest-numbered ``iter_*.pt``."""
    ckpt_dir = run_dir / "checkpoints"
    if (ckpt_dir / "final.pt").is_file():
        return ckpt_dir / "final.pt"
    iters = [(int(m.group(1)), p) for p in ckpt_dir.glob("iter_*.pt") if (m := _ITER.fullmatch(p.name))]
    if not iters:
        raise FileNotFoundError(f"no checkpoints in {ckpt_dir} yet (one is saved every run.eval_every iterations)")
    return max(iters)[1]


def watch_episodes(
    env, policy: Policy, seeds: Sequence[int], cfg: Config, *, speed: float = 1.0,
    log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep,
    red: RedPolicy | None = None,  # AI GENERATED (2026-12-05)
) -> list[dict]:
    """Play one episode per seed, paced to ``speed`` x real time (``inf`` = no pacing).
    ``red`` (2026-12-05) plays a learned red; without it a learned-red config plays the scripted
    red (``rl.self_play.scripted_policy``)."""
    dt = cfg.shared.dt_control / speed
    max_steps = cfg.shared.max_episode_steps
    ### AI GENERATED (2026-12-05)
    options = cfg.shared.start.to_reset_options()
    if red is None and cfg.shared.soccer.red_policy == "learned":
        options["red_policy"] = cfg.rl.self_play.scripted_policy
    ### END AI GENERATED
    results = []
    for seed in seeds:
        torch.manual_seed(seed)  # a stochastic policy replays exactly with the same --seed
        s, _ = env.reset(seed=int(seed), options=options)  # AI GENERATED (2026-12-05: options)
        start = "blue has the ball" if any(b["has_possession"] for b in s["blue"]) else "loose ball"
        while True:
            t0 = time.perf_counter()
            with torch.no_grad():
                actions = policy(s)
                if red is not None:  # AI GENERATED (2026-12-05)
                    actions["red"] = red(s)
            s, terminated, truncated, info = env.step(actions)
            if terminated or truncated:
                break
            sleep(max(0.0, dt - (time.perf_counter() - t0)))
        seconds = s["step"] * cfg.shared.dt_control
        ending = "red got the ball" if terminated else "blue survived the whole episode"
        ### AI GENERATED (2026-11-23: soccer ends on a goal, or a draw)
        if cfg.shared.scenario == "soccer":
            goal = next((e for e in info["events"] if e["type"] == "goal"), None)
            if goal is None:
                ending = "no goal: a draw"
            else:
                how = "carried in" if goal["carried"] else "kicked in"
                own = ", an own goal" if goal["own_goal"] else ""
                ending = f"{goal['team']} scored ({how}{own})"
        ### END AI GENERATED
        log(f"[watch] seed {seed}: {start} -> {ending} after {s['step']}/{max_steps} steps ({seconds:.1f} s)")
        results.append({"seed": int(seed), "steps": s["step"], "terminated": terminated, "truncated": truncated})
        sleep(1.0 / speed if np.isfinite(speed) else 0.0)  # a beat before the next kickoff
    return results


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Watch a trained policy (or a baseline) play keep-away in the PyBullet GUI.")
    ap.add_argument("run", nargs="?", type=Path, help="run directory (plays its newest checkpoint) or a .pt checkpoint")
    ap.add_argument("--checkpoint", help="checkpoint name inside the run, e.g. iter_00100.pt (default: newest)")
    ap.add_argument("--baseline", help="watch a scripted policy instead of a checkpoint: random, still, "
                         "flee (keep-away), oracle (goto_target) or dribble (soccer)")  # AI GENERATED
    ap.add_argument("--config", type=Path, default=Path("configs/keepaway_1v1.toml"),
                    help="config for --baseline (a checkpoint carries its own)")
    ap.add_argument("--episodes", type=int, default=1, help="games to play (default 1)")
    ap.add_argument("--seed", type=int, help="seed of the first game; the rest follow (default: random)")
    ap.add_argument("--start", choices=("free", "possession"),
                    help="force the start: a loose ball, or blue holding it (default: either, by seed)")
    ap.add_argument("--deterministic", action="store_true", help="play the Beta-mean action instead of sampling")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed, 1 = real time (default 1)")
    ap.add_argument("--debug", action="store_true", help="turn on the sim's collision prints")
    ### AI GENERATED (2026-12-05: self-play)
    ap.add_argument("--red-from", type=Path, metavar="RUN_OR_CHECKPOINT",
                    help="soccer: red is this run's newest (or this checkpoint's) actor, seeing the "
                         "game from its side (default for a self-play run: the same actor)")
    ap.add_argument("--scripted-red", action="store_true",
                    help="a self-play run plays the scripted red instead of itself")
    ### END AI GENERATED
    args = ap.parse_args(argv)

    if (args.run is None) == (args.baseline is None):
        ap.error("give a run directory / checkpoint, or --baseline NAME (not both)")
    if args.episodes < 1 or args.speed <= 0:
        ap.error("--episodes must be >= 1 and --speed > 0")

    torch.set_num_threads(1)
    if args.baseline is not None:
        cfg = load_config(args.config)
        if args.baseline not in baselines_for(cfg.shared.scenario):
            ap.error(f"--baseline must be one of {baselines_for(cfg.shared.scenario)}")
        policy = make_baseline(args.baseline, cfg.shared, seed=args.seed or 0)
        what = f"baseline '{args.baseline}'"
    else:
        if args.run.suffix == ".pt":
            ckpt = args.run
        elif args.checkpoint:
            ckpt = args.run / "checkpoints" / args.checkpoint
        else:
            ckpt = latest_checkpoint(args.run)
        cfg, actor, featurizer = load_actor(ckpt)
        policy = actor_policy(actor, featurizer, deterministic=args.deterministic)
        what = f"{ckpt} ({'deterministic' if args.deterministic else 'stochastic'}, trained on {cfg.run.env})"

    ### AI GENERATED (2026-12-05: who plays red)
    red = None
    if args.red_from is not None and args.scripted_red:
        ap.error("give --red-from or --scripted-red, not both")
    if args.red_from is not None:
        if cfg.shared.scenario != "soccer" or cfg.shared.n_blue != cfg.shared.n_red:
            ap.error("--red-from needs a soccer run with as many blues as reds")
        red_ckpt = args.red_from if args.red_from.suffix == ".pt" else latest_checkpoint(args.red_from)
        red_cfg, red_actor, red_featurizer = load_actor(red_ckpt)
        if (red_cfg.shared.n_blue, red_cfg.shared.n_red) != (cfg.shared.n_blue, cfg.shared.n_red):
            ap.error(f"--red-from {red_ckpt} plays {red_cfg.shared.n_blue}v{red_cfg.shared.n_red}, "
                     f"this game is {cfg.shared.n_blue}v{cfg.shared.n_red}")
        red = red_policy(red_actor, red_featurizer, deterministic=args.deterministic)
        if cfg.shared.soccer.red_policy != "learned":  # e.g. a scripted-red run against a newer actor
            cfg = with_overrides(cfg, {"shared": {"soccer": {"red_policy": "learned"}},
                                       "rl": {"self_play": {"mode": "frozen"}}})
        what += f", red: {red_ckpt}"
    elif (cfg.shared.soccer.red_policy == "learned" and not args.scripted_red
          and args.baseline is None):  # a baseline plays the scripted red
        red = red_policy(actor, featurizer, deterministic=args.deterministic)
        what += ", red: the same actor"
    ### END AI GENERATED

    if args.start is not None:  # start_mix is the chance of a possession start (ICD §9)
        cfg = with_overrides(cfg, {"shared": {"start": {"start_mix": 0.0 if args.start == "free" else 1.0}}})
    first = args.seed if args.seed is not None else int(np.random.default_rng().integers(0, 2**31 - 1 - args.episodes))
    seeds = range(first, first + args.episodes)
    env = make_env(with_overrides(cfg, {"run": {"env": "pybullet"}}), render=True, print_collisions=args.debug)
    print(f"[watch] {what}: {args.episodes} game(s) at {args.speed:g}x; close the window or Ctrl+C to stop")

    import pybullet  # only for its error type: closing the GUI window makes the next call raise it

    try:
        watch_episodes(env, policy, seeds, cfg, speed=args.speed, red=red)  # AI GENERATED (red)
    except (KeyboardInterrupt, pybullet.error):
        print("[watch] stopped")
    finally:
        env.close()
    return 0
### END AI GENERATED
