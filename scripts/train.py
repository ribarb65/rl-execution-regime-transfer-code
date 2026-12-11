"""Train one RL execution agent (one algorithm x training regimes x seed) and log learning curves.

Every `--eval-every` environment steps the current policy is evaluated deterministically
on a fixed set of evaluation market seeds (disjoint in practice from the random training
seeds), in each training regime. Results go to <out>/<run_name>/:
    eval.csv     step, regime, market_seed, return, objective_per_share, is_bps, completion, ...
    model.zip    final policy
    config.json  everything needed to reproduce the run

Examples:
    python scripts/train.py --algo dqn --obs-mode paper --regimes calm --seed 0 --steps 150000
    python scripts/train.py --algo ppo --obs-mode augmented --regimes calm medium stressed --seed 1
"""

import argparse
import csv
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import A2C, DQN, PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402

from execrl import ExecutionEnv  # noqa: E402
from execrl.baselines import run_policy_episode  # noqa: E402

EVAL_SEEDS = list(range(1_000_000, 1_000_020))  # 20 fixed evaluation markets
GAMMA = 1.0  # finite-horizon, undiscounted objective (time is in the state)

HYPERPARAMS = {
    # Near SB3 defaults, adapted to ~200k steps of 60-step episodes; identical across regimes.
    "dqn": dict(learning_rate=1e-4, buffer_size=100_000, learning_starts=2_000, batch_size=64,
                train_freq=4, target_update_interval=2_000, exploration_fraction=0.2,
                exploration_final_eps=0.02, gamma=GAMMA),
    "ppo": dict(learning_rate=3e-4, n_steps=2_048, batch_size=64, n_epochs=10, gae_lambda=0.95,
                ent_coef=0.01, gamma=GAMMA),
    "a2c": dict(learning_rate=7e-4, n_steps=5, gae_lambda=1.0, ent_coef=0.01, gamma=GAMMA),
}
ALGOS = {"dqn": DQN, "ppo": PPO, "a2c": A2C}


def code_version():
    """Git commit of the code, and whether tracked code differs from it (results ignored)."""
    import subprocess

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no", "--",
                "src", "scripts", "tests", "pyproject.toml", "requirements-lock.txt")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(dirty)}


def run_name(algo, obs_mode, regimes, observe_regime, seed):
    tag = "+".join(regimes) if len(regimes) < 3 else "all"
    return f"{algo}_{obs_mode}_{tag}{'_obsreg' if observe_regime else ''}_s{seed}"


class PeriodicEval(BaseCallback):
    def __init__(self, eval_env, regimes, every, path):
        super().__init__()
        self.eval_env, self.regimes, self.every, self.path = eval_env, regimes, every, path
        self.next_eval = 0
        self.t0 = time.time()
        with open(path, "w", newline="") as fh:
            csv.writer(fh).writerow(["step", "wall_s", "regime", "market_seed", "return",
                                     "objective_per_share", "is_bps", "completion",
                                     "cost_per_share", "risk_per_share", "penalty_per_share"])

    def _evaluate(self):
        act = lambda obs: int(self.model.predict(obs, deterministic=True)[0])  # noqa: E731
        rows = []
        for regime in self.regimes:
            for ms in EVAL_SEEDS:
                m = run_policy_episode(self.eval_env, act, regime, ms)
                rows.append([self.num_timesteps, round(time.time() - self.t0, 1), regime, ms,
                             m["return"], m["objective_per_share"], m["is_bps"], m["completion"],
                             m["cost_per_share"], m["risk_per_share"], m["penalty_per_share"]])
        with open(self.path, "a", newline="") as fh:
            csv.writer(fh).writerows(rows)
        obj = np.mean([r[5] for r in rows])
        print(f"[{self.num_timesteps:>7}] objective/share {obj:8.1f}  "
              f"completion {np.mean([r[7] for r in rows]):.3f}", flush=True)

    def _on_training_start(self):
        self._evaluate()
        self.next_eval = self.every

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.every
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=ALGOS, required=True)
    ap.add_argument("--regimes", nargs="+", default=["calm"])
    ap.add_argument("--observe-regime", action="store_true")
    ap.add_argument("--obs-mode", choices=["paper", "augmented"], default="paper")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--out", default="results/runs")
    args = ap.parse_args()

    torch.set_num_threads(1)
    name = run_name(args.algo, args.obs_mode, args.regimes, args.observe_regime, args.seed)
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    env_kwargs = dict(regimes=tuple(args.regimes), observe_regime=args.observe_regime,
                      obs_mode=args.obs_mode)
    config = dict(vars(args), name=name, hyperparams=HYPERPARAMS[args.algo],
                  env_kwargs=env_kwargs, eval_seeds=EVAL_SEEDS, **code_version())
    (out / "config.json").write_text(json.dumps(config, indent=2))

    env = Monitor(ExecutionEnv(**env_kwargs))
    env.reset(seed=args.seed)  # seeds the training market-seed stream
    eval_env = ExecutionEnv(**env_kwargs)
    model = ALGOS[args.algo]("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
                             **HYPERPARAMS[args.algo])
    t0 = time.time()
    model.learn(total_timesteps=args.steps,
                callback=PeriodicEval(eval_env, args.regimes, args.eval_every, out / "eval.csv"))
    model.save(out / "model.zip")
    print(f"done {name} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
