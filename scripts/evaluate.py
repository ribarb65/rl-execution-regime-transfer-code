"""Final evaluation: every trained policy and every baseline, in every regime, on shared markets.

Seed sets (paired: every method sees exactly the same markets):
  final: 100 market seeds 2,000,000..2,000,099, disjoint from training and learning curves
  curve: the 20 learning-curve seeds 1,000,000..1,000,019 (baselines only, so learning
         curves can be drawn against baselines on the same markets)

For each (policy or baseline) x test regime x seed set, one task writes:
  results/eval/episodes/<name>__<regime>__<seedset>.csv   one row per episode (tracked)
  results/eval/traj/<name>__<regime>__<seedset>.json      mean inventory path, action counts
Policies also record their critic's error against the realized return (value_bias,
value_bias_s0, value_mae; see value_errors). Resumable: existing task files are skipped.

    python scripts/evaluate.py --workers 8                 # all finished runs + baselines
    python scripts/evaluate.py --runs "results/runs/ppo_*" --n-seeds 5   # quick test
"""

import argparse
import glob
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

REGIMES = ["calm", "medium", "stressed"]
SEED_SETS = {"final": list(range(2_000_000, 2_000_100)),
             "curve": list(range(1_000_000, 1_000_020))}
METRICS = ["objective_per_share", "is_bps", "completion", "cost_per_share",
           "risk_per_share", "penalty_per_share", "executed", "steps"]
OUT = Path("results/eval")


def baseline_specs():
    from execrl.baselines import AC_KAPPA_T
    specs = [("twap", None)]
    specs += [(f"ac_{r}", AC_KAPPA_T[r]) for r in REGIMES]  # AC tuned for regime r
    specs += [(f"const_{a}", a) for a in range(6)]
    return specs


def make_value_fn(model, algo):
    """The trained critic's estimate of the return from a state.

    DQN: max_a Q(s, a), the value of the greedy policy it is evaluated with.
    PPO / A2C: V(s). Caveat: V estimates the stochastic training policy, while evaluation
    is deterministic, so part of any error is that mismatch, not critic error alone.
    """
    import torch

    pol = model.policy

    def value(obs):
        o, _ = pol.obs_to_tensor(obs)
        with torch.no_grad():
            v = pol.q_net(o).max() if algo == "dqn" else pol.predict_values(o)
        return float(v.squeeze())
    return value


def value_errors(preds, rewards):
    """Critic error against the realized return-to-go G_t, in cents per share.

    The return is -objective/100 (env reward scale), so 100 * (V_hat - G) is in cents per
    share; > 0 means the critic is optimistic (overestimates the return, as max-based
    Q-learning targets are known to do).
    """
    if not preds:
        return {"value_bias": np.nan, "value_bias_s0": np.nan, "value_mae": np.nan}
    G = np.cumsum(rewards[::-1])[::-1][:len(preds)]
    err = 100.0 * (np.asarray(preds) - G)
    return {"value_bias": float(err.mean()), "value_bias_s0": float(err[0]),
            "value_mae": float(np.abs(err).mean())}


SRANK_DELTA = 0.01  # Kumar et al. (2021): smallest k covering 99% of the singular-value mass


def srank(phi, delta=SRANK_DELTA):
    """Effective rank of a feature matrix (states x features)."""
    s = np.linalg.svd(np.asarray(phi, float), compute_uv=False)
    if s.sum() == 0:
        return 0
    return int(np.searchsorted(np.cumsum(s) / s.sum(), 1 - delta) + 1)


def penultimate(model, algo, states):
    """Penultimate-layer features (the inputs of the final linear layer), per head.

    DQN: the Q-network's last hidden layer. PPO / A2C: separate actor (pi) and critic (vf)
    MLPs, so both are returned.
    """
    import torch

    pol = model.policy
    with torch.no_grad():
        o, _ = pol.obs_to_tensor(np.asarray(states))
        if algo == "dqn":
            qn = pol.q_net
            return {"q": qn.q_net[:-1](qn.extract_features(o, qn.features_extractor)).numpy()}
        f = pol.extract_features(o)
        return {"pi": pol.mlp_extractor.forward_actor(f).numpy(),
                "vf": pol.mlp_extractor.forward_critic(f).numpy()}


def initial_model(cfg):
    """The run's network before training: rebuilt from its seed (SB3 seeds torch at
    construction, so the initial weights are reproduced exactly; checked against the
    step-0 point of the learning curve)."""
    import importlib.util

    from execrl import ExecutionEnv
    from stable_baselines3 import A2C, DQN, PPO
    spec = importlib.util.spec_from_file_location("train", Path(__file__).with_name("train.py"))
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    env = ExecutionEnv(**{k: tuple(v) if k == "regimes" else v
                          for k, v in cfg["env_kwargs"].items()})
    return {"dqn": DQN, "ppo": PPO, "a2c": A2C}[cfg["algo"]](
        "MlpPolicy", env, seed=cfg["seed"], device="cpu", verbose=0,
        **train.HYPERPARAMS[cfg["algo"]])


def representation_ranks(model, cfg, states):
    """srank of the penultimate features on the states the trained policy visits, for the
    trained network and for the same network at initialization (report, Appendix A)."""
    final = penultimate(model, cfg["algo"], states)
    init = penultimate(initial_model(cfg), cfg["algo"], states)
    return {head: {"init": srank(init[head]), "final": srank(final[head]),
                   "width": int(final[head].shape[1])} for head in final}


def run_task(task):
    import torch
    from execrl import ExecutionEnv
    from execrl.baselines import ac_shares, twap_shares

    torch.set_num_threads(1)
    kind, name, regime, seedset, n_seeds, meta, out = task
    OUT = Path(out)
    stem = f"{name}__{regime}__{seedset}"
    csv_path = OUT / "episodes" / f"{stem}.csv"
    if csv_path.exists():
        return stem, "skipped"

    if kind == "policy":
        from stable_baselines3 import A2C, DQN, PPO
        cfg = meta
        env = ExecutionEnv(regimes=tuple(cfg["env_kwargs"]["regimes"]),
                           observe_regime=cfg["env_kwargs"]["observe_regime"],
                           obs_mode=cfg["env_kwargs"]["obs_mode"])
        model = {"dqn": DQN, "ppo": PPO, "a2c": A2C}[cfg["algo"]].load(
            Path(cfg["run_dir"]) / "model.zip", device="cpu")
        act = lambda obs: int(model.predict(obs, deterministic=True)[0])  # noqa: E731
        value_fn = make_value_fn(model, cfg["algo"])
        shares_fn = None
        info_cols = dict(kind="policy", algo=cfg["algo"], obs_mode=cfg["env_kwargs"]["obs_mode"],
                         train_regimes="+".join(cfg["env_kwargs"]["regimes"]),
                         observe_regime=cfg["env_kwargs"]["observe_regime"], seed=cfg["seed"])
    else:
        env = ExecutionEnv(regimes=(regime,))
        param = meta
        act, value_fn = None, None
        if name == "twap":
            shares_fn = twap_shares
        elif name.startswith("ac_"):
            shares_fn = lambda e, k=param: ac_shares(e, k)  # noqa: E731
        else:  # constant action: same order size as the RL action
            shares_fn = None
            act = lambda obs, a=param: a  # noqa: E731
        info_cols = dict(kind="baseline", algo=name, obs_mode="", train_regimes="",
                         observe_regime=False, seed=-1)

    rows, trajs, actions, visited = [], [], np.zeros(6, dtype=int), []
    for ms in SEED_SETS[seedset][:n_seeds]:
        obs, _ = env.reset(options={"regime": regime, "market_seed": ms})
        inv, rewards, preds, done, info = [env.remaining / env.X0], [], [], False, {}
        while not done:
            if value_fn is not None:
                preds.append(value_fn(obs))  # critic's estimate of the return from here
                visited.append(obs)
            if act is not None:
                a = act(obs)
                actions[a] += 1
                obs, r, done, _, info = env.step(a)
            else:
                obs, r, done, _, info = env.step_shares(shares_fn(env))
            rewards.append(r)
            inv.append(env.remaining / env.X0)
        inv += [inv[-1]] * (env.N + 1 - len(inv))  # finished early: flat at the end
        trajs.append(inv)
        rows.append({"name": name, **info_cols, "test_regime": regime, "seedset": seedset,
                     "market_seed": ms, "return": float(np.sum(rewards)),
                     **{k: info[k] for k in METRICS}, **value_errors(preds, rewards)})

    import pandas as pd
    (OUT / "episodes").mkdir(parents=True, exist_ok=True)
    (OUT / "traj").mkdir(parents=True, exist_ok=True)
    ranks = representation_ranks(model, cfg, visited) if kind == "policy" else None
    (OUT / "traj" / f"{stem}.json").write_text(json.dumps({
        "name": name, "test_regime": regime, "seedset": seedset, "n": len(trajs),
        "mean_inventory": np.mean(trajs, axis=0).round(5).tolist(),
        "action_counts": actions.tolist(), "srank": ranks, "n_states": len(visited)}))
    pd.DataFrame(rows).to_csv(csv_path, index=False)  # written last: marks the task done
    return stem, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs/*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    tasks = []
    if not args.no_baselines:
        for name, param in baseline_specs():
            for regime in REGIMES:
                tasks.append(("baseline", name, regime, "final", args.n_seeds, param, args.out))
                tasks.append(("baseline", name, regime, "curve", min(20, args.n_seeds), param, args.out))
    n_runs = 0
    for run_dir in sorted(glob.glob(args.runs)):
        if not (Path(run_dir) / "model.zip").exists():
            continue  # still training
        cfg = json.loads((Path(run_dir) / "config.json").read_text())
        cfg["run_dir"] = run_dir
        n_runs += 1
        for regime in REGIMES:
            tasks.append(("policy", cfg["name"], regime, "final", args.n_seeds, cfg, args.out))
    print(f"{n_runs} finished runs, {len(tasks)} tasks, {args.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, (stem, status) in enumerate(pool.imap_unordered(run_task, tasks), 1):
            if status != "skipped":
                print(f"[{i}/{len(tasks)}] {stem}: {status} ({(time.time() - t0) / 60:.1f} min)",
                      flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
