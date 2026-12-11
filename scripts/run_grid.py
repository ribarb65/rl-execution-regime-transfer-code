"""Launch the experiment grid: one independent process per run, `--workers` at a time.

Studies, in priority order (runs are launched in this order, so if time runs out the
most important ones exist):
  1. algorithms: DQN (Hafsi & Vittori) vs PPO, A2C, with the paper's state,
     one specialist per regime (calm / medium / stressed)
  2. state:      same algorithms and specialists, with the augmented state
  3. generalists (all regimes): paper state (blind), augmented state (infers regime),
     paper state + regime label (oracle)
Each condition is trained with `--seeds` seeds. Every specialist is later evaluated in
every regime, which gives the transfer matrix.

Resumable: a run whose model.zip exists is skipped. Logs: <out>/<run>/train.log.
Watchdog: a run whose log has not changed for --stall-minutes is killed and retried
(--retries times); training logs every 10k steps (about 5 min under 8 workers).
--no-new-after HH:MM: runs not started by then are deferred (for a planned shutdown).

    python scripts/run_grid.py --studies 1 2 3 --seeds 0 1 2 --steps 150000 --workers 8
    python scripts/run_grid.py --dry-run          # list the runs without launching
"""

import argparse
import itertools
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ALGOS = ["dqn", "ppo", "a2c"]
REGIMES = ["calm", "medium", "stressed"]


def build_runs(studies, seeds):
    runs = []  # (study, algo, obs_mode, regimes, observe_regime, seed)
    for seed, algo in itertools.product(seeds, ALGOS):  # seed-major: early seeds finish first
        if 1 in studies:
            runs += [(1, algo, "paper", [r], False, seed) for r in REGIMES]
    for seed, algo in itertools.product(seeds, ALGOS):
        if 2 in studies:
            runs += [(2, algo, "augmented", [r], False, seed) for r in REGIMES]
    for seed, algo in itertools.product(seeds, ALGOS):
        if 3 in studies:
            runs += [(3, algo, "paper", REGIMES, False, seed),
                     (3, algo, "augmented", REGIMES, False, seed),
                     (3, algo, "paper", REGIMES, True, seed)]
    return runs


def name_of(algo, obs_mode, regimes, observe_regime, seed):
    tag = "+".join(regimes) if len(regimes) < 3 else "all"
    return f"{algo}_{obs_mode}_{tag}{'_obsreg' if observe_regime else ''}_s{seed}"


def too_late(no_new_after):
    if not no_new_after:
        return False
    h, m = map(int, no_new_after.split(":"))
    now = time.localtime()
    return (now.tm_hour, now.tm_min) >= (h, m)


def train_once(cmd, log_path, stall_s):
    """Run one training process; kill it if its log stops changing for stall_s seconds."""
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(30)
            if proc.poll() is None and time.time() - log_path.stat().st_mtime > stall_s:
                proc.kill()
                proc.wait()
                return "STALLED"
    return "ok" if proc.returncode == 0 else f"FAILED rc={proc.returncode}"


def launch(run, steps, out, python, stall_min=25, retries=1, no_new_after=None):
    study, algo, obs_mode, regimes, obsreg, seed = run
    name = name_of(algo, obs_mode, regimes, obsreg, seed)
    run_dir = Path(out) / name
    if (run_dir / "model.zip").exists():
        return name, "skipped (done)"
    if too_late(no_new_after):
        return name, "deferred"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [python, "-W", "ignore", "scripts/train.py", "--algo", algo, "--obs-mode", obs_mode,
           "--regimes", *regimes, "--seed", str(seed), "--steps", str(steps), "--out", out]
    if obsreg:
        cmd.append("--observe-regime")
    for attempt in range(retries + 1):
        if attempt and too_late(no_new_after):
            status = "STALLED (retry deferred)"
            break
        t0 = time.time()
        log_path = run_dir / ("train.log" if attempt == 0 else f"train_retry{attempt}.log")
        status = train_once(cmd, log_path, stall_min * 60)
        print(f"{time.strftime('%H:%M:%S')} study {study} {name}: {status}"
              f"{f' (attempt {attempt + 1})' if attempt else ''} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        if status != "STALLED":
            break
    return name, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stall-minutes", type=float, default=25)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--no-new-after", default=None, help="HH:MM local time")
    ap.add_argument("--skip", nargs="*", default=[], help="run names not to launch "
                    "(e.g. a run that hangs reproducibly)")
    args = ap.parse_args()

    runs = [r for r in build_runs(set(args.studies), args.seeds) if name_of(*r[1:]) not in args.skip]
    print(f"{len(runs)} runs, {args.workers} workers, {args.steps} steps each", flush=True)
    if args.dry_run:
        for r in runs:
            print(f"study {r[0]}: {name_of(*r[1:])}")
        return
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda r: launch(r, args.steps, args.out, sys.executable,
                                                 args.stall_minutes, args.retries,
                                                 args.no_new_after), runs))
    failed = [n for n, s in results if s.startswith(("FAILED", "STALLED"))]
    deferred = sum(s == "deferred" for _, s in results)
    print(f"finished: {len(results) - len(failed) - deferred} ok/skipped, {deferred} deferred, "
          f"{len(failed)} failed {failed}", flush=True)


if __name__ == "__main__":
    main()
