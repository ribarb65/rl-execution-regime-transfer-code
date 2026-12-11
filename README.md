# Do RL Execution Policies Transfer Across Market Regimes?

Source code for the INF8250AE (Fall 2026) project report. It trains DQN, PPO and A2C
execution agents in the ABIDES market simulator under three volatility regimes, evaluates
every policy and baseline in every regime, and regenerates the report's tables and figures.

## Contents

```
setup_env.sh           builds the environment (Python 3.10 venv + patched ABIDES)
requirements-lock.txt  pinned dependency versions
pyproject.toml         installs the package in src/
patches/               ABIDES upstream commit and the patch applied to it
src/execrl/            Gymnasium execution environment, regimes, baselines (TWAP, Almgren-Chriss)
scripts/run_grid.py    launches all 81 training runs (calls train.py)
scripts/train.py       trains one agent (algorithm x state x training regimes x seed)
scripts/evaluate.py    final evaluation of every policy and baseline in every regime
scripts/analyze.py     statistics, tables and figures of the report
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and git (macOS or Linux). `analyze.py` typesets
figure text with LaTeX, so a LaTeX installation is needed for the last step.

```bash
git clone https://github.com/ribarb65/rl-execution-regime-transfer-code.git
cd rl-execution-regime-transfer-code
./setup_env.sh            # installs Python 3.10, clones ABIDES at the pinned commit, applies the patch
source .venv/bin/activate
```

The patch makes ABIDES run on Python 3.10 and Apple Silicon: the `ray` import becomes optional
(it is only used for RLlib registration), and the `pomegranate` order-size mixture is replaced
by an equivalent numpy sampler (same distribution, different random stream from upstream).

## Reproduce the report

Run from the repository root:

```bash
python scripts/run_grid.py --workers 8     # 81 runs, 150k steps each -> results/runs/
python scripts/evaluate.py --workers 8     # 100 shared markets per regime -> results/eval/
python scripts/analyze.py                  # -> results/summary/, report/tables/, report/figures/
```

Compute: one run takes about one hour with 8 runs in parallel, so the grid takes about
11 hours on 8 cores. Training and evaluation can be resumed: finished
runs and evaluation files are skipped. `python scripts/run_grid.py --dry-run` lists the runs.
In our grid, A2C / stressed / seed 2 (`a2c_paper_stressed_s2`) stalled in the simulator twice;
the launcher's watchdog kills and retries stalled runs, and the report uses two seeds for that cell.

Quick check (a few minutes):

```bash
python scripts/train.py --algo ppo --obs-mode paper --regimes calm --seed 0 --steps 10000 --out smoke_runs
python scripts/evaluate.py --runs "smoke_runs/*" --n-seeds 5 --no-baselines --out smoke_eval
```

All randomness is seeded: training seeds 0-2, learning-curve markets 1,000,000-1,000,019,
final evaluation markets 2,000,000-2,000,099.
