"""Turn evaluation results into the report's tables and figures. Works on partial results.

Inputs:  results/eval/episodes/*.csv, results/eval/traj/*.json, results/runs/*/eval.csv
Outputs: results/summary/*.csv          aggregated numbers (tracked)
         report/tables/*.tex            LaTeX tables
         report/figures/*.pdf           figures

Statistics (report, Section 4):
  - unit = training seed: average each seed over the 100 evaluation markets first;
  - report mean +- SE over seeds; 95% CI with Student t;
  - paired differences vs baselines use the same market seeds;
  - state and transfer comparisons are between independent seed groups (Welch).

    python scripts/analyze.py
"""

import glob
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

REGIMES = ["calm", "medium", "stressed"]
ALGOS = ["dqn", "ppo", "a2c"]
LABEL = {"dqn": "DQN", "ppo": "PPO", "a2c": "A2C"}
# Figure style modelled on Hafsi & Vittori (2024): matplotlib's default look (boxed axes,
# light grid, framed legends, tab10 colours), panels labelled (a), (b), (c) underneath,
# text typeset by LaTeX so that figures use the report's font.
COLOR = {"dqn": "#1f77b4", "ppo": "#ff7f0e", "a2c": "#2ca02c"}           # tab10 blue/orange/green
BASE = {"ac": ("#d62728", "-."), "const": ("#7f7f7f", "--"), "twap": ("#9467bd", ":")}
INK, INK2 = "black", "#555555"
SUM, TAB, FIG = Path("results/summary"), Path("report/tables"), Path("report/figures")
EVAL, RUNS = "results/eval", "results/runs"
AC_TEX = "Almgren--Chriss"

plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "axes.edgecolor": "black", "axes.grid": True,
    "grid.color": "#d0d0d0", "grid.linewidth": 0.5, "grid.linestyle": "-",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": True, "legend.framealpha": 0.92, "legend.edgecolor": "#b0b0b0",
    "legend.fancybox": False, "legend.borderpad": 0.4, "legend.handlelength": 2.0,
    "lines.linewidth": 1.4, "figure.dpi": 150, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def sublabel(ax, text, offset=-30):
    """IEEE-style panel label under the axes, e.g. '(a) Calm'."""
    ax.annotate(text, xy=(0.5, 0), xycoords="axes fraction", xytext=(0, offset),
                textcoords="offset points", ha="center", va="top", fontsize=9)


def plain_log_axis(ax):
    ax.set_yscale("log")
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(f)
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}" if f"{v:g}"[0] in "235" else ""))
    ax.tick_params(axis="y", which="minor", labelsize=7)


PANELS = ["(a)", "(b)", "(c)", "(d)"]


# ----------------------------------------------------------------------------- data
def load_episodes():
    files = glob.glob(f"{EVAL}/episodes/*.csv")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def seed_means(ep):
    """Policies: mean over markets per (condition, seed, test regime)."""
    pol = ep[(ep.kind == "policy") & (ep.seedset == "final")]
    keys = ["algo", "obs_mode", "train_regimes", "observe_regime", "seed", "test_regime"]
    cols = ["objective_per_share", "completion", "cost_per_share", "risk_per_share",
            "value_bias", "value_bias_s0", "value_mae"]
    return pol.groupby(keys, as_index=False)[[c for c in cols if c in pol]].mean()


def summarize(values):
    v = np.asarray(values, float)
    n = len(v)
    se = v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    half = stats.t.ppf(0.975, n - 1) * se if n > 1 else np.nan
    return v.mean(), se, half, n


def welch(a, b):
    """Difference of means a - b with Welch SE and 95% CI half-width."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return a.mean() - b.mean(), np.nan, np.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if se > 0 else 1
    return a.mean() - b.mean(), se, stats.t.ppf(0.975, df) * se


def baseline_market_means(ep, seedset="final"):
    b = ep[(ep.kind == "baseline") & (ep.seedset == seedset)]
    return b.groupby(["algo", "test_regime"])["objective_per_share"].mean().unstack()


def fmt(m, se):
    return f"{m:.1f}" if np.isnan(se) else f"{m:.1f} $\\pm$ {se:.1f}"


# ------------------------------------------------------------------- study 1: algorithms
def study1(sm, ep):
    spec = sm[(sm.obs_mode == "paper") & (~sm.observe_regime)
              & (sm.train_regimes == sm.test_regime)]
    base = baseline_market_means(ep)
    best_const = base.loc[[i for i in base.index if i.startswith("const_")]].min()
    rows = []
    for algo in ALGOS:
        for r in REGIMES:
            v = spec[(spec.algo == algo) & (spec.test_regime == r)]
            if v.empty:
                continue
            m, se, half, n = summarize(v.objective_per_share)
            # paired vs best constant action on the same markets, per seed
            bc_name = base[r].loc[[i for i in base.index if i.startswith("const_")]].idxmin()
            d = paired_vs_baseline(ep, algo, "paper", r, r, False, bc_name)
            dm, dse, dhalf, _ = summarize(d) if len(d) else (np.nan,) * 4
            rows.append(dict(algo=algo, regime=r, mean=m, se=se, ci95=half, n_seeds=n,
                             seed_sd=v.objective_per_share.std(ddof=1),
                             best_const=bc_name, diff_vs_best_const=dm, diff_ci95=dhalf))
    out = pd.DataFrame(rows)
    # sanity check, in-distribution only (trained on the test regime): a policy must not look
    # cheap by skipping shares. Out of regime, low completion is a transfer result (transfer.csv).
    in_dist = sm.apply(lambda x: x.test_regime in x.train_regimes.split("+"), axis=1)
    low = sm[in_dist & (sm.completion < 0.99)]
    if len(low):
        print(f"WARNING: {len(low)} in-regime cells complete < 99% of the order:\n"
              + low[["algo", "obs_mode", "train_regimes", "seed", "test_regime",
                     "completion"]].to_string(index=False))
    out.to_csv(SUM / "study1_algorithms.csv", index=False)

    lines = [r"\begin{tabular}{l" + "c" * len(REGIMES) + "}", r"\toprule",
             "Policy & " + " & ".join(r.capitalize() for r in REGIMES) + r" \\", r"\midrule"]
    for algo in ALGOS:
        cells = []
        for r in REGIMES:
            x = out[(out.algo == algo) & (out.regime == r)]
            cells.append(fmt(x["mean"].iloc[0], x["se"].iloc[0]) if len(x) else "--")
        lines.append(f"{LABEL[algo]} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    for name, label in [("twap", "TWAP"), ("ac", r"Almgren--Chriss ($\kappa T^\ast$)")]:
        cells = []
        for r in REGIMES:
            key = name if name == "twap" else f"ac_{r}"
            cells.append(f"{base.loc[key, r]:.1f}" if key in base.index and r in base else "--")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines.append("Best constant action & " + " & ".join(
        f"{best_const[r]:.1f}" if r in best_const else "--" for r in REGIMES) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "algorithms.tex").write_text("\n".join(lines) + "\n")
    return out


def paired_vs_baseline(ep, algo, obs_mode, train, test, obsreg, baseline):
    """Per-seed mean over markets of (policy - baseline) on identical market seeds."""
    pol = ep[(ep.kind == "policy") & (ep.seedset == "final") & (ep.algo == algo)
             & (ep.obs_mode == obs_mode) & (ep.train_regimes == train)
             & (ep.observe_regime == obsreg) & (ep.test_regime == test)]
    b = ep[(ep.kind == "baseline") & (ep.seedset == "final") & (ep.algo == baseline)
           & (ep.test_regime == test)][["market_seed", "objective_per_share"]]
    m = pol.merge(b, on="market_seed", suffixes=("", "_b"))
    return (m.objective_per_share - m.objective_per_share_b).groupby(m.seed).mean().values


# ----------------------------------------------------------------- learning curves
def learning_curves(ep):
    rows = []
    for f in glob.glob(f"{RUNS}/*/eval.csv"):
        cfg = json.loads((Path(f).parent / "config.json").read_text())
        k = cfg["env_kwargs"]
        if k["obs_mode"] != "paper" or k["observe_regime"] or len(k["regimes"]) != 1:
            continue
        d = pd.read_csv(f).groupby("step", as_index=False).objective_per_share.mean()
        d["algo"], d["regime"], d["seed"] = cfg["algo"], k["regimes"][0], cfg["seed"]
        rows.append(d)
    if not rows:
        return
    lc = pd.concat(rows)
    base = baseline_market_means(ep, "curve") if ep is not None else None
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.15), gridspec_kw=dict(wspace=0.32))
    for k, (ax, r) in enumerate(zip(axes, REGIMES)):
        for algo in ALGOS:
            g = lc[(lc.algo == algo) & (lc.regime == r)].groupby("step").objective_per_share
            if g.ngroups == 0:
                continue
            m, s, n = g.mean(), g.std(ddof=1), g.count()
            se = (s / np.sqrt(n)).fillna(0)
            ax.plot(m.index, m.values, color=COLOR[algo], label=LABEL[algo])
            ax.fill_between(m.index, m - se, m + se, color=COLOR[algo], alpha=0.2, lw=0)
        if base is not None and r in base:
            consts = base[r].loc[[i for i in base.index if i.startswith("const_")]]
            ax.axhline(consts.min(), color=BASE["const"][0], ls=BASE["const"][1], lw=1.1,
                       label="Best constant")
            if f"ac_{r}" in base.index:
                ax.axhline(base.loc[f"ac_{r}", r], color=BASE["ac"][0], ls=BASE["ac"][1],
                           lw=1.1, label=AC_TEX)
        plain_log_axis(ax)
        ax.set_xticks([0, 50_000, 100_000, 150_000], ["0", "50k", "100k", "150k"])
        ax.set_xlabel("Training steps")
        sublabel(ax, f"{PANELS[k]} {r.capitalize()}")
    axes[0].set_ylabel("Objective (cents/share)")
    axes[2].legend(loc="upper right")
    fig.savefig(FIG / "learning_curves.pdf")
    plt.close(fig)
    lc.to_csv(SUM / "learning_curves.csv", index=False)


# ----------------------------------------------------------------- learning dynamics
BAR_TOL = 0.05   # "reached the bar": within 5% of the best constant action
PLATEAU = 5      # last 5 evaluation points (110k-150k steps) define the plateau


def learning_dynamics(sm, ep):
    """RL-specific diagnostics, in place of training losses (report, Appendix A).

    Per run, from its learning curve (20 fixed markets, every 10k steps):
      steps_to_bar   first step whose objective is within 5% of the best constant action
                     on the same markets (sample efficiency; NaN = never reached)
      plateau_sd     SD of the last 5 evaluation points (stability once trained)
      final_gap      final - best point of the curve (>= 0: performance lost by the end)
    Per seed, from the final evaluation (100 markets):
      value_bias     critic estimate - realized return-to-go, averaged over visited states
                     (cents/share; > 0 = optimistic, the overestimation bias of max-based Q)
      srank          effective rank of the penultimate features of the bootstrapped network
                     (DQN Q-net, PPO/A2C critic) at initialization -> after training, on the
                     states the policy visits; a drop = representation collapse under the
                     non-stationary targets of RL (entry 16)
    Specialists only (trained and tested in the same regime), both state designs.
    """
    base = baseline_market_means(ep, "curve") if ep is not None else None
    runs = []
    for f in glob.glob(f"{RUNS}/*/eval.csv"):
        cfg = json.loads((Path(f).parent / "config.json").read_text())
        k = cfg["env_kwargs"]
        if k["observe_regime"] or len(k["regimes"]) != 1 or \
                not (Path(f).parent / "model.zip").exists():
            continue
        r = k["regimes"][0]
        c = pd.read_csv(f).groupby("step").objective_per_share.mean()
        bar = np.nan
        if base is not None and r in base:
            bar = base[r].loc[[i for i in base.index if i.startswith("const_")]].min()
        hit = c.index[c.values <= (1 + BAR_TOL) * bar] if not np.isnan(bar) else []
        runs.append(dict(algo=cfg["algo"], obs_mode=k["obs_mode"], regime=r, seed=cfg["seed"],
                         final=c.iloc[-1], best=c.min(), best_step=c.idxmin(),
                         final_gap=c.iloc[-1] - c.min(),
                         plateau_sd=c.iloc[-PLATEAU:].std(ddof=1),
                         steps_to_bar=hit[0] if len(hit) else np.nan))
    if not runs:
        return None
    runs = pd.DataFrame(runs)
    # representation rank (srank of penultimate features), in-regime final evaluation;
    # "value head" = the network trained by bootstrapping: DQN's Q-net, PPO/A2C's critic
    rk = []
    for f in glob.glob(f"{EVAL}/traj/*__final.json"):
        t = json.loads(Path(f).read_text())
        cfg_path = Path(RUNS) / t["name"] / "config.json"
        if not t.get("srank") or not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        if [t["test_regime"]] != cfg["env_kwargs"]["regimes"]:
            continue
        s = t["srank"]
        v = s.get("q") or s.get("vf")
        rk.append(dict(algo=cfg["algo"], obs_mode=cfg["env_kwargs"]["obs_mode"],
                       regime=t["test_regime"], seed=cfg["seed"],
                       srank_init=v["init"], srank_final=v["final"],
                       srank_pi_init=s["pi"]["init"] if "pi" in s else np.nan,
                       srank_pi_final=s["pi"]["final"] if "pi" in s else np.nan))
    if rk:
        runs = runs.merge(pd.DataFrame(rk), on=["algo", "obs_mode", "regime", "seed"], how="left")
    runs.to_csv(SUM / "learning_dynamics_runs.csv", index=False)

    rows = []
    for (algo, mode, r), g in runs.groupby(["algo", "obs_mode", "regime"]):
        row = dict(algo=algo, obs_mode=mode, regime=r, n_seeds=len(g),
                   reached_bar=int(g.steps_to_bar.notna().sum()),
                   steps_to_bar=g.steps_to_bar.mean())  # mean over seeds that reached it
        for col in ["plateau_sd", "final_gap"]:
            row[col], row[col + "_se"], _, _ = summarize(g[col])
        for col in ["srank_init", "srank_final", "srank_pi_init", "srank_pi_final"]:
            row[col] = g[col].mean() if col in g and g[col].notna().any() else np.nan
        if sm is not None and "value_bias" in sm:
            v = sm[(sm.algo == algo) & (sm.obs_mode == mode) & (~sm.observe_regime)
                   & (sm.train_regimes == r) & (sm.test_regime == r)].value_bias.dropna()
            row["value_bias"], row["value_bias_se"] = (summarize(v)[:2] if len(v)
                                                       else (np.nan, np.nan))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(SUM / "learning_dynamics.csv", index=False)

    # LaTeX table, paper state (Study 1)
    def cell(x, col, digits=1):
        if col == "srank":
            return "--" if pd.isna(x.get("srank_final", np.nan)) else \
                f"{x.srank_init:.0f} $\\to$ {x.srank_final:.0f}"
        if col == "steps_to_bar":
            if x.reached_bar == 0:
                return "never"
            s = f"{x.steps_to_bar / 1e3:.0f}k"
            return s if x.reached_bar == x.n_seeds else f"{s} ({x.reached_bar}/{x.n_seeds})"
        m, se = x.get(col, np.nan), x.get(col + "_se", np.nan)
        if pd.isna(m):
            return "--"
        v = f"{m:+.{digits}f}" if col == "value_bias" else f"{m:.{digits}f}"
        return f"${v}$" + ("" if pd.isna(se) else f" $\\pm$ {se:.{digits}f}")  # math minus
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r"Algorithm & Regime & Steps to bar & Plateau SD & Final $-$ best & Value bias"
             r" & srank \\", r"\midrule"]
    p = out[out.obs_mode == "paper"]
    for algo in ALGOS:
        for i, r in enumerate(REGIMES):
            x = p[(p.algo == algo) & (p.regime == r)]
            if x.empty:
                continue
            x = x.iloc[0]
            lines.append(f"{LABEL[algo] if i == 0 else ''} & {r.capitalize()} & "
                         + " & ".join(cell(x, c) for c in
                                      ["steps_to_bar", "plateau_sd", "final_gap", "value_bias",
                                       "srank"])
                         + r" \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (TAB / "learning_dynamics.tex").write_text("\n".join(lines) + "\n")
    return out




# ------------------------------------------------------------------------ distributions
def distributions(ep, s1):
    """Density of the per-episode objective for each strategy, per regime (paper-state
    specialists pooled over seeds; baselines on the same 100 markets)."""
    if ep is None or s1 is None or s1.empty:
        return
    fin = ep[ep.seedset == "final"]
    base = baseline_market_means(ep)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.15), gridspec_kw=dict(wspace=0.22))
    for k, (ax, r) in enumerate(zip(axes, REGIMES)):
        series = []
        for algo in ALGOS:
            v = fin[(fin.kind == "policy") & (fin.algo == algo) & (fin.obs_mode == "paper")
                    & (fin.train_regimes == r) & (fin.test_regime == r)
                    & (~fin.observe_regime.astype(bool))].objective_per_share
            series.append((LABEL[algo], v.values, COLOR[algo], "-"))
        bc = base[r].loc[[i for i in base.index if i.startswith("const_")]].idxmin()
        for name, key, lab in [(f"ac_{r}", "ac", AC_TEX), (bc, "const", "Best constant")]:
            v = fin[(fin.kind == "baseline") & (fin.algo == name) & (fin.test_regime == r)]
            series.append((lab, v.objective_per_share.values, BASE[key][0], BASE[key][1]))
        lo = min(np.percentile(v, 1) for _, v, _, _ in series)
        hi = max(np.percentile(v, 99) for _, v, _, _ in series)
        grid = np.linspace(lo, hi, 300)
        for lab, v, c, ls in series:
            ax.plot(grid, stats.gaussian_kde(v)(grid), color=c, ls=ls, lw=1.2, label=lab)
        ax.set_xlabel("Objective (cents/share)")
        ax.set_yticks([])
        sublabel(ax, f"{PANELS[k]} {r.capitalize()}")
    axes[0].set_ylabel("Density")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.885), fontsize=7.5)
    fig.savefig(FIG / "distributions.pdf")
    plt.close(fig)

# ------------------------------------------------------------------ early trading
def early_trading():
    """Does a generalist's schedule depend on the regime? Fraction of the order bought by
    step k, per regime, from the mean inventory paths of the final evaluation
    (report, Section 5.3). Adaptation = stressed minus calm, per seed."""
    variants = {"specialist": None, "blind": "paper_all", "infers": "augmented_all",
                "oracle": "paper_all_obsreg"}
    rows = []
    for algo in ALGOS:
        for vname, tag in variants.items():
            for k in (3, 5, 10, 20):
                per_seed = []
                for s in range(3):
                    vals = []
                    for r in REGIMES:
                        name = f"{algo}_paper_{r}_s{s}" if tag is None else f"{algo}_{tag}_s{s}"
                        f = Path(EVAL) / "traj" / f"{name}__{r}__final.json"
                        vals.append(1 - json.loads(f.read_text())["mean_inventory"][k]
                                    if f.exists() else np.nan)
                    if not np.isnan(vals).any():
                        per_seed.append(vals)
                if not per_seed:
                    continue
                a = np.array(per_seed)
                m, se, half, n = summarize(a[:, 2] - a[:, 0])
                rows.append(dict(algo=algo, variant=vname, step=k, calm=a[:, 0].mean(),
                                 medium=a[:, 1].mean(), stressed=a[:, 2].mean(),
                                 stressed_minus_calm=m, se=se, ci95=half, n_seeds=n))
    out = pd.DataFrame(rows)
    out.to_csv(SUM / "early_trading.csv", index=False)
    return out

# -------------------------------------------------------------------- study 2: state
def study2(sm):
    spec = sm[(~sm.observe_regime) & (sm.train_regimes == sm.test_regime)]
    rows = []
    for algo in ALGOS:
        for r in REGIMES:
            a = spec[(spec.algo == algo) & (spec.test_regime == r) & (spec.obs_mode == "augmented")]
            p = spec[(spec.algo == algo) & (spec.test_regime == r) & (spec.obs_mode == "paper")]
            if a.empty or p.empty:
                continue
            d, se, half = welch(a.objective_per_share, p.objective_per_share)
            rows.append(dict(algo=algo, regime=r, diff=d, se=se, ci95=half,
                             paper=p.objective_per_share.mean(),
                             augmented=a.objective_per_share.mean()))
    out = pd.DataFrame(rows)
    out.to_csv(SUM / "study2_state.csv", index=False)
    if out.empty:
        return out
    fig, ax = plt.subplots(figsize=(5.0, 2.1))
    width = 0.22
    for i, algo in enumerate(ALGOS):
        g = out[out.algo == algo]
        x = np.array([REGIMES.index(r) for r in g.regime]) + (i - 1) * width
        ax.errorbar(x, g["diff"], yerr=g.ci95.fillna(0), fmt="o", ms=4.5, color=COLOR[algo],
                    capsize=2.5, lw=1.1, label=LABEL[algo])
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(range(3), [r.capitalize() for r in REGIMES])
    ax.set_xlabel("Regime")
    ax.set_ylabel("Augmented $-$ paper\n(cents/share)")
    ax.legend(ncol=3, loc="lower left")
    fig.savefig(FIG / "state_effect.pdf")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- transfer
def transfer(sm, ep):
    spec = sm[(sm.obs_mode == "paper") & (~sm.observe_regime)
              & sm.train_regimes.isin(REGIMES)]
    rows = []
    for algo in ALGOS:
        for tr in REGIMES:
            for te in REGIMES:
                a = spec[(spec.algo == algo) & (spec.train_regimes == tr) & (spec.test_regime == te)]
                b = spec[(spec.algo == algo) & (spec.train_regimes == te) & (spec.test_regime == te)]
                if a.empty or b.empty:
                    continue
                gap, se, half = welch(a.objective_per_share, b.objective_per_share) if tr != te \
                    else (0.0, 0.0, 0.0)
                rows.append(dict(algo=algo, train=tr, test=te,
                                 objective=a.objective_per_share.mean(), gap=gap, se=se, ci95=half,
                                 completion=a.completion.mean()))  # < 1: shares left unbought
    base = baseline_market_means(ep)
    for tr in REGIMES:  # Almgren-Chriss tuned for `tr`, run in `te`
        for te in REGIMES:
            if f"ac_{tr}" in base.index and te in base:
                rows.append(dict(algo="ac", train=tr, test=te,
                                 objective=base.loc[f"ac_{tr}", te],
                                 gap=base.loc[f"ac_{tr}", te] - base.loc[f"ac_{te}", te],
                                 se=np.nan, ci95=np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(SUM / "transfer.csv", index=False)
    if out.empty:
        return out
    panels = [a for a in ALGOS + ["ac"] if a in set(out.algo)]
    vmax = min(np.nanmax(np.abs(out.gap)) or 1, 500)  # cells beyond 500 saturate (labels exact)
    fig, axes = plt.subplots(1, len(panels), figsize=(1.62 * len(panels) + 0.5, 1.95),
                             gridspec_kw=dict(wspace=0.12))
    axes = np.atleast_1d(axes)
    for k, (ax, algo) in enumerate(zip(axes, panels)):
        M = np.full((3, 3), np.nan)
        for _, x in out[out.algo == algo].iterrows():
            M[REGIMES.index(x.train), REGIMES.index(x.test)] = x.gap
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for i in range(3):
            for j in range(3):
                if not np.isnan(M[i, j]):
                    dark = abs(M[i, j]) > 0.6 * vmax
                    ax.text(j, i, "0" if i == j else f"${M[i, j]:+.0f}$", ha="center",
                            va="center", fontsize=7.5, color="white" if dark else INK)
        ax.set_xticks(range(3), ["C", "M", "S"])
        ax.set_yticks(range(3), ["C", "M", "S"] if k == 0 else [])
        ax.grid(False)
        ax.set_xlabel("Tested in")
        sublabel(ax, f"{PANELS[k]} {LABEL.get(algo, AC_TEX)}")
    axes[0].set_ylabel("Trained in")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.015, extend="both")
    cb.set_label("Gap (cents/share)", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    fig.savefig(FIG / "transfer_matrix.pdf")
    plt.close(fig)
    return out


# ------------------------------------------------------------------------- generalists
def generalists(sm):
    variants = [("specialist", "paper", False, None), ("blind", "paper", False, "all"),
                ("infers (augmented)", "augmented", False, "all"), ("oracle", "paper", True, "all")]
    rows = []
    for algo in ALGOS:
        for te in REGIMES:
            for vname, mode, obsreg, train in variants:
                tr = te if train is None else "+".join(REGIMES)
                v = sm[(sm.algo == algo) & (sm.obs_mode == mode) & (sm.observe_regime == obsreg)
                       & (sm.train_regimes == tr) & (sm.test_regime == te)]
                if v.empty:
                    continue
                m, se, half, n = summarize(v.objective_per_share)
                rows.append(dict(algo=algo, test=te, variant=vname, mean=m, se=se, ci95=half, n=n,
                                 values=v.objective_per_share.values))
    out = pd.DataFrame(rows)
    if out.empty or out.variant.nunique() < 2:
        out.drop(columns="values", errors="ignore").to_csv(SUM / "generalists.csv", index=False)
        return out
    # each generalist vs the in-regime specialist (independent seed groups: Welch)
    gaps = []
    for _, x in out[out.variant != "specialist"].iterrows():
        s = out[(out.algo == x.algo) & (out.test == x.test) & (out.variant == "specialist")]
        d, se, half = welch(x["values"], s["values"].iloc[0]) if len(s) else (np.nan,) * 3
        gaps.append((x.name, d, se, half))
    for i, d, se, half in gaps:
        out.loc[i, ["gap_vs_specialist", "gap_se", "gap_ci95"]] = d, se, half
    out = out.drop(columns="values")
    out.to_csv(SUM / "generalists.csv", index=False)

    # figure: gap to the specialist (> 0: worse), 95% CI; markers carry the variant identity
    style = {"blind": ("#7f7f7f", "o", "Blind"), "infers (augmented)": ("#9467bd", "s", "Infers"),
             "oracle": ("#d62728", "^", "Oracle")}
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.1), sharey=True, gridspec_kw=dict(wspace=0.08))
    for k, (ax, te) in enumerate(zip(axes, REGIMES)):
        for i, (vname, (c, mk, lab)) in enumerate(style.items()):
            g = out[(out.test == te) & (out.variant == vname)]
            x = np.array([ALGOS.index(a) for a in g.algo]) + (i - 1) * 0.22
            ax.errorbar(x, g.gap_vs_specialist, yerr=g.gap_ci95.fillna(0), fmt=mk, ms=4.5,
                        color=c, capsize=2.5, lw=1.1, label=lab)
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_xticks(range(3), [LABEL[a] for a in ALGOS])
        ax.set_xlim(-0.6, 2.6)
        sublabel(ax, f"{PANELS[k]} Tested in {te}", offset=-16)
    axes[0].set_ylabel("Generalist $-$ specialist\n(cents/share)")
    axes[0].legend(loc="upper left")
    fig.savefig(FIG / "generalists.pdf")
    plt.close(fig)
    return out


# ------------------------------------------------------------------------ trajectories
def trajectories(s1):
    files = glob.glob(f"{EVAL}/traj/*__final.json")
    if not files or s1 is None or s1.empty:
        return
    T = {json.loads(Path(f).read_text())["name"] + "|" + Path(f).name.split("__")[1]:
         json.loads(Path(f).read_text()) for f in files}
    best = s1.groupby("algo")["mean"].mean().idxmin()  # best algorithm on average
    t = np.linspace(0, 100, 61)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.15), sharey=True, gridspec_kw=dict(wspace=0.08))
    for k, (ax, r) in enumerate(zip(axes, REGIMES)):
        for mode, ls, lab in [("paper", "-", f"{LABEL[best]} (paper state)"),
                              ("augmented", "--", f"{LABEL[best]} (augmented)")]:
            P = np.array([100 * (1 - np.array(v["mean_inventory"])) for key, v in T.items()
                          if key.startswith(f"{best}_{mode}_{r}_s") and key.endswith(f"|{r}")])
            if len(P) == 0:
                continue
            m = P.mean(0)
            ax.plot(t, m, color=COLOR[best], ls=ls, label=lab, lw=1.4 if mode == "paper" else 1.1)
            if mode == "paper" and len(P) > 1:
                half = stats.t.ppf(0.975, len(P) - 1) * P.std(0, ddof=1) / np.sqrt(len(P))
                ax.fill_between(t, m - half, np.minimum(m + half, 100), color=COLOR[best],
                                alpha=0.2, lw=0, label="95\\% CI")
        for name, key, lab in [(f"ac_{r}", "ac", AC_TEX), ("twap", "twap", "TWAP")]:
            v = T.get(f"{name}|{r}")
            if v:
                ax.plot(t, 100 * (1 - np.array(v["mean_inventory"])), color=BASE[key][0],
                        ls=BASE[key][1], lw=1.1, label=lab)
        ax.set_xlabel(r"Time (\%)")
        ax.set_ylim(0, 102)
        sublabel(ax, f"{PANELS[k]} {r.capitalize()}")
    axes[0].set_ylabel(r"Executed (\%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.885), fontsize=7.5)
    fig.savefig(FIG / "trajectories.pdf")
    plt.close(fig)


def main():
    import argparse
    global SUM, TAB, FIG, EVAL, RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="test mode: read <root>/eval, <root>/runs; "
                    "write <root>/summary, <root>/tables, <root>/figures")
    args = ap.parse_args()
    if args.root:
        r = Path(args.root)
        SUM, TAB, FIG, EVAL, RUNS = r / "summary", r / "tables", r / "figures", str(r / "eval"), str(r / "runs")
    for d in (SUM, TAB, FIG):
        d.mkdir(parents=True, exist_ok=True)
    ep = load_episodes()
    if ep is None:
        print("no evaluation results yet; drawing learning curves only")
        learning_curves(None)
        return
    sm = seed_means(ep)
    sm.to_csv(SUM / "per_seed.csv", index=False)
    s1 = study1(sm, ep) if not sm.empty else None
    learning_curves(ep)
    ld = learning_dynamics(sm if not sm.empty else None, ep)
    s2 = study2(sm) if not sm.empty else None
    tr = transfer(sm, ep) if not sm.empty else None
    ge = generalists(sm) if not sm.empty else None
    et = early_trading()
    trajectories(s1)
    distributions(ep, s1)
    for name, df in [("study 1", s1), ("learning dynamics", ld), ("study 2", s2),
                     ("transfer", tr), ("generalists", ge),
                     ("early trading", et)]:
        print(f"\n== {name}\n" + ("(no data yet)" if df is None or df.empty
                                  else df.round(2).to_string(index=False)))


if __name__ == "__main__":
    main()
