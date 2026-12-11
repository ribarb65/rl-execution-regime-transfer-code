"""Non-RL baselines, expressed as share counts per step (they use `step_shares`).

- Catch-up TWAP: buy remaining / steps_left each step (makes up partial fills).
- Almgren-Chriss: track x(t) = X0 sinh(kappa (T - t)) / sinh(kappa T) with catch-up
  market orders. kappa*T = 0 is TWAP. Calibrated per regime in
  a pilot (report, Appendix A): kappa*T = 2 / 4 / 8 for calm / medium / stressed.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from .env import ExecutionEnv

AC_KAPPA_T = {"calm": 2.0, "medium": 4.0, "stressed": 8.0}


def ac_target_inventory(k: int, n: int, x0: int, kappa_t: float) -> float:
    """Shares still to buy after k of n steps on the Almgren-Chriss trajectory."""
    tau = 1.0 - k / n
    if kappa_t == 0:
        return x0 * tau
    return x0 * math.sinh(kappa_t * tau) / math.sinh(kappa_t)


def twap_shares(env: ExecutionEnv) -> int:
    return math.ceil(env.remaining / max(env.steps_left, 1))


def ac_shares(env: ExecutionEnv, kappa_t: float) -> int:
    target_left = ac_target_inventory(env.k + 1, env.N, env.X0, kappa_t)
    want = math.ceil(env.X0 - target_left) - env.executed
    if env.steps_left == 1:  # last decision: buy everything left
        want = env.remaining
    return max(want, 0)


def run_episode(
    env: ExecutionEnv,
    shares_fn: Callable[[ExecutionEnv], int],
    regime: str,
    market_seed: int,
) -> dict:
    """Run one episode of a share-count policy on a given regime and market seed."""
    env.reset(options={"regime": regime, "market_seed": market_seed})
    terminated, total, info = False, 0.0, {}
    while not terminated:
        _, r, terminated, _, info = env.step_shares(shares_fn(env))
        total += r
    return {**info, "return": total}


def run_policy_episode(env: ExecutionEnv, act: Callable[[np.ndarray], int], regime: str,
                       market_seed: int, obs: Optional[np.ndarray] = None) -> dict:
    """Run one episode of an observation -> discrete action policy (e.g. a trained model)."""
    obs, _ = env.reset(options={"regime": regime, "market_seed": market_seed})
    terminated, total, info = False, 0.0, {}
    while not terminated:
        obs, r, terminated, _, info = env.step(act(obs))
        total += r
    return {**info, "return": total}
