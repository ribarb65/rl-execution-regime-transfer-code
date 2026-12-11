"""Gymnasium environment for optimal execution in ABIDES (RMSC04) across regimes.

Finite-horizon MDP (report, Section 3):
  - BUY a parent order of X0 shares over N decision steps of `step_seconds` each.
  - Action a in {0..5}: market order of ACTION_MULTIPLIERS[a] x TWAP rate (X0/N),
    capped at the remaining inventory. Orders larger than the book are partially
    filled by ABIDES; the unfilled part stays in inventory.
  - Reward (cents per share of X0, times `reward_scale`):
        cash saved vs. arrival mid on this step's fills
        - lambda * sigma_c^2 * q_t^2          (Almgren-Chriss inventory-risk term)
        - terminal_penalty * shares left       (only at the end)
    where q_t is the inventory still to buy after this step's trade and sigma_c is
    the regime's exogenous per-step volatility.
  - Observation (float32), two modes (study 2 compares them):
      "paper":     Hafsi & Vittori's state, stacked over the last `history_len` (4) steps:
                   inventory left, time left, top-5 volume imbalance, best bid and best
                   ask relative to the arrival mid (bps / 100).
      "augmented": "paper" + features recovering hidden state (FRL 1.6.1): realized
                   volatility of the last `vol_window` mid returns (bps / 10, a regime
                   estimate), fill ratio of the last order (book exhaustion), schedule
                   deviation (inventory left - time left), and the mid change over the
                   last `momentum_window` steps (bps / 100).
    Optionally a one-hot of the regime is appended (the "observes regime" condition).
  - Episodes end when the order is complete or the window closes; both are true
    terminations (time is part of the state), never truncations.

The wrapped ABIDES env is the old-gym `SubGymMarketsExecutionEnv_v0`; we drive it
with its "market order of order_fixed_size" action, setting the size each step.
"""

from __future__ import annotations

import math
import warnings
from collections import deque
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .regimes import REGIME_NAMES, REGIMES

warnings.filterwarnings("ignore", category=DeprecationWarning)

ACTION_MULTIPLIERS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
OBS_MODES = ("paper", "augmented")
_FRAME_DIM = 5  # paper features per step
_EXTRA_DIM = 4  # augmented features


def _hms(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class ExecutionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        regimes: tuple[str, ...] = ("calm",),
        observe_regime: bool = False,
        obs_mode: str = "paper",
        history_len: int = 4,
        vol_window: int = 10,
        momentum_window: int = 5,
        parent_order_size: int = 15_360,
        n_steps: int = 60,
        step_seconds: int = 30,
        risk_aversion: float = 3e-6,
        terminal_penalty: float = 1_000.0,
        reward_scale: float = 0.01,
    ) -> None:
        from abides_gym.envs.markets_execution_environment_v0 import (
            SubGymMarketsExecutionEnv_v0,
        )

        unknown = set(regimes) - set(REGIMES)
        if unknown:
            raise ValueError(f"unknown regimes {unknown}; choose from {REGIME_NAMES}")
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}")
        self.regimes = tuple(regimes)
        self.observe_regime = observe_regime
        self.obs_mode = obs_mode
        self.history_len = int(history_len)
        self.vol_window = int(vol_window)
        self.momentum_window = int(momentum_window)
        self.X0 = int(parent_order_size)
        self.N = int(n_steps)
        self.q_twap = self.X0 / self.N
        self.risk_aversion = float(risk_aversion)
        self.terminal_penalty = float(terminal_penalty)
        self.reward_scale = float(reward_scale)

        window = self.N * step_seconds
        close = 9 * 3600 + 30 * 60 + 30 + window + 300  # open + first interval + window + 5 min
        self._inner = SubGymMarketsExecutionEnv_v0(
            background_config="rmsc04",
            mkt_close=_hms(close),
            timestep_duration=f"{step_seconds}s",
            execution_window=_hms(window),
            parent_order_size=self.X0,
            order_fixed_size=1,
            debug_mode=True,
            background_config_extra_kvargs={"stdout_log_level": "WARNING", "log_orders": False},
        )

        dim = (_FRAME_DIM * self.history_len
               + (_EXTRA_DIM if obs_mode == "augmented" else 0)
               + (len(REGIME_NAMES) if observe_regime else 0))
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTION_MULTIPLIERS))

        self.regime: Optional[str] = None
        self.market_seed: Optional[int] = None
        self._reset_counters()

    # ----------------------------------------------------------------- helpers
    def _reset_counters(self) -> None:
        self.k = 0  # decisions taken so far
        self.executed = 0
        self.cost_cents = 0.0  # execution cost vs. arrival mid (positive = cost)
        self.risk_cents = 0.0  # accumulated lambda * sigma^2 * q^2
        self.penalty_cents = 0.0
        self._frames: deque = deque(maxlen=getattr(self, "history_len", 4))
        self._mids: list[float] = []
        self._last_fill_ratio = 1.0

    @property
    def remaining(self) -> int:
        return self.X0 - self.executed

    @property
    def steps_left(self) -> int:
        return self.N - self.k

    def _obs(self, state: np.ndarray) -> np.ndarray:
        """Build the observation; call exactly once per reset/step (it updates histories).

        ABIDES state indices used: 4 = top-5 imbalance, 5 = log(mid / arrival mid),
        6 = spread in cents (ticks).
        """
        s = np.asarray(state, dtype=np.float64).ravel()
        arrival = float(self._inner.entry_price)
        mid = arrival * math.exp(s[5])
        half_spread = s[6] / 2.0
        self._mids.append(mid)
        frame = [
            self.remaining / self.X0,  # inventory left (our own count of fills)
            self.steps_left / self.N,  # time left
            s[4],  # top-5 volume imbalance
            ((mid - half_spread) / arrival - 1.0) * 1e4 / 100.0,  # best bid vs arrival
            ((mid + half_spread) / arrival - 1.0) * 1e4 / 100.0,  # best ask vs arrival
        ]
        if not self._frames:  # episode start: pad the history with the first frame
            self._frames.extend([frame] * self.history_len)
        else:
            self._frames.append(frame)
        obs = [x for f in self._frames for x in f]

        if self.obs_mode == "augmented":
            mids = np.asarray(self._mids)
            rets = np.diff(np.log(mids[-(self.vol_window + 1):])) * 1e4
            realized_vol = float(np.std(rets, ddof=1)) if len(rets) >= 2 else 0.0
            back = mids[max(0, len(mids) - 1 - self.momentum_window)]
            obs += [
                realized_vol / 10.0,  # bps per step / 10: regime estimate
                self._last_fill_ratio,  # 1 = last order fully filled
                self.remaining / self.X0 - self.steps_left / self.N,  # > 0: behind TWAP
                math.log(mid / back) * 1e4 / 100.0,  # recent price trend, bps / 100
            ]
        if self.observe_regime:
            obs += [1.0 if r == self.regime else 0.0 for r in REGIME_NAMES]
        return np.clip(np.asarray(obs, dtype=np.float32), -10.0, 10.0)

    # ------------------------------------------------------------- gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        self.regime = options.get("regime") or str(self.np_random.choice(self.regimes))
        if self.regime not in REGIMES:
            raise ValueError(f"unknown regime {self.regime}")
        ms = options.get("market_seed")
        self.market_seed = int(ms) if ms is not None else int(self.np_random.integers(0, 2**31 - 1))

        # ABIDES rebuilds its config from this dict on every reset.
        self._inner.background_config_pair[1]["fund_vol"] = REGIMES[self.regime].fund_vol
        np.random.seed(self.market_seed)  # oracle megashocks use the global numpy RNG
        self._inner.seed(self.market_seed)
        state = self._inner.reset()
        self._reset_counters()
        return self._obs(state), {"regime": self.regime, "market_seed": self.market_seed}

    def step(self, action: int):
        if not self.action_space.contains(int(action)):
            raise ValueError(f"invalid action {action}")
        shares = math.ceil(ACTION_MULTIPLIERS[int(action)] * self.q_twap)
        return self.step_shares(shares)

    def step_shares(self, shares: int):
        """Send a market order for `shares` (capped at the remaining inventory).

        Used by `step` for the RL action set and directly by baseline policies.
        """
        shares = int(min(max(shares, 0), self.remaining))
        executed_before = self.executed
        if shares > 0:
            self._inner.order_fixed_size = shares
            state, _, done, info = self._inner.step(0)  # 0 = market order of order_fixed_size
        else:
            state, _, done, info = self._inner.step(2)  # 2 = do nothing
        self.k += 1

        cash_saved = float(self._inner.pnl)  # cents vs. arrival mid, this step's fills
        self.executed = int(info["holdings"])
        self._last_fill_ratio = (self.executed - executed_before) / shares if shares > 0 else 1.0
        sigma = REGIMES[self.regime].sigma_step
        risk = self.risk_aversion * sigma**2 * float(self.remaining) ** 2

        self.cost_cents += -cash_saved
        self.risk_cents += risk
        reward_cents = cash_saved - risk

        terminated = bool(done) or self.k >= self.N
        if terminated and self.remaining > 0:
            pen = self.terminal_penalty * self.remaining
            self.penalty_cents += pen
            reward_cents -= pen

        reward = reward_cents / self.X0 * self.reward_scale
        out_info: dict[str, Any] = {"regime": self.regime, "market_seed": self.market_seed}
        if terminated:
            out_info.update(self.episode_metrics())
        return self._obs(state), float(reward), terminated, False, out_info

    def episode_metrics(self) -> dict[str, Any]:
        arrival = float(self._inner.entry_price)
        per_share_cost = self.cost_cents / max(self.executed, 1)
        return {
            "executed": self.executed,
            "completion": self.executed / self.X0,
            "steps": self.k,
            "is_bps": per_share_cost / arrival * 1e4,  # implementation shortfall on executed shares
            "cost_per_share": self.cost_cents / self.X0,  # cents
            "risk_per_share": self.risk_cents / self.X0,
            "penalty_per_share": self.penalty_cents / self.X0,
            "objective_per_share": (self.cost_cents + self.risk_cents + self.penalty_cents) / self.X0,
        }
