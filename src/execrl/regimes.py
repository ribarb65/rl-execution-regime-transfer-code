"""Market regimes: one volatility axis of the RMSC04 background market.

`fund_vol` is the noise scale of the fundamental-value process. `sigma_step` is the
exogenous standard deviation of the mid price over one 30 s step, in cents, measured
on catch-up TWAP runs with 20 seeds in a calibration pilot. It enters the
Almgren-Chriss risk term of the reward. See the report, Section 3 and Appendix A.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Regime:
    name: str
    fund_vol: float
    sigma_step: float  # cents per 30 s step


REGIMES = {
    "calm": Regime("calm", fund_vol=5e-5, sigma_step=10.0),
    "medium": Regime("medium", fund_vol=2e-4, sigma_step=21.1),
    "stressed": Regime("stressed", fund_vol=5e-4, sigma_step=47.7),
}
REGIME_NAMES = tuple(REGIMES)  # fixed order, used for one-hot observations
