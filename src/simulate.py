"""Synthetic rider-city world with a KNOWN truth. Nothing here is real rider data.

Two worlds:
  1. City panel (40 cities x 26 weeks): an incentive launches in 20 cities at week 14.
     The true effect is TAU active days per rider per week. A festive-season bump hits
     every city at the same time, and launch cities are picked non-randomly (stronger
     cities first), which is exactly what breaks naive comparisons.
  2. Rider experiment (randomised 50/50): the true effect differs by rider segment, so
     targeting can genuinely help, and we know by how much.
"""
import numpy as np

TAU = 0.45            # true city-panel effect, active days per rider per week
C, T, LAUNCH = 40, 26, 14
SEG_TAU = np.array([0.9, 0.25, 0.0])   # new, regular, veteran riders
SEG_NAMES = ["New", "Regular", "Veteran"]
VALUE = 40.0          # assumed contribution per extra active day (assumption)
COST = 12.0           # assumed incentive cost per treated rider-week (assumption)


def season(t):
    """Shared across all cities: a mild wave plus a festive-season step around the launch."""
    return 0.3 * np.sin(2 * np.pi * t / 26) + 0.6 / (1 + np.exp(-(t - 13) / 1.2))


def simulate_panel(rng, violate=False, tau=TAU):
    """Returns y (C x T), treated (C,), and the true effect. violate=True gives launch
    cities a faster underlying trend, so parallel trends FAILS."""
    t = np.arange(T)
    base = rng.normal(3.0, 0.5, C)
    p = 1 / (1 + np.exp(-(base - 3.0) / 0.25))
    treated = np.zeros(C, bool)
    treated[rng.choice(C, C // 2, replace=False, p=p / p.sum())] = True
    trend = rng.normal(0.012, 0.006, C) + (0.025 * treated if violate else 0.0)
    e = np.zeros((C, T))
    e[:, 0] = rng.normal(0, 0.15, C)
    for k in range(1, T):
        e[:, k] = 0.5 * e[:, k - 1] + np.sqrt(1 - 0.25) * rng.normal(0, 0.15, C)
    post = (t >= LAUNCH)[None, :]
    y = base[:, None] + trend[:, None] * t[None, :] + season(t)[None, :] + tau * treated[:, None] * post + e
    return y, treated


def simulate_riders(rng, n=24000, n_cities=40):
    """Randomised 50/50 rider experiment with segment-specific true effects."""
    seg = rng.choice(3, n, p=[0.3, 0.5, 0.2])
    tenure = np.where(seg == 0, rng.uniform(0, 12, n),
                      np.where(seg == 1, rng.uniform(13, 80, n), rng.uniform(81, 260, n)))
    x = np.clip(np.array([1.8, 3.2, 4.5])[seg] + rng.normal(0, 1.1, n), 0, 7)   # pre-period active days
    city = rng.integers(0, n_cities, n)
    city_eff = rng.normal(0, 0.3, n_cities)[city]
    tau_i = SEG_TAU[seg] + rng.normal(0, 0.1, n)
    y0 = 0.8 + 0.75 * x + city_eff + rng.normal(0, 1.0, n)
    w = (rng.random(n) < 0.5).astype(int)
    y = y0 + tau_i * w
    tier = rng.integers(0, 3, n)           # noise feature (no effect)
    shift = rng.integers(0, 2, n)          # noise feature (no effect)
    return dict(seg=seg, tenure=tenure, x=x, city=city, tau=tau_i, w=w, y=y, tier=tier, shift=shift)
