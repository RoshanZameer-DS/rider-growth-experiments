"""Rider Growth Experiments: causal methods graded against a known truth.

DECLARED IN ADVANCE (before any result was seen):
  * Primary estimator for the city launch: difference-in-differences (two-way fixed
    effects, standard errors clustered by city). Comparators: naive before/after and
    naive launch-vs-other cities after launch.
  * Primary metric: bias against the planted true effect, and 95% interval coverage
    over repeated simulated worlds.
  * Variance reduction: CUPED using the rider's own pre-period activity.
  * Targeting: out-of-fold T-learner; policy value by inverse-propensity weighting,
    checked against the oracle value computed from the true effects.
  * Assumptions, not data: value per extra active day (40) and cost per treated rider (12).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from statsmodels.stats.power import NormalIndPower

from simulate import (C as NC, COST, LAUNCH, SEG_NAMES, SEG_TAU, T, TAU, VALUE,
                      simulate_panel, simulate_riders)

OUT = Path(__file__).resolve().parent.parent / "results"
rng = np.random.default_rng(20261208)
t0 = time.time()
R = {"assumptions": {"tau": TAU, "cities": NC, "weeks": T, "launch_week": LAUNCH,
                     "value_per_day": VALUE, "cost_per_rider": COST}}


def f(x):
    return float(x)


def welch(a, b):
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    q = stats.t.ppf(0.975, df)
    return d, se, d - q * se, d + q * se, 2 * stats.t.sf(abs(d / se), df)


def one_sample(a):
    d, se, n = a.mean(), a.std(ddof=1) / np.sqrt(len(a)), len(a)
    q = stats.t.ppf(0.975, n - 1)
    return d, se, d - q * se, d + q * se, 2 * stats.t.sf(abs(d / se), n - 1)


def estimators(y, tr):
    """All three city-panel estimators; every interval clusters on the city."""
    pre, post = y[:, :LAUNCH].mean(1), y[:, LAUNCH:].mean(1)
    ba = one_sample((post - pre)[tr])
    po = welch(post[tr], post[~tr])
    did = welch((post - pre)[tr], (post - pre)[~tr])
    return ba, po, did


def pretrend_p(y, tr):
    t = np.arange(LAUNCH)
    tc = t - t.mean()
    slopes = (y[:, :LAUNCH] - y[:, :LAUNCH].mean(1, keepdims=True)) @ tc / (tc @ tc)
    return welch(slopes[tr], slopes[~tr])[4], welch(slopes[tr], slopes[~tr])[0]


# ------------------------------------------------------------------ 1. the city launch
def panel_block(violate):
    y, tr = simulate_panel(rng, violate=violate)
    ba, po, did = estimators(y, tr)
    df = pd.DataFrame({"y": y.ravel(), "city": np.repeat(np.arange(NC), T), "week": np.tile(np.arange(T), NC)})
    df["D"] = (tr[df["city"].values] & (df["week"].values >= LAUNCH)).astype(int)
    m = smf.ols("y ~ D + C(city) + C(week)", df).fit(cov_type="cluster", cov_kwds={"groups": df["city"]})
    ci = m.conf_int().loc["D"]
    # event study: weekly gap between launch and other cities, relative to each city's own pre-launch mean
    dev = y - y[:, :LAUNCH].mean(1, keepdims=True)
    es = []
    for k in range(T):
        d, se, lo, hi, _ = welch(dev[tr, k], dev[~tr, k])
        es.append({"week": k, "est": f(d), "lo": f(lo), "hi": f(hi)})
    # placebo: pretend the launch happened at week 7, using pre-launch weeks only
    pc = (y[:, 7:LAUNCH].mean(1) - y[:, :7].mean(1))
    pl = welch(pc[tr], pc[~tr])
    pt_p, pt_slope = pretrend_p(y, tr)
    week_means = {"treated": [f(v) for v in y[tr].mean(0)], "control": [f(v) for v in y[~tr].mean(0)]}
    return {
        "naive_before_after": {"est": f(ba[0]), "lo": f(ba[2]), "hi": f(ba[3])},
        "naive_post_only": {"est": f(po[0]), "lo": f(po[2]), "hi": f(po[3])},
        "did": {"est": f(did[0]), "lo": f(did[2]), "hi": f(did[3])},
        "did_twfe": {"est": f(m.params["D"]), "lo": f(ci[0]), "hi": f(ci[1]), "p": f(m.pvalues["D"])},
        "placebo": {"est": f(pl[0]), "lo": f(pl[2]), "hi": f(pl[3]), "p": f(pl[4])},
        "pretrend": {"p": f(pt_p), "slope_gap": f(pt_slope)},
        "event_study": es, "week_means": week_means, "n_treated": int(tr.sum()),
    }


R["panel_clean"] = panel_block(False)
R["panel_violated"] = panel_block(True)
print("panel done", round(time.time() - t0, 1))

# ------------------------------------------------------------------ 2. repeated worlds
N_MC = 600


def monte_carlo(violate):
    est = {k: [] for k in ["naive_before_after", "naive_post_only", "did"]}
    cover = {k: [] for k in est}
    pre_rej = []
    for _ in range(N_MC):
        y, tr = simulate_panel(rng, violate=violate)
        for k, r in zip(est, estimators(y, tr)):
            est[k].append(r[0])
            cover[k].append(r[2] <= TAU <= r[3])
        pre_rej.append(pretrend_p(y, tr)[0] < 0.05)
    out = {}
    for k in est:
        e = np.array(est[k])
        out[k] = {"bias": f(e.mean() - TAU), "rmse": f(np.sqrt(((e - TAU) ** 2).mean())),
                  "coverage": f(np.mean(cover[k])), "mean_est": f(e.mean())}
    out["pretrend_flag_rate"] = f(np.mean(pre_rej))
    return out


R["monte_carlo"] = {"reps": N_MC, "clean": monte_carlo(False), "violated": monte_carlo(True)}
print("mc done", round(time.time() - t0, 1))

# ------------------------------------------------------------------ 3. rider experiment
d = simulate_riders(rng)
n = len(d["y"])
w, y, x = d["w"], d["y"], d["x"]
n1, n0 = int(w.sum()), int((1 - w).sum())
srm_p = stats.chisquare([n1, n0], [n / 2, n / 2]).pvalue
broken = np.r_[np.ones(int(n * 0.52)), np.zeros(n - int(n * 0.52))]
srm_broken_p = stats.chisquare([broken.sum(), n - broken.sum()], [n / 2, n / 2]).pvalue
bal_p = float(stats.ttest_ind(x[w == 1], x[w == 0]).pvalue)

ate = welch(y[w == 1], y[w == 0])
theta = np.cov(y, x)[0, 1] / x.var(ddof=1)
yc = y - theta * (x - x.mean())
ate_c = welch(yc[w == 1], yc[w == 0])
rho = np.corrcoef(y, x)[0, 1]
true_ate = float(d["tau"].mean())
R["experiment"] = {
    "n": n, "n_treated": n1, "n_control": n0, "srm_p": f(srm_p), "srm_broken_p": f(srm_broken_p),
    "balance_p": f(bal_p), "true_ate": true_ate,
    "plain": {"est": f(ate[0]), "lo": f(ate[2]), "hi": f(ate[3])},
    "cuped": {"est": f(ate_c[0]), "lo": f(ate_c[2]), "hi": f(ate_c[3]), "theta": f(theta)},
    "rho": f(rho), "ci_width_ratio": f((ate_c[3] - ate_c[2]) / (ate[3] - ate[2])),
    "sd_plain": f(y.std()), "sd_cuped": f(yc.std()),
}

# CUPED, repeated: does it keep the answer unbiased while shrinking the spread?
pl_e, cu_e, pl_c, cu_c = [], [], [], []
for _ in range(400):
    s = simulate_riders(rng, n=3000)
    ww, yy, xx = s["w"], s["y"], s["x"]
    th = np.cov(yy, xx)[0, 1] / xx.var(ddof=1)
    yy2 = yy - th * (xx - xx.mean())
    a, b = welch(yy[ww == 1], yy[ww == 0]), welch(yy2[ww == 1], yy2[ww == 0])
    tt = s["tau"].mean()
    pl_e.append(a[0]); cu_e.append(b[0]); pl_c.append(a[2] <= tt <= a[3]); cu_c.append(b[2] <= tt <= b[3])
R["cuped_mc"] = {"reps": 400, "n": 3000, "sd_plain": f(np.std(pl_e)), "sd_cuped": f(np.std(cu_e)),
                 "cov_plain": f(np.mean(pl_c)), "cov_cuped": f(np.mean(cu_c))}

# segments: estimate vs the planted truth
seg_rows = []
for s_i, name in enumerate(SEG_NAMES):
    m_ = d["seg"] == s_i
    r = welch(y[m_ & (w == 1)], y[m_ & (w == 0)])
    seg_rows.append({"segment": name, "share": f(m_.mean()), "est": f(r[0]), "lo": f(r[2]), "hi": f(r[3]),
                     "true": f(SEG_TAU[s_i])})
R["segments"] = seg_rows

# power: required riders per arm to detect a given lift, plain vs CUPED
pw = NormalIndPower()
grid = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
R["power"] = [{"mde": g,
               "plain": int(np.ceil(pw.solve_power(g / y.std(), power=0.8, alpha=0.05))),
               "cuped": int(np.ceil(pw.solve_power(g / yc.std(), power=0.8, alpha=0.05)))} for g in grid]
n_need = int(np.ceil(pw.solve_power(true_ate / y.std(), power=0.8, alpha=0.05)))
rej = 0
for _ in range(400):
    s = simulate_riders(rng, n=2 * n_need)
    rej += stats.ttest_ind(s["y"][s["w"] == 1], s["y"][s["w"] == 0]).pvalue < 0.05
R["power_check"] = {"mde": true_ate, "n_per_arm": n_need, "empirical_power": f(rej / 400), "target": 0.8}

# unit of analysis: riders inside cities are not independent
cities = d["city"]
ctrl = w == 0
yc0, g0 = y[ctrl], cities[ctrl]
G = len(np.unique(g0)); N = len(yc0)
means = pd.Series(yc0).groupby(g0).agg(["mean", "count"])
msb = (means["count"] * (means["mean"] - yc0.mean()) ** 2).sum() / (G - 1)
msw = ((yc0 - means["mean"].reindex(g0).values) ** 2).sum() / (N - G)
m0 = (N - (means["count"] ** 2).sum() / N) / (G - 1)
icc = max(0.0, (msb - msw) / (msb + (m0 - 1) * msw))
R["cluster"] = {"icc": f(icc), "riders_per_city": f(N / G), "design_effect": f(1 + (N / G - 1) * icc)}
print("experiment done", round(time.time() - t0, 1))

# ------------------------------------------------------------------ 4. targeting
feats = np.column_stack([d["x"], d["tenure"], d["tier"], d["shift"]])
tau_hat = np.zeros(n)
for tr_i, te_i in KFold(5, shuffle=True, random_state=7).split(feats):
    mk = lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.06, random_state=7)
    m1 = mk().fit(feats[tr_i][w[tr_i] == 1], y[tr_i][w[tr_i] == 1])
    m0_ = mk().fit(feats[tr_i][w[tr_i] == 0], y[tr_i][w[tr_i] == 0])
    tau_hat[te_i] = m1.predict(feats[te_i]) - m0_.predict(feats[te_i])
tau = d["tau"]

q = pd.qcut(tau_hat, 5, labels=False)
qrows = []
for k in range(5):
    m_ = q == k
    r = welch(y[m_ & (w == 1)], y[m_ & (w == 0)])
    qrows.append({"quintile": k + 1, "predicted": f(tau_hat[m_].mean()), "actual": f(r[0]),
                  "lo": f(r[2]), "hi": f(r[3]), "true": f(tau[m_].mean())})
R["quintiles"] = qrows
R["rank_corr"] = f(stats.spearmanr(tau_hat, tau)[0])


def net_true(dec, c):      # exact value per rider, using the known true effects
    return f(np.mean((tau * VALUE - c) * dec))


def gain_ipw(dec, c, yv, ww):
    """Estimated gain vs treating nobody, from the randomised data alone (inverse-propensity
    weighting, p = 0.5). yv is the outcome adjusted by pre-period activity, which keeps the
    estimate unbiased on randomised data and cuts the noise."""
    yv = yv - yv.mean()   # centre: stops a lopsided realised split leaking the outcome level into the estimate
    return np.mean(dec * (VALUE * (ww * yv / 0.5 - (1 - ww) * yv / 0.5) - c))


def policies(c):
    return {"Treat everyone": np.ones(n, int),
            "Model-targeted": (tau_hat * VALUE > c).astype(int),
            "Oracle (knows true effects)": (tau * VALUE > c).astype(int),
            "Treat nobody": np.zeros(n, int)}


pol = policies(COST)
boot_idx = [rng.integers(0, n, n) for _ in range(400)]
prow = []
for name, dec in pol.items():
    bs = np.array([gain_ipw(dec[bi], COST, yc[bi], w[bi]) for bi in boot_idx])
    row = {"policy": name, "true": net_true(dec, COST), "ipw": f(gain_ipw(dec, COST, yc, w)),
           "lo": f(np.percentile(bs, 2.5)), "hi": f(np.percentile(bs, 97.5)), "treated": f(dec.mean())}
    if name in ("Model-targeted", "Oracle (knows true effects)"):
        diff = np.array([gain_ipw(dec[bi], COST, yc[bi], w[bi]) - gain_ipw(pol["Treat everyone"][bi], COST, yc[bi], w[bi])
                         for bi in boot_idx])
        row["vs_all"] = f(gain_ipw(dec, COST, yc, w) - gain_ipw(pol["Treat everyone"], COST, yc, w))
        row["vs_all_lo"], row["vs_all_hi"] = f(np.percentile(diff, 2.5)), f(np.percentile(diff, 97.5))
    prow.append(row)
R["policies"] = prow
grid_rows = []
for c in range(0, 41, 2):
    p_ = policies(c)
    grid_rows.append({"cost": c, **{k: net_true(v, c) for k, v in p_.items() if k != "Treat nobody"},
                      **{k + "|share": f(v.mean()) for k, v in p_.items() if k != "Treat nobody"}})
R["policy_grid"] = grid_rows

(OUT / "results.json").write_text(json.dumps(R, indent=1))
print("written", round(time.time() - t0, 1), "s")
