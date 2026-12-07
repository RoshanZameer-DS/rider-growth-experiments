# Rider Growth Experiments

**Do the causal methods actually work? A synthetic rider-city world where the true answer is known, so every method can be graded.**

**Live app: <https://rider-growth-experiments.streamlit.app/>**

Real data never tells you the true effect of an incentive, so you can never prove a method is right. This project builds a simulated world with the answer planted in it, then tests the methods a growth team relies on: difference-in-differences for city launches, A/B tooling for rider experiments (sample-ratio check, CUPED, power, clustering), and uplift targeting.

It is the companion to [rider-incentive-uplift](https://github.com/RoshanZameer-DS/rider-incentive-uplift), which analysed a real randomised e-mail test and found the average effect real but targeting unproven. This project shows why a null like that is informative: the same approach recovers the truth, and finds the targeting gain, when the signal exists.

**All data here is simulated. Nothing in this repository is real rider data.**

## Headline results

True effect of the city launch: **+0.45 active days per rider per week** (planted).

| Method (one launch) | Estimate | 95% CI |
|---|---|---|
| Naive before / after | +0.76 | +0.72 to +0.80 |
| Launch cities vs other cities, after | +0.78 | +0.52 to +1.03 |
| **Difference-in-differences** | **+0.43** | **+0.37 to +0.49** |

Repeating the world 600 times:

| | Naive before / after | Launch vs others | Difference-in-differences |
|---|---|---|---|
| Bias, parallel trends hold | +0.30 | +0.46 | **+0.00** |
| 95% interval right | 0% | 14% | **95%** |
| Bias, parallel trends broken | +0.62 | +0.97 | +0.32 |
| 95% interval right | 0% | 0% | 0% |

- When trends are parallel, the double difference is unbiased and its interval is honest.
- When they are not, it is confidently wrong. The pre-trend test flags the broken world in 99.7% of runs, and in 5% of clean runs (the expected false-alarm rate). The placebo launch at week 7 also fires.
- The festive season hits every city at once, which is why before/after fails; launch cities were already the strongest, which is why launch-vs-others fails.

Rider experiment (24,000 riders, 50/50):

- **Sample-ratio check** passes on the real split (p 0.054, alarm line p < 0.001) and fires on a broken 52/48 assignment.
- **CUPED** (using each rider's own pre-period activity, correlation 0.67) narrows the interval to 74% of its plain width. Over 400 repeats it stays unbiased (interval right 94% vs 96% plain).
- **Power**: 830 riders per arm to detect +0.20 active days plain, 463 with CUPED. At the planned size the simulated test reaches 80% power against an 80% target.
- **Clustering**: riders in one city share conditions (ICC 0.029, about 304 riders per city), so randomising whole cities needs about 9.6x the riders. Treating riders as independent would overstate certainty.
- **Targeting**: the effect differs by rider segment (+0.90 new, +0.25 regular, 0.00 veteran), the out-of-fold model ranks riders well (rank correlation 0.78), and at 40 per extra active day and 12 cost per treated rider it beats treating everyone by 3.19 per rider-week (95% CI 2.36 to 3.90). Test-based estimates land on the true values (model 6.99 vs 6.83 true; treat-everyone 3.80 vs 3.88).

## Declared in advance, and what was not

Fixed before any result was seen: the estimators (two-way fixed effects, clustered by city), the metrics (bias against the planted truth, interval coverage over repeated worlds), CUPED, and the out-of-fold T-learner for targeting.

Added after the first look: the policy-value estimate was too noisy, because a slightly lopsided realised split (11,851 vs 12,149) leaked the outcome level into the inverse-propensity estimate. The outcome is now centred and adjusted by pre-period activity, which is valid on randomised data. Intervals tightened from roughly +/-3.6 to +/-1.1.

## Limits

- **Simulation.** It shows how methods behave when the truth is known, not what any real incentive did.
- **A friendly world.** One launch week, a constant effect and no spillovers between cities flatter difference-in-differences. Real launches are messier.
- **Parallel trends is an assumption.** It can be checked, never proven.
- **Planted segments.** Recovering them tests the method; it is not a discovery.
- **Assumptions, not data.** Value per extra active day (40) and cost per treated rider-week (12).

## Run it

```
pip install -r requirements.txt
python src/run_analysis.py      # about 15 seconds, writes results/results.json
streamlit run app/streamlit_app.py
```

## Layout

```
src/simulate.py        the simulated world and its planted truth
src/run_analysis.py    all methods, repeated worlds, targeting, results.json
app/                   Streamlit explorer (results.json, requirements)
.streamlit/            dark theme
```
