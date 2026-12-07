"""Rider Growth Experiments: causal methods graded against a known truth (synthetic data)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from statsmodels.stats.power import NormalIndPower

R = json.loads((Path(__file__).parent / "results.json").read_text())
A = R["assumptions"]
TAU = A["tau"]

# ------------------------------------------------------------------ design tokens
BG, PANEL, PANEL_HI = "#0B101D", "#131927", "#181F2F"
HAIR, HAIR_STRONG = "#2B303E", "#424656"
LIME, AMBER, INK, MUTE, RED = "#B8FF2E", "#FFB020", "#EEF0FF", "#A6ABBD", "#FFB4AB"
MONO = "Source Code Pro, monospace"

st.set_page_config(page_title="Rider Growth Experiments", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600&family=Source+Code+Pro:wght@400;500;600&family=Wix+Madefor+Display:wght@600;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Instrument Sans', sans-serif; }}
.stApp {{
  background-color: {BG};
  background-image:
    linear-gradient(to right, rgba(43,48,62,.24) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(43,48,62,.24) 1px, transparent 1px);
  background-size: 64px 64px;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
footer, #MainMenu {{ visibility: hidden; }}
.block-container {{ max-width: 1180px; padding-top: 2.2rem; }}
h1, h2, h3 {{ font-family: 'Wix Madefor Display', sans-serif !important; letter-spacing: -.3px; }}
.eyebrow {{ font-family: {MONO}; font-size: 11px; letter-spacing: .8px; text-transform: uppercase; color: {MUTE}; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
.dot {{ width:8px; height:8px; border-radius:50%; background:{LIME}; box-shadow:0 0 10px {LIME}; display:inline-block; }}
.hero-title {{ font-family:'Wix Madefor Display',sans-serif; font-weight:700; font-size:44px; line-height:1.08; letter-spacing:-.8px; color:{INK}; margin:.4rem 0 .2rem; }}
.verdict {{ font-family:'Wix Madefor Display',sans-serif; font-weight:600; font-size:24px; letter-spacing:-.3px; color:{INK}; }}
.verdict span {{ color:{AMBER}; }}
.tiles {{ display:grid; grid-template-columns:repeat(3,1fr); border:1px solid {HAIR}; border-radius:6px; background:#090E1B; margin:1.2rem 0 .4rem; }}
.tile {{ padding:22px 24px; border-right:1px solid {HAIR}; }}
.tile:last-child {{ border-right:none; }}
.tile .lab {{ font-family:{MONO}; font-size:11px; letter-spacing:.8px; text-transform:uppercase; color:{MUTE}; display:flex; justify-content:space-between; gap:8px; }}
.tile .lab b {{ font-weight:500; color:{LIME}; }}
.tile .lab b.amb {{ color:{AMBER}; }}
.tile .num {{ font-family:'Source Code Pro',monospace; font-weight:600; font-size:50px; line-height:1.15; letter-spacing:-1.5px; margin:14px 0 6px; }}
.num.lime {{ color:{LIME}; text-shadow:0 0 28px rgba(184,255,46,.28), 0 0 8px rgba(184,255,46,.14); }}
.num.amber {{ color:{AMBER}; text-shadow:0 0 26px rgba(255,176,32,.28), 0 0 8px rgba(255,176,32,.14); }}
.tile .sub {{ font-size:12.5px; color:{MUTE}; line-height:1.5; }}
.panel-title {{ font-family:{MONO}; font-size:11px; letter-spacing:.8px; text-transform:uppercase; color:{MUTE}; margin-top:1.2rem; }}
.cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:.6rem 0 1rem; }}
.card {{ background:{PANEL}; border:1px solid {HAIR}; border-radius:6px; padding:16px 18px; }}
.card.best {{ border-color:{LIME}; box-shadow:0 0 0 1px rgba(184,255,46,.25), 0 0 22px rgba(184,255,46,.10); }}
.card .name {{ font-family:{MONO}; font-size:11px; letter-spacing:.6px; text-transform:uppercase; color:{MUTE}; min-height:30px; }}
.card .val {{ font-family:'Source Code Pro',monospace; font-weight:600; font-size:30px; letter-spacing:-.6px; margin:6px 0 2px; }}
.card .val.pos {{ color:{LIME}; text-shadow:0 0 18px rgba(184,255,46,.22); }}
.card .val.neg {{ color:{RED}; }}
.card .share {{ font-family:{MONO}; font-size:11px; color:{MUTE}; }}
.verdict-box {{ border:1px solid {AMBER}; border-left:4px solid {AMBER}; background:rgba(255,176,32,.06); border-radius:6px; padding:14px 18px; color:{INK}; font-size:14.5px; line-height:1.55; margin:.6rem 0; }}
.verdict-box b {{ color:{AMBER}; font-family:{MONO}; font-weight:600; letter-spacing:.4px; }}
.kpi {{ background:{PANEL}; border:1px solid {HAIR}; border-radius:6px; padding:16px 20px; }}
.kpi .num {{ font-family:'Source Code Pro',monospace; font-weight:600; font-size:38px; color:{LIME}; text-shadow:0 0 22px rgba(184,255,46,.25); letter-spacing:-1px; }}
div[data-testid="stTabs"] button[data-baseweb="tab"] {{ font-family:{MONO}; font-size:12px; letter-spacing:.6px; text-transform:uppercase; color:{MUTE}; }}
div[data-testid="stTabs"] button[aria-selected="true"] {{ color:{LIME}; }}
div[data-baseweb="tab-highlight"] {{ background-color:{LIME} !important; height:2px; box-shadow:0 0 10px {LIME}; }}
div[data-baseweb="tab-border"] {{ background-color:{HAIR} !important; }}
div[data-testid="stDataFrame"] {{ border:1px solid {HAIR}; border-radius:6px; }}
div[data-testid="stAlert"] {{ border-radius:6px; }}
@media (max-width: 800px) {{ .tiles {{ grid-template-columns:1fr; }} .tile {{ border-right:none; border-bottom:1px solid {HAIR}; }} .cards {{ grid-template-columns:1fr 1fr; }} .hero-title {{ font-size:32px; }} }}
</style>
""", unsafe_allow_html=True)


def style(fig, h=340, legend_top=True):
    """Dark, editorial chart styling shared by every figure."""
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO, color=MUTE, size=12), margin=dict(t=30, b=10, l=10, r=10),
        xaxis=dict(gridcolor=HAIR, zerolinecolor=HAIR_STRONG, linecolor=HAIR, tickfont=dict(color=MUTE)),
        yaxis=dict(gridcolor=HAIR, zerolinecolor=HAIR_STRONG, linecolor=HAIR, tickfont=dict(color=MUTE)),
        legend=dict(orientation="h", y=1.13 if legend_top else -0.2, font=dict(color=MUTE)),
        hoverlabel=dict(bgcolor=PANEL, font=dict(family=MONO, color=INK)))
    return fig


def money(v):
    return f"-${abs(v):.3f}" if v < 0 else f"+${v:.3f}"


# ------------------------------------------------------------------ hero (numbers from results.json only)
pc, pv = R["panel_clean"], R["panel_violated"]
ba, did = pc["naive_before_after"], pc["did"]
cfg = dict(displayModeBar=False)
st.markdown(f"""
<div class="eyebrow"><span class="dot"></span><span>Synthetic world, known truth</span><span>//</span><span>{A['cities']} cities x {A['weeks']} weeks</span><span>//</span><span>{R['experiment']['n']:,} riders in the randomised test</span><span>//</span><span style="color:{AMBER}">Simulation, not real rider data</span></div>
<div class="hero-title">Rider Growth Experiments</div>
<div class="verdict">Naive says +{ba['est']:.2f}. <span>The truth is +{TAU:.2f}.</span></div>
<div class="tiles">
<div class="tile"><div class="lab"><span>Naive before / after</span><b class="amb">Biased</b></div>
<div class="num amber">+{ba['est']:.2f}</div>
<div class="sub">Extra active days per rider per week. The festive season is counted as incentive effect: an interval of [+{ba['lo']:.2f}, +{ba['hi']:.2f}] that misses the truth.</div></div>
<div class="tile"><div class="lab"><span>Difference-in-differences</span><b>Recovers it</b></div>
<div class="num lime">+{did['est']:.2f}</div>
<div class="sub">95% CI [+{did['lo']:.2f}, +{did['hi']:.2f}], clustered by city. The planted truth of +{TAU:.2f} is inside it.</div></div>
<div class="tile"><div class="lab"><span>Planted true effect</span><b>Ground truth</b></div>
<div class="num" style="color:{INK}">+{TAU:.2f}</div>
<div class="sub">Set by the simulator, so every method can be graded. Real data never tells you this.</div></div>
</div>
""", unsafe_allow_html=True)

t1, t2, t3, t4, t5, t6 = st.tabs(["The world", "Naive vs causal", "Can you trust it?", "Run a test",
                                  "Does targeting work?", "Limits"])

# ------------------------------------------------------------------ tab 1
with t1:
    st.markdown('<div class="panel-title">01 // why simulate</div>', unsafe_allow_html=True)
    st.markdown("""
On real data you never learn the true effect, so you can never prove a method is right. Here the world is
built by a simulator with the answer planted in it, which lets every method be graded: did it recover the truth,
and how often would it have been fooled?
""")
    st.markdown('<div class="panel-title">02 // the two worlds</div>', unsafe_allow_html=True)
    st.markdown(f"""
<div class="cards" style="grid-template-columns:1fr 1fr">
<div class="card"><div class="name">World 1: city launch</div>
<div style="color:{INK};font-size:14px;line-height:1.55;margin-top:6px">An incentive launches in {pc['n_treated']} of {A['cities']} cities at week {A['launch_week']}. Strong cities are picked first, and a festive-season bump lifts <b>every</b> city at the same moment. True effect: +{TAU:.2f} active days per rider per week.</div></div>
<div class="card"><div class="name">World 2: randomised rider test</div>
<div style="color:{INK};font-size:14px;line-height:1.55;margin-top:6px">{R['experiment']['n']:,} riders, 50/50 assignment. The effect depends on the rider: <b>+0.90</b> for new riders, <b>+0.25</b> for regulars, <b>0.00</b> for veterans, who are already at their ceiling.</div></div>
</div>
""", unsafe_allow_html=True)
    st.markdown('<div class="panel-title">03 // what each tab proves</div>', unsafe_allow_html=True)
    st.markdown("""
- **Naive vs causal.** Two obvious comparisons are badly wrong; difference-in-differences is right.
- **Can you trust it?** Repeat the world 600 times: how biased, how often is the interval right, and does the parallel-trends check catch a broken world?
- **Run a test.** Sample-ratio check, CUPED variance reduction, a sample-size calculator, and why riders inside a city are not independent.
- **Does targeting work?** When an effect really differs by rider, a model can find who to treat, and the gain is checked against the truth.
""")

# ------------------------------------------------------------------ tab 2
with t2:
    st.markdown('<div class="panel-title">01 // three ways to read the same launch</div>', unsafe_allow_html=True)
    rows = [("Naive before / after", pc["naive_before_after"], AMBER),
            ("Launch vs other cities, after", pc["naive_post_only"], AMBER),
            ("Difference-in-differences", pc["did"], LIME)]
    fig = go.Figure()
    for name, r, col in rows:
        fig.add_scatter(x=[r["est"]], y=[name], mode="markers", marker=dict(color=col, size=12),
                        error_x=dict(type="data", symmetric=False, color=col, thickness=1.8, width=5,
                                     array=[r["hi"] - r["est"]], arrayminus=[r["est"] - r["lo"]]), showlegend=False)
    fig.add_vline(x=TAU, line_color=INK, line_dash="dot")
    fig.add_annotation(x=TAU, y=1.08, yref="paper", text=f"true effect +{TAU:.2f}", showarrow=False,
                       font=dict(color=INK, family=MONO, size=11))
    fig.update_layout(xaxis_title="Estimated extra active days per rider per week (95% CI)")
    st.plotly_chart(style(fig, 280), width="stretch", config=cfg)
    st.caption("Before/after credits the festive season to the incentive. Comparing launch cities with the rest "
               "also fails, because launch cities were already the strongest ones. Only the double difference removes both.")
    st.markdown('<div class="panel-title">02 // what the data looks like</div>', unsafe_allow_html=True)
    wm = pc["week_means"]
    wk = list(range(A["weeks"]))
    f2 = go.Figure()
    f2.add_scatter(x=wk, y=wm["treated"], name="Launch cities", line=dict(color=LIME, width=2.4))
    f2.add_scatter(x=wk, y=wm["control"], name="Other cities", line=dict(color="#8B93A8", width=2.4))
    f2.add_vline(x=A["launch_week"] - 0.5, line_color=AMBER, line_dash="dot")
    f2.update_layout(xaxis_title="Week (launch at the dotted line)", yaxis_title="Active days per rider per week")
    st.plotly_chart(style(f2, 320), width="stretch", config=cfg)
    st.markdown('<div class="panel-title">03 // event study: gap versus each city\'s own pre-launch level</div>',
                unsafe_allow_html=True)
    es = pd.DataFrame(pc["event_study"])
    f3 = go.Figure()
    f3.add_scatter(x=es["week"], y=es["est"], mode="markers", marker=dict(color=LIME, size=8),
                   error_y=dict(type="data", symmetric=False, color=AMBER, thickness=1.4, width=3,
                                array=es["hi"] - es["est"], arrayminus=es["est"] - es["lo"]), showlegend=False)
    f3.add_hline(y=0, line_color=HAIR_STRONG)
    f3.add_hline(y=TAU, line_color=INK, line_dash="dot", opacity=.6)
    f3.add_vline(x=A["launch_week"] - 0.5, line_color=AMBER, line_dash="dot")
    f3.update_layout(xaxis_title="Week", yaxis_title="Gap, launch minus other cities")
    st.plotly_chart(style(f3, 320), width="stretch", config=cfg)
    st.caption("Before launch the gap hovers around zero (parallel trends look fine). After launch it settles at the true effect.")

# ------------------------------------------------------------------ tab 3
with t3:
    st.markdown('<div class="panel-title">01 // pick a world</div>', unsafe_allow_html=True)
    world = st.radio("World", ["Parallel trends hold", "Parallel trends broken"], horizontal=True,
                     label_visibility="collapsed")
    broken = world.endswith("broken")
    p = pv if broken else pc
    mc = R["monte_carlo"]["violated" if broken else "clean"]
    a, b, c_ = st.columns(3)
    col_ = AMBER if broken else LIME
    ptp = p["pretrend"]["p"]
    pt_txt = "&lt; 0.0001" if ptp < 1e-4 else f"{ptp:.2f}"
    pl_txt = f"{p['placebo']['est']:+.2f}"
    dd_txt = f"+{p['did']['est']:.2f}"
    a.markdown(f'<div class="kpi"><div class="eyebrow">DiD estimate (one world)</div><div class="num" style="color:{col_}">{dd_txt}</div></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="kpi"><div class="eyebrow">Pre-trend test p-value</div><div class="num" style="color:{col_}">{pt_txt}</div></div>', unsafe_allow_html=True)
    c_.markdown(f'<div class="kpi"><div class="eyebrow">Placebo launch at week 7</div><div class="num" style="color:{col_}">{pl_txt}</div></div>', unsafe_allow_html=True)
    if broken:
        st.markdown(f'<div class="verdict-box"><b>WARNING</b> &nbsp; Launch cities were already growing faster. '
                    f'Difference-in-differences now reads +{p["did"]["est"]:.2f} against a truth of +{TAU:.2f}, and its '
                    f'interval looks tight, so it is confidently wrong. The pre-trend test and the placebo launch both fire, '
                    f'which is the only reason you would know.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="verdict-box"><b>READ-OUT</b> &nbsp; Parallel trends hold, so the double difference is '
                    "unbiased. The placebo launch finds nothing, as it should.</div>", unsafe_allow_html=True)
    es2 = pd.DataFrame(p["event_study"])
    f4 = go.Figure()
    f4.add_scatter(x=es2["week"], y=es2["est"], mode="markers", marker=dict(color=AMBER if broken else LIME, size=8),
                   error_y=dict(type="data", symmetric=False, color=HAIR_STRONG, thickness=1.4, width=3,
                                array=es2["hi"] - es2["est"], arrayminus=es2["est"] - es2["lo"]), showlegend=False)
    f4.add_hline(y=0, line_color=HAIR_STRONG)
    f4.add_hline(y=TAU, line_color=INK, line_dash="dot", opacity=.6)
    f4.add_vline(x=A["launch_week"] - 0.5, line_color=AMBER, line_dash="dot")
    f4.update_layout(xaxis_title="Week", yaxis_title="Gap, launch minus other cities")
    st.plotly_chart(style(f4, 300), width="stretch", config=cfg)
    st.markdown(f'<div class="panel-title">02 // the same world repeated {R["monte_carlo"]["reps"]} times</div>',
                unsafe_allow_html=True)
    names = {"naive_before_after": "Naive before / after", "naive_post_only": "Launch vs other cities, after",
             "did": "Difference-in-differences"}
    tb = pd.DataFrame([{"Method": names[k], "Average estimate": f"{mc[k]['mean_est']:+.3f}",
                        "Bias": f"{mc[k]['bias']:+.3f}", "Typical error (RMSE)": f"{mc[k]['rmse']:.3f}",
                        "95% interval right": f"{mc[k]['coverage']:.0%}"} for k in names])
    st.dataframe(tb, hide_index=True, width="stretch")
    cl, br = R["monte_carlo"]["clean"]["pretrend_flag_rate"], R["monte_carlo"]["violated"]["pretrend_flag_rate"]
    st.markdown(f"The pre-trend test raised a flag in **{cl:.0%}** of worlds where trends were parallel "
                f"(the expected false-alarm rate) and in **{br:.1%}** of worlds where they were broken.")

# ------------------------------------------------------------------ tab 4
with t4:
    E = R["experiment"]
    st.markdown('<div class="panel-title">01 // before reading any result: was the test run correctly?</div>',
                unsafe_allow_html=True)
    a, b, c_ = st.columns(3)
    a.markdown(f'<div class="kpi"><div class="eyebrow">Split: {E["n_treated"]:,} vs {E["n_control"]:,}</div><div class="num">p = {E["srm_p"]:.3f}</div></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="kpi"><div class="eyebrow">Broken 52/48 assignment</div><div class="num" style="color:{AMBER}">p &lt; 0.0001</div></div>', unsafe_allow_html=True)
    c_.markdown(f'<div class="kpi"><div class="eyebrow">Pre-period balance</div><div class="num">p = {E["balance_p"]:.2f}</div></div>', unsafe_allow_html=True)
    st.caption("Sample-ratio mismatch alarm at p < 0.001, the usual convention. The 52/48 case shows the check firing "
               "when assignment is genuinely broken. The real split sits above the alarm line.")
    st.markdown('<div class="panel-title">02 // CUPED: use each rider\'s own history to cut the noise</div>', unsafe_allow_html=True)
    pl, cu = E["plain"], E["cuped"]
    f5 = go.Figure()
    for name, r, col in [("Plain difference", pl, "#8B93A8"), ("With CUPED", cu, LIME)]:
        f5.add_scatter(x=[r["est"]], y=[name], mode="markers", marker=dict(color=col, size=12),
                       error_x=dict(type="data", symmetric=False, color=col, thickness=1.8, width=5,
                                    array=[r["hi"] - r["est"]], arrayminus=[r["est"] - r["lo"]]), showlegend=False)
    f5.add_vline(x=E["true_ate"], line_color=INK, line_dash="dot")
    f5.add_annotation(x=E["true_ate"], y=1.12, yref="paper", text=f"true effect +{E['true_ate']:.2f}", showarrow=False,
                      font=dict(color=INK, family=MONO, size=11))
    f5.update_layout(xaxis_title="Estimated extra active days per rider per week (95% CI)")
    st.plotly_chart(style(f5, 240), width="stretch", config=cfg)
    cm = R["cuped_mc"]
    st.markdown(f"CUPED narrows the interval to **{E['ci_width_ratio']:.0%}** of its plain width (the rider's own "
                f"pre-period activity correlates {E['rho']:.2f} with the outcome). Repeated {cm['reps']} times it stays "
                f"unbiased: the spread of estimates drops from {cm['sd_plain']:.3f} to {cm['sd_cuped']:.3f} and the "
                f"interval is right {cm['cov_cuped']:.0%} of the time (plain: {cm['cov_plain']:.0%}).")
    st.markdown('<div class="panel-title">03 // how many riders do you need?</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    mde = c1.slider("Smallest lift worth detecting (active days)", 0.05, 0.50, 0.20, 0.05)
    pw_ = c2.select_slider("Power", options=[0.7, 0.8, 0.9], value=0.8)
    icc = c3.slider("City clustering (ICC)", 0.0, 0.10, float(round(R["cluster"]["icc"], 3)), 0.005)
    npw = NormalIndPower()
    n_plain = int(np.ceil(npw.solve_power(mde / E["sd_plain"], power=pw_, alpha=0.05)))
    n_cup = int(np.ceil(npw.solve_power(mde / E["sd_cuped"], power=pw_, alpha=0.05)))
    m = R["cluster"]["riders_per_city"]
    de = 1 + (m - 1) * icc
    st.markdown(f"""
<div class="cards" style="grid-template-columns:repeat(3,1fr)">
<div class="card"><div class="name">Riders per arm, plain</div><div class="val" style="color:{INK}">{n_plain:,}</div></div>
<div class="card best"><div class="name">Riders per arm, with CUPED</div><div class="val pos">{n_cup:,}</div></div>
<div class="card"><div class="name">If whole cities are randomised</div><div class="val" style="color:{AMBER}">{int(np.ceil(n_cup * de)):,}</div><div class="share">riders per arm, design effect {de:.1f}x</div></div>
</div>""", unsafe_allow_html=True)
    st.caption(f"Two-sided test at 5% significance. At the planned size the simulated test reaches "
               f"{R['power_check']['empirical_power']:.0%} power against an 80% target. Riders in one city share local "
               f"conditions (measured ICC {R['cluster']['icc']:.3f}, about {m:.0f} riders per city), so randomising "
               "cities needs far more riders than randomising individuals, and treating riders as independent would "
               "overstate certainty.")

# ------------------------------------------------------------------ tab 5
with t5:
    st.markdown('<div class="panel-title">01 // does the model find the riders worth treating?</div>', unsafe_allow_html=True)
    q = R["quintiles"]
    qx = [f"Q{r['quintile']}" for r in q]
    f6 = go.Figure()
    f6.add_bar(x=qx, y=[r["predicted"] for r in q], name="Model's predicted effect", marker_color=HAIR_STRONG)
    f6.add_bar(x=qx, y=[r["actual"] for r in q], name="Measured in the experiment (95% CI)", marker_color=LIME,
               error_y=dict(type="data", symmetric=False, color=AMBER, thickness=1.6, width=4,
                            array=[r["hi"] - r["actual"] for r in q], arrayminus=[r["actual"] - r["lo"] for r in q]))
    f6.add_scatter(x=qx, y=[r["true"] for r in q], name="Planted truth", mode="markers",
                   marker=dict(color=INK, size=11, symbol="diamond"))
    f6.update_layout(barmode="group", yaxis_title="Extra active days per week",
                     xaxis_title="Riders grouped by predicted effect (out of fold)")
    st.plotly_chart(style(f6, 340), width="stretch", config=cfg)
    st.caption(f"Rank correlation between predicted and true effect: {R['rank_corr']:.2f}. Predictions are honest "
               "(out of fold), and the measured bars land on the planted truth.")
    st.markdown('<div class="panel-title">02 // set the economics (assumptions, not data)</div>', unsafe_allow_html=True)
    cost = st.slider("Incentive cost per treated rider-week", 0, 40, int(A["cost_per_rider"]), 2)
    row = next(r for r in R["policy_grid"] if r["cost"] == cost)
    items = [("Treat everyone", row["Treat everyone"], row["Treat everyone|share"]),
             ("Model-targeted", row["Model-targeted"], row["Model-targeted|share"]),
             ("Oracle (knows true effects)", row["Oracle (knows true effects)"], row["Oracle (knows true effects)|share"])]
    best = max(range(3), key=lambda i: items[i][1] if i != 2 else -1e9)
    html = '<div class="cards" style="grid-template-columns:repeat(3,1fr)">'
    for i, (name, val, share) in enumerate(items):
        html += (f'<div class="card{" best" if i == best else ""}"><div class="name">{name}</div>'
                 f'<div class="val {"pos" if val >= 0 else "neg"}">{"-" if val < 0 else "+"}₹{abs(val):.2f}</div>'
                 f'<div class="share">{share:.0%} of riders treated</div></div>')
    st.markdown(html + "</div>", unsafe_allow_html=True)
    st.caption(f"Net value per rider-week at ₹{A['value_per_day']:.0f} per extra active day, computed exactly from the "
               "planted effects. The oracle is the ceiling no real model can beat.")
    gd = pd.DataFrame(R["policy_grid"])
    f7 = go.Figure()
    for col, name, colr, dash in [("Treat everyone", "Treat everyone", INK, "solid"),
                                  ("Model-targeted", "Model-targeted", LIME, "solid"),
                                  ("Oracle (knows true effects)", "Oracle", AMBER, "dot")]:
        f7.add_scatter(x=gd["cost"], y=gd[col], name=name, line=dict(color=colr, dash=dash, width=2.4))
    f7.add_vline(x=cost, line_color=LIME, line_dash="dot", opacity=.6)
    f7.add_hline(y=0, line_color=HAIR_STRONG)
    f7.update_layout(xaxis_title="Cost per treated rider-week", yaxis_title="Net value per rider-week")
    st.plotly_chart(style(f7, 320), width="stretch", config=cfg)
    st.markdown('<div class="panel-title">03 // what an analyst could actually estimate (base case)</div>', unsafe_allow_html=True)
    pol = [r for r in R["policies"] if r["policy"] != "Treat nobody"]
    mt = next(r for r in pol if r["policy"] == "Model-targeted")
    st.dataframe(pd.DataFrame([{"Policy": r["policy"], "Estimated from the test": f"{r['ipw']:.2f}",
                                "95% CI": f"{r['lo']:.2f} to {r['hi']:.2f}", "True value": f"{r['true']:.2f}"}
                               for r in pol]), hide_index=True, width="stretch")
    st.markdown(f'<div class="verdict-box"><b>VERDICT</b> &nbsp; Here the effect really does differ by rider, and the model '
                f'earns it: targeting beats treating everyone by {mt["vs_all"]:.2f} per rider-week '
                f'(95% CI {mt["vs_all_lo"]:.2f} to {mt["vs_all_hi"]:.2f}), and the test-based estimates land on the '
                f'true values. The companion project found no such proof on real e-mail data, which is the point: the '
                f'method works when the signal exists, so a null on real data is informative, not a tooling failure.</div>',
                unsafe_allow_html=True)

# ------------------------------------------------------------------ tab 6
with t6:
    st.markdown('<div class="panel-title">01 // what this does and does not show</div>', unsafe_allow_html=True)
    st.markdown("""
- **Simulation.** Every number here comes from a simulator, not from riders. It shows how methods behave when the truth is known; it does not show what any real incentive did.
- **A friendly world.** Real launches have spillovers between cities, staggered rollouts, effects that fade, and messier trends. This world has one launch week and a constant effect, which flatters difference-in-differences.
- **Parallel trends is an assumption.** It can be checked before launch (event study, pre-trend test, placebo) but never proven. The broken-world view shows what happens when it fails.
- **Planted segments.** The three rider segments and their effects were written into the simulator, so recovering them is a test of the method, not a discovery.
- **Assumptions, not data.** Value per extra active day (40) and cost per treated rider-week (12) are assumptions; change the cost in the targeting tab.
- **Declared in advance vs added later.** Estimators, metrics and the targeting model were fixed before any result was seen. One analysis fix came after the first look: the policy-value estimate was too noisy because a slightly lopsided realised split leaked the outcome level into it, so the outcome is now centred and adjusted by pre-period activity.
- **Method notes.** City-level intervals use cluster-robust errors (two-way fixed effects) and city-change t-tests; targeting uses out-of-fold predictions (5-fold) and inverse-propensity weighting on the randomised assignment; bootstrap intervals use 400 resamples.
""")
