"""
app.py  ·  YourCabs — Cancellation Risk Console
================================================
A dispatch-style operations dashboard that predicts whether a new cab
booking is likely to be cancelled, and explains why.

Run locally:   streamlit run app.py
"""

import json
from datetime import datetime, time, date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import preprocessing as pp

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "YourCabs.csv"
MODELS = HERE / "models"

# ----- design tokens (kept in sync with the injected CSS) ------------------
INK     = "#0B1221"
INK2    = "#131C31"
AMBER   = "#FFB020"
AMBER_D = "#F59E0B"
GO      = "#15B881"
STOP    = "#F0436A"
MUTED   = "#64748B"
LINE    = "#E2E8F0"
PAPER   = "#F4F6FB"

st.set_page_config(
    page_title="YourCabs · Cancellation Risk Console",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Styling — "Night Dispatch": taxi amber, signal-light risk colours,
# mechanical display type. Most surfaces are hand-built HTML cards so the
# look does not depend on Streamlit's internal class names.
# --------------------------------------------------------------------------- #
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600&family=Space+Mono:wght@400;700&display=swap');

:root {{
  --ink:{INK}; --ink2:{INK2}; --amber:{AMBER}; --amber-d:{AMBER_D};
  --go:{GO}; --stop:{STOP}; --muted:{MUTED}; --line:{LINE}; --paper:{PAPER};
}}

html, body, [class*="css"] {{ font-family:'Inter',sans-serif; }}
.stApp {{ background:
   radial-gradient(900px 500px at 100% -10%, #1b2740 0%, rgba(27,39,64,0) 55%),
   var(--paper); }}
.block-container {{ padding-top:1.4rem; padding-bottom:3rem; max-width:1200px; }}

/* hide default chrome */
#MainMenu, header[data-testid="stHeader"], footer {{ visibility:hidden; height:0; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{
  background:linear-gradient(180deg,var(--ink) 0%, #0c1526 100%);
  border-right:1px solid #1f2c47;
}}
section[data-testid="stSidebar"] * {{ color:#C7D2E5; }}
section[data-testid="stSidebar"] .sb-brand {{
  font-family:'Space Grotesk'; font-weight:700; font-size:1.18rem;
  color:#fff; letter-spacing:.2px; line-height:1.1;
}}
section[data-testid="stSidebar"] .sb-brand b {{ color:var(--amber); }}
section[data-testid="stSidebar"] .sb-tag {{
  font-family:'Space Mono'; font-size:.62rem; letter-spacing:2px;
  text-transform:uppercase; color:#5e6f8c; margin-top:2px;
}}
section[data-testid="stSidebar"] .stRadio label {{
  font-family:'Space Grotesk'; font-size:.95rem; font-weight:500;
}}
section[data-testid="stSidebar"] hr {{ border-color:#1f2c47; }}

/* ---------- hero ---------- */
.hero {{
  background:
    radial-gradient(600px 220px at 88% -40%, rgba(255,176,32,.20), transparent 60%),
    linear-gradient(135deg,var(--ink) 0%, var(--ink2) 100%);
  border:1px solid #233354; border-radius:20px;
  padding:30px 34px; color:#fff; position:relative; overflow:hidden;
  box-shadow:0 18px 40px -22px rgba(11,18,33,.7);
}}
.hero::after {{
  content:""; position:absolute; right:-40px; top:-40px; width:230px; height:230px;
  background:
    repeating-linear-gradient(90deg,#1d2a47 0 9px, transparent 9px 22px);
  opacity:.5; transform:rotate(8deg);
}}
.hero .eyebrow {{
  font-family:'Space Mono'; font-size:.66rem; letter-spacing:3px;
  text-transform:uppercase; color:var(--amber); display:flex; gap:9px; align-items:center;
}}
.hero .eyebrow .dot {{ width:7px; height:7px; border-radius:50%; background:var(--go);
  box-shadow:0 0 0 3px rgba(21,184,129,.25); }}
.hero h1 {{
  font-family:'Space Grotesk'; font-weight:700; font-size:2.15rem;
  margin:.5rem 0 .35rem; line-height:1.06; letter-spacing:-.5px;
}}
.hero h1 span {{ color:var(--amber); }}
.hero p {{ color:#aab8d4; font-size:.97rem; max-width:640px; margin:0; line-height:1.5; }}

/* ---------- section eyebrow ---------- */
.sec {{ margin:30px 0 14px; }}
.sec .kx {{ font-family:'Space Mono'; font-size:.66rem; letter-spacing:3px;
  text-transform:uppercase; color:var(--amber-d); }}
.sec .kx::before {{ content:"▸ "; color:var(--amber); }}
.sec h2 {{ font-family:'Space Grotesk'; font-weight:700; font-size:1.35rem;
  color:var(--ink); margin:.15rem 0 0; letter-spacing:-.3px; }}
.sec p {{ color:var(--muted); font-size:.9rem; margin:.25rem 0 0; }}

/* ---------- cards / kpis ---------- */
.card {{ background:#fff; border:1px solid var(--line); border-radius:16px;
  padding:18px 20px; box-shadow:0 10px 26px -22px rgba(11,18,33,.35); height:100%; }}
.kpi {{ background:#fff; border:1px solid var(--line); border-radius:16px;
  padding:16px 18px 15px; position:relative; overflow:hidden; height:100%;
  box-shadow:0 10px 26px -22px rgba(11,18,33,.4); }}
.kpi::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px;
  background:var(--amber); }}
.kpi.go::before {{ background:var(--go); }}
.kpi.stop::before {{ background:var(--stop); }}
.kpi.ink::before {{ background:var(--ink); }}
.kpi .l {{ font-family:'Space Mono'; font-size:.6rem; letter-spacing:1.5px;
  text-transform:uppercase; color:var(--muted); }}
.kpi .v {{ font-family:'Space Grotesk'; font-weight:700; font-size:1.85rem;
  color:var(--ink); line-height:1.05; margin-top:5px; }}
.kpi .s {{ font-size:.74rem; color:var(--muted); margin-top:3px; }}

/* chips */
.chips {{ display:flex; flex-wrap:wrap; gap:8px; }}
.chip {{ font-family:'Space Grotesk'; font-size:.8rem; font-weight:500; padding:7px 12px;
  border-radius:999px; border:1px solid var(--line); display:flex; gap:7px; align-items:center; }}
.chip.up {{ background:rgba(240,67,106,.08); border-color:rgba(240,67,106,.3); color:#b21e44; }}
.chip.down {{ background:rgba(21,184,129,.08); border-color:rgba(21,184,129,.3); color:#0a7d57; }}
.chip.flat {{ background:#f6f8fc; color:var(--muted); }}
.chip b {{ font-family:'Space Mono'; }}

/* verdict stamp */
.stamp {{ border-radius:16px; padding:20px 22px; color:#fff; text-align:center;
  font-family:'Space Grotesk'; box-shadow:0 14px 30px -18px rgba(0,0,0,.5); }}
.stamp .lab {{ font-family:'Space Mono'; font-size:.64rem; letter-spacing:2.5px;
  text-transform:uppercase; opacity:.85; }}
.stamp .big {{ font-size:1.7rem; font-weight:700; margin-top:4px; line-height:1.1; }}
.stamp .sub {{ font-size:.82rem; opacity:.92; margin-top:6px; font-family:'Inter'; }}

.pill {{ display:inline-block; font-family:'Space Mono'; font-size:.6rem; letter-spacing:1.5px;
  text-transform:uppercase; padding:3px 9px; border-radius:999px; }}
.pill.amber {{ background:rgba(255,176,32,.16); color:#9a6a00; border:1px solid rgba(255,176,32,.4); }}

.small {{ color:var(--muted); font-size:.82rem; }}
.mono {{ font-family:'Space Mono'; }}
.dataframe tbody tr:hover {{ background:#fbfcfe; }}

div[data-testid="stMetricValue"] {{ font-family:'Space Grotesk'; }}
.stButton>button {{ font-family:'Space Grotesk'; font-weight:600; border-radius:11px;
  border:1px solid var(--amber-d); background:var(--amber); color:#3a2a00;
  padding:.55rem 1.1rem; box-shadow:0 8px 18px -10px rgba(245,158,11,.7); }}
.stButton>button:hover {{ background:var(--amber-d); color:#1f1500; border-color:var(--amber-d); }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

PLOTLY_FONT = dict(family="Inter, sans-serif", color=INK, size=13)


def style_fig(fig, height=360, legend=True):
    fig.update_layout(
        template="plotly_white",
        font=PLOTLY_FONT,
        height=height,
        margin=dict(l=10, r=10, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title_font=dict(family="Space Grotesk", size=15, color=INK),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
    )
    fig.update_xaxes(gridcolor="#EDF1F7", zeroline=False, title_font=dict(size=12))
    fig.update_yaxes(gridcolor="#EDF1F7", zeroline=False, title_font=dict(size=12))
    return fig


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_model():
    model = joblib.load(MODELS / "best_model.pkl")
    art = joblib.load(MODELS / "artifacts.pkl")
    metrics = json.loads((MODELS / "metrics.json").read_text())
    return model, art, metrics


@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(DATA)
    fd = pd.to_datetime(df["from_date"], errors="coerce", dayfirst=True)
    bc = pd.to_datetime(df["booking_created"], errors="coerce", dayfirst=True)
    df["lead_min"] = (fd - bc).dt.total_seconds() / 60.0
    df["from_hour"] = fd.dt.hour
    df["from_dow"] = fd.dt.day_name()
    df["distance_km"] = pp.haversine_km(
        df["from_lat"].fillna(df["from_lat"].median()),
        df["from_long"].fillna(df["from_long"].median()),
        df["to_lat"].fillna(df["to_lat"].median()),
        df["to_long"].fillna(df["to_long"].median()),
    )
    df["channel"] = np.where(
        df["mobile_site_booking"] == 1, "Mobile site",
        np.where(df["online_booking"] == 1, "Online (website)", "Desktop / Other"),
    )
    df["travel"] = df["travel_type_id"].map(
        {1: "Long distance", 2: "Point-to-point", 3: "Hourly rental"}
    )
    return df


try:
    MODEL, ART, METRICS = load_model()
    MODEL_OK = True
except Exception as e:  # pragma: no cover
    MODEL_OK = False
    MODEL_ERR = str(e)

DF = load_data()


# --------------------------------------------------------------------------- #
# Sidebar / navigation
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(
        '<div class="sb-brand">🚕 Your<b>Cabs</b> Console</div>'
        '<div class="sb-tag">Cancellation Risk · Bangalore</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<hr/>", unsafe_allow_html=True)
    page = st.radio(
        "Navigate",
        ["Overview", "Data Insights", "Live Prediction", "Model Performance", "About"],
        label_visibility="collapsed",
    )
    st.markdown("<hr/>", unsafe_allow_html=True)
    if MODEL_OK:
        st.markdown(
            f'<div class="sb-tag">Deployed model</div>'
            f'<div style="font-family:Space Grotesk;font-weight:600;color:#fff;'
            f'font-size:1rem;margin-top:2px">{METRICS["best_model"]}</div>'
            f'<div class="sb-tag" style="margin-top:8px">ROC-AUC '
            f'<span style="color:{AMBER}">{METRICS["models"][METRICS["best_model"]]["roc_auc"]:.3f}</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="sb-tag" style="margin-top:18px;color:#46566f">'
        'Built by Gursimar Singh Kohli<br/>CSE-AIML · Summer Training</div>',
        unsafe_allow_html=True,
    )


def hero(title_html, sub):
    st.markdown(
        f'<div class="hero"><div class="eyebrow"><span class="dot"></span>'
        f'YourCabs &nbsp;·&nbsp; predictive dispatch</div>'
        f'<h1>{title_html}</h1><p>{sub}</p></div>',
        unsafe_allow_html=True,
    )


def section(kx, title, desc=""):
    st.markdown(
        f'<div class="sec"><div class="kx">{kx}</div><h2>{title}</h2>'
        + (f'<p>{desc}</p>' if desc else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def kpi(col, label, value, sub="", kind=""):
    col.markdown(
        f'<div class="kpi {kind}"><div class="l">{label}</div>'
        f'<div class="v">{value}</div><div class="s">{sub}</div></div>',
        unsafe_allow_html=True,
    )


# =========================================================================== #
# PAGE: OVERVIEW
# =========================================================================== #
def page_overview():
    snap = METRICS["snapshot"] if MODEL_OK else None
    hero(
        'Will this ride <span>get cancelled?</span>',
        "YourCabs loses revenue every time a confirmed booking is cancelled at the "
        "last minute due to car unavailability. This console scores each new booking "
        "for cancellation risk before dispatch — so the team can double-confirm a "
        "driver, hold a backup, or nudge the rider in advance.",
    )

    section("01 / Snapshot", "What the model learned from")
    c = st.columns(4)
    n = snap["n_rows"] if snap else len(DF)
    rate = snap["cancellation_rate"] if snap else DF["Car_Cancellation"].mean()
    kpi(c[0], "Bookings analysed", f"{n:,}", "Jan 2013 – Aug 2014", "ink")
    kpi(c[1], "Cancellation rate", f"{rate*100:.1f}%", "the minority class", "stop")
    kpi(c[2], "Pickup zones", f"{snap['n_pickup_zones'] if snap else DF['from_area_id'].nunique():,}",
        "across Bangalore", "")
    kpi(c[3], "Model ROC-AUC",
        f"{METRICS['models'][METRICS['best_model']]['roc_auc']:.3f}" if MODEL_OK else "—",
        f"{METRICS['best_model']}" if MODEL_OK else "train the model first", "go")

    section("02 / The problem", "Why cancellations hurt",
            "Bookings are cancelled close to trip time, stranding riders and burning "
            "revenue. The aim is to flag the riskiest bookings early enough to act.")
    cc = st.columns(3)
    cards = [
        ("Revenue leakage", "Every cancelled confirmed ride is a lost fare plus an idle driver slot.", AMBER),
        ("Customer churn", "Last-minute cancellations erode trust and push riders to rivals.", STOP),
        ("Operational fix", "A risk score lets dispatch pre-assign backups for high-risk trips.", GO),
    ]
    for col, (t, d, clr) in zip(cc, cards):
        col.markdown(
            f'<div class="card"><div style="width:34px;height:4px;background:{clr};'
            f'border-radius:4px;margin-bottom:10px"></div>'
            f'<div style="font-family:Space Grotesk;font-weight:700;font-size:1.05rem;'
            f'color:{INK}">{t}</div><div class="small" style="margin-top:6px">{d}</div></div>',
            unsafe_allow_html=True,
        )

    section("03 / Strongest early signals", "Three patterns the data makes obvious")
    if snap:
        g1, g2 = st.columns(2)
        ch = snap["rate_by_channel"]
        f1 = px.bar(
            x=list(ch.keys()), y=[v * 100 for v in ch.values()],
            color=list(ch.keys()),
            color_discrete_sequence=[MUTED, AMBER, STOP],
            title="Cancellation rate by booking channel (%)",
            labels={"x": "", "y": "Cancel rate %"},
        )
        f1.update_traces(text=[f"{v*100:.1f}%" for v in ch.values()], textposition="outside")
        g1.plotly_chart(style_fig(f1, 330, legend=False), width="stretch")

        tt = snap["rate_by_travel_type"]
        f2 = px.bar(
            x=list(tt.keys()), y=[v * 100 for v in tt.values()],
            color=list(tt.keys()),
            color_discrete_sequence=[GO, AMBER, "#7C9CF5"],
            title="Cancellation rate by trip type (%)",
            labels={"x": "", "y": "Cancel rate %"},
        )
        f2.update_traces(text=[f"{v*100:.1f}%" for v in tt.values()], textposition="outside")
        g2.plotly_chart(style_fig(f2, 330, legend=False), width="stretch")

        st.markdown(
            f'<div class="card" style="border-left:4px solid {AMBER}">'
            f'<b style="font-family:Space Grotesk;color:{INK}">Read-out.</b> '
            f'<span class="small">Mobile-site bookings cancel ~'
            f'{ch["Mobile site"]/ch["Desktop / Other"]:.1f}× more than desktop, and '
            f'point-to-point trips dominate cancellations. The model leans heavily on '
            f'booking channel, lead time, and pickup-zone history.</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning("Run `python train_model.py` once to populate the model artifacts.")


# =========================================================================== #
# PAGE: DATA INSIGHTS (EDA)
# =========================================================================== #
def page_eda():
    hero('Reading the <span>booking ledger</span>',
         "Interactive exploration of 43,431 historical bookings — where, when and how "
         "cancellations cluster. Every chart is computed live from the raw dataset.")

    d = DF
    cancelled = d[d["Car_Cancellation"] == 1]

    section("01 / Headline numbers", "")
    c = st.columns(4)
    kpi(c[0], "Total bookings", f"{len(d):,}", "rows in dataset", "ink")
    kpi(c[1], "Cancelled", f"{len(cancelled):,}", f"{len(cancelled)/len(d)*100:.1f}% of all", "stop")
    kpi(c[2], "Median lead time", f"{d['lead_min'].median():.0f} min",
        "booking → trip start", "")
    kpi(c[3], "Median trip", f"{d['distance_km'].median():.1f} km", "pickup → drop", "go")

    # ---- channel + travel type ----
    section("02 / Who cancels", "Cancellation rate by booking channel & trip type")
    g1, g2 = st.columns(2)
    ch = d.groupby("channel")["Car_Cancellation"].mean().reindex(
        ["Desktop / Other", "Online (website)", "Mobile site"]) * 100
    f1 = px.bar(x=ch.index, y=ch.values, color=ch.index,
                color_discrete_sequence=[MUTED, AMBER, STOP],
                labels={"x": "", "y": "Cancel rate %"},
                title="By booking channel (%)")
    f1.update_traces(text=[f"{v:.1f}%" for v in ch.values], textposition="outside")
    g1.plotly_chart(style_fig(f1, 330, legend=False), width="stretch")

    tv = d.groupby("travel")["Car_Cancellation"].mean().reindex(
        ["Long distance", "Point-to-point", "Hourly rental"]) * 100
    f2 = px.bar(x=tv.index, y=tv.values, color=tv.index,
                color_discrete_sequence=[GO, AMBER, "#7C9CF5"],
                labels={"x": "", "y": "Cancel rate %"},
                title="By trip type (%)")
    f2.update_traces(text=[f"{v:.1f}%" for v in tv.values], textposition="outside")
    g2.plotly_chart(style_fig(f2, 330, legend=False), width="stretch")

    # ---- time of day & day of week ----
    section("03 / When cancellations happen", "Trip-start hour and weekday rhythm")
    g3, g4 = st.columns([1.4, 1])
    by_hour = d.groupby("from_hour").agg(
        rate=("Car_Cancellation", "mean"), vol=("Car_Cancellation", "size")).reset_index()
    f3 = go.Figure()
    f3.add_bar(x=by_hour["from_hour"], y=by_hour["vol"], name="Bookings",
               marker_color="#D9E1F2", yaxis="y2")
    f3.add_trace(go.Scatter(x=by_hour["from_hour"], y=by_hour["rate"] * 100,
                            name="Cancel rate %", mode="lines+markers",
                            line=dict(color=STOP, width=3)))
    f3.update_layout(title="Volume vs cancellation rate by hour",
                     yaxis=dict(title="Cancel rate %"),
                     yaxis2=dict(title="Bookings", overlaying="y", side="right",
                                 showgrid=False))
    g3.plotly_chart(style_fig(f3, 340), width="stretch")

    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = (d.groupby("from_dow")["Car_Cancellation"].mean().reindex(order) * 100)
    f4 = px.bar(x=dow.values, y=dow.index, orientation="h",
                color=dow.values, color_continuous_scale=["#FCE2B0", AMBER, STOP],
                labels={"x": "Cancel rate %", "y": ""}, title="By weekday (%)")
    f4.update_layout(coloraxis_showscale=False)
    g4.plotly_chart(style_fig(f4, 340, legend=False), width="stretch")

    # ---- lead time ----
    section("04 / Lead time is decisive", "Time between booking and the trip start")
    lt = d[(d["lead_min"] >= 0) & (d["lead_min"] <= 1500)].copy()
    lt["bucket"] = pd.cut(lt["lead_min"], [-1, 30, 60, 120, 240, 480, 1500],
                          labels=["≤30m", "30–60m", "1–2h", "2–4h", "4–8h", "8h+"])
    lb = lt.groupby("bucket", observed=True)["Car_Cancellation"].mean() * 100
    f5 = px.bar(x=lb.index.astype(str), y=lb.values, color=lb.values,
                color_continuous_scale=[GO, AMBER, STOP],
                labels={"x": "Lead time", "y": "Cancel rate %"},
                title="Shorter notice → higher cancellation risk")
    f5.update_traces(text=[f"{v:.1f}%" for v in lb.values], textposition="outside")
    f5.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_fig(f5, 320, legend=False), width="stretch")

    # ---- zone risk map ----
    section("05 / Risk by pickup zone", "Each dot is a pickup area, sized by trip volume")
    if MODEL_OK:
        zm = pd.DataFrame(ART["zone_meta"])
        zm = zm[zm["trips"] >= 20].copy()
        zm["Cancel rate %"] = (zm["rate"] * 100).round(1)
        zm["Risk"] = pd.cut(zm["rate"], [-0.01, 0.10, 0.25, 1.01],
                            labels=["Low", "Medium", "High"])
        fmap = px.scatter_map(
            zm, lat="lat", lon="lng", size="trips", color="rate",
            color_continuous_scale=[GO, AMBER, STOP], size_max=22, zoom=10,
            hover_data={"lat": False, "lng": False, "trips": True,
                        "Cancel rate %": True, "rate": False},
            map_style="carto-positron",
        )
        fmap.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0),
                           coloraxis_colorbar=dict(title="Cancel<br>rate"))
        st.plotly_chart(fmap, width="stretch")
        st.markdown('<div class="small">Greener zones reliably fulfil rides; redder '
                    'zones cancel more often — the model encodes this zone history as '
                    'a feature.</div>', unsafe_allow_html=True)
    else:
        st.info("Zone map needs the trained artifacts — run `python train_model.py`.")


# =========================================================================== #
# PAGE: LIVE PREDICTION
# =========================================================================== #
def explain(channel, lead_min, zone_rate, travel, distance, base_rate):
    """Transparent, data-grounded reason chips for the score."""
    chips = []
    # booking channel
    if channel == "Mobile site":
        chips.append(("up", "Mobile-site booking", "15% base vs 7%"))
    elif channel == "Online (website)":
        chips.append(("up", "Online booking", "12% base vs 7%"))
    else:
        chips.append(("down", "Desktop / agent booking", "~4% base"))
    # lead time
    if lead_min < 0:
        chips.append(("up", "Trip starts before booking time", "data anomaly"))
    elif lead_min <= 60:
        chips.append(("up", "Very short notice", f"{lead_min:.0f} min lead"))
    elif lead_min >= 240:
        chips.append(("down", "Booked well in advance", f"{lead_min/60:.1f} h lead"))
    else:
        chips.append(("flat", "Moderate lead time", f"{lead_min:.0f} min"))
    # zone
    if zone_rate >= 0.25:
        chips.append(("up", "High-risk pickup zone", f"{zone_rate*100:.0f}% history"))
    elif zone_rate <= 0.05:
        chips.append(("down", "Reliable pickup zone", f"{zone_rate*100:.0f}% history"))
    else:
        chips.append(("flat", "Average pickup zone", f"{zone_rate*100:.0f}% history"))
    # travel type
    if travel == "Point-to-point":
        chips.append(("up", "Point-to-point trip", "8% base rate"))
    elif travel == "Long distance":
        chips.append(("down", "Long-distance trip", "1% base rate"))
    else:
        chips.append(("flat", "Hourly rental", "4% base rate"))
    return chips


def gauge(prob):
    clr = GO if prob < 0.33 else (AMBER if prob < 0.66 else STOP)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"family": "Space Grotesk", "size": 46, "color": INK}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": MUTED,
                     "tickfont": {"family": "Space Mono", "size": 10}},
            "bar": {"color": clr, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 33], "color": "rgba(21,184,129,.12)"},
                {"range": [33, 66], "color": "rgba(255,176,32,.14)"},
                {"range": [66, 100], "color": "rgba(240,67,106,.12)"},
            ],
            "threshold": {"line": {"color": INK, "width": 3}, "thickness": 0.78, "value": 50},
        },
    ))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", font=PLOTLY_FONT)
    return fig


def page_predict():
    hero('Score a <span>new booking</span>',
         "Enter the details of an incoming booking. The model returns a cancellation "
         "probability, a dispatch verdict, and the factors driving the score.")

    if not MODEL_OK:
        st.error("Model artifacts not found. Run `python train_model.py` first.")
        return

    zones = pd.DataFrame(ART["zone_meta"])
    zones = zones[zones["trips"] >= 15].sort_values("trips", ascending=False)
    zone_opts = zones["from_area_id"].astype(int).tolist()

    def zone_label(z):
        row = zones[zones["from_area_id"] == z].iloc[0]
        r = row["rate"] * 100
        tag = "low" if r < 10 else ("med" if r < 25 else "high")
        return f"Zone {int(z)}  ·  {int(row['trips'])} trips  ·  {r:.0f}% hist ({tag})"

    section("01 / Booking details", "")
    a, b = st.columns(2)
    with a:
        travel = st.selectbox("Trip type", ["Point-to-point", "Hourly rental", "Long distance"])
        channel = st.selectbox("Booking channel",
                               ["Online (website)", "Mobile site", "Desktop / Other"])
        pick = st.selectbox("Pickup zone", zone_opts, format_func=zone_label)
    with b:
        trip_d = st.date_input("Trip date", value=date(2013, 6, 15))
        trip_t = st.time_input("Trip start time", value=time(18, 30))
        drop = st.selectbox("Drop zone", zone_opts,
                            index=min(1, len(zone_opts) - 1), format_func=zone_label)

    a2, b2 = st.columns(2)
    with a2:
        book_d = st.date_input("Booking created — date", value=date(2013, 6, 15))
    with b2:
        book_t = st.time_input("Booking created — time", value=time(17, 55))

    prow = zones[zones["from_area_id"] == pick].iloc[0]
    drow = zones[zones["from_area_id"] == drop].iloc[0]
    from_dt = datetime.combine(trip_d, trip_t)
    book_dt = datetime.combine(book_d, book_t)
    lead_min = (from_dt - book_dt).total_seconds() / 60.0

    online = 1 if channel == "Online (website)" else 0
    mobile = 1 if channel == "Mobile site" else 0
    tt_id = {"Long distance": 1, "Point-to-point": 2, "Hourly rental": 3}[travel]

    booking = pd.DataFrame([{
        "travel_type_id": tt_id,
        "online_booking": online,
        "mobile_site_booking": mobile,
        "from_area_id": int(pick),
        "from_lat": prow["lat"], "from_long": prow["lng"],
        "to_lat": drow["lat"], "to_long": drow["lng"],
        "from_date": from_dt.strftime("%d-%m-%Y %H:%M"),
        "booking_created": book_dt.strftime("%d-%m-%Y %H:%M"),
    }])

    go_btn = st.button("⚡  Score this booking", width="stretch")

    if go_btn:
        X = pp.transform(booking, ART)
        prob = float(MODEL.predict_proba(X)[0, 1])
        dist = pp.haversine_km(prow["lat"], prow["lng"], drow["lat"], drow["lng"])

        section("02 / Risk read-out", "")
        g1, g2 = st.columns([1, 1.05])
        g1.plotly_chart(gauge(prob), width="stretch")

        if prob >= 0.66:
            clr, lab, verdict, rec = STOP, "High cancellation risk", "DOUBLE-CONFIRM", \
                "Pre-assign a backup driver and confirm with the rider before dispatch."
        elif prob >= 0.33:
            clr, lab, verdict, rec = AMBER, "Elevated risk", "MONITOR", \
                "Keep an eye on this trip; a reminder to the rider helps."
        else:
            clr, lab, verdict, rec = GO, "Low risk", "DISPATCH", \
                "Standard handling — this booking is likely to be honoured."

        g2.markdown(
            f'<div class="stamp" style="background:linear-gradient(135deg,{clr},{INK})">'
            f'<div class="lab">Dispatch verdict</div>'
            f'<div class="big">{verdict}</div>'
            f'<div class="sub">{lab} · {prob*100:.1f}% probability of cancellation</div>'
            f'</div>'
            f'<div class="card" style="margin-top:12px;border-left:4px solid {clr}">'
            f'<div class="small"><b style="color:{INK};font-family:Space Grotesk">'
            f'Recommended action.</b> {rec}</div></div>',
            unsafe_allow_html=True,
        )

        m = st.columns(3)
        kpi(m[0], "Lead time", f"{lead_min:.0f} min",
            "booking → trip", "stop" if lead_min <= 60 else "go")
        kpi(m[1], "Trip distance", f"{dist:.1f} km", "pickup → drop", "ink")
        kpi(m[2], "Pickup zone history", f"{prow['rate']*100:.0f}%",
            f"over {int(prow['trips'])} trips",
            "stop" if prow["rate"] >= 0.25 else ("go" if prow["rate"] <= 0.05 else ""))

        section("03 / What's driving the score", "")
        chips = explain(channel, lead_min, prow["rate"], travel, dist,
                        METRICS["snapshot"]["cancellation_rate"])
        html = '<div class="chips">'
        for kind, txt, note in chips:
            arrow = "▲ raises" if kind == "up" else ("▼ lowers" if kind == "down" else "● neutral")
            html += f'<div class="chip {kind}"><b>{arrow}</b>&nbsp; {txt} <span class="small">({note})</span></div>'
        html += "</div>"
        st.markdown(html, unsafe_allow_html=True)
        st.markdown(
            '<div class="small" style="margin-top:14px">The decision threshold marker on '
            'the gauge sits at 50%. Factors are grounded in the dataset base rates; the '
            'final probability comes from the trained model using all 53 features.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="card"><span class="pill amber">Ready</span>&nbsp;&nbsp;'
            f'<span class="small">Set the booking details above and press '
            f'<b>Score this booking</b>. Current lead time: '
            f'<b class="mono">{lead_min:.0f} min</b>.</span></div>',
            unsafe_allow_html=True,
        )


# =========================================================================== #
# PAGE: MODEL PERFORMANCE
# =========================================================================== #
def page_perf():
    hero('How the <span>models compare</span>',
         "Five classifiers were trained on SMOTE-balanced data and judged on a held-out "
         "20% test set. For an imbalanced problem, F1 and ROC-AUC matter more than raw accuracy.")

    if not MODEL_OK:
        st.error("Run `python train_model.py` first.")
        return

    res = METRICS["models"]
    best = METRICS["best_model"]
    table = pd.DataFrame(res).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
    table = table.apply(pd.to_numeric, errors="coerce")
    table = table.sort_values("f1", ascending=False)

    section("01 / Leaderboard", f"Winner: {best} — chosen on F1, tie-broken by ROC-AUC")
    c = st.columns(4)
    bm = res[best]
    kpi(c[0], "Accuracy", f"{bm['accuracy']*100:.1f}%", best, "ink")
    kpi(c[1], "Recall (catch rate)", f"{bm['recall']*100:.1f}%", "of true cancellations", "go")
    kpi(c[2], "Precision", f"{bm['precision']*100:.1f}%", "of flagged trips", "")
    kpi(c[3], "ROC-AUC", f"{bm['roc_auc']:.3f}", "ranking quality", "stop")

    g1, g2 = st.columns([1.25, 1])
    melt = table.reset_index().rename(columns={"index": "Model"}).melt(
        id_vars="Model", var_name="Metric", value_name="Score")
    fbar = px.bar(melt, x="Model", y="Score", color="Metric", barmode="group",
                  color_discrete_sequence=[INK, MUTED, "#7C9CF5", AMBER, STOP],
                  title="Test-set metrics by model")
    fbar.update_xaxes(tickangle=-18)
    g1.plotly_chart(style_fig(fbar, 380), width="stretch")

    disp = (table * 100).round(1)
    disp["roc_auc"] = (table["roc_auc"]).round(3)
    disp.columns = ["Acc %", "Prec %", "Recall %", "F1 %", "ROC-AUC"]
    g2.markdown('<div style="height:36px"></div>', unsafe_allow_html=True)
    g2.dataframe(disp, width="stretch", height=300)

    section("02 / The accuracy trap", "Why we did not pick the most 'accurate' model")
    acc_best = max(res, key=lambda n: res[n]["accuracy"])
    st.markdown(
        f'<div class="card" style="border-left:4px solid {AMBER}">'
        f'<span class="small"><b style="color:{INK};font-family:Space Grotesk">'
        f'{acc_best}</b> posts the highest accuracy ({res[acc_best]["accuracy"]*100:.1f}%) '
        f'but its F1 is only {res[acc_best]["f1"]*100:.1f}% — because with a 7% cancellation '
        f'rate, a model can score ~93% accuracy by predicting "no cancellation" almost every '
        f'time. <b>{best}</b> sacrifices a little accuracy to actually catch cancellations '
        f'(recall {bm["recall"]*100:.0f}%, ROC-AUC {bm["roc_auc"]:.3f}), which is what the '
        f'business needs.</span></div>',
        unsafe_allow_html=True,
    )

    section("03 / Confusion matrix", f"{best} on the held-out test set")
    g3, g4 = st.columns([1, 1.1])
    cm = np.array(bm["confusion_matrix"])
    labels = ["Honoured", "Cancelled"]
    fcm = px.imshow(cm, text_auto=True, color_continuous_scale=["#EEF2FA", AMBER, INK],
                    x=[f"Pred {l}" for l in labels], y=[f"Actual {l}" for l in labels],
                    title="Counts")
    fcm.update_coloraxes(showscale=False)
    fcm.update_traces(textfont=dict(family="Space Grotesk", size=18))
    g3.plotly_chart(style_fig(fcm, 360, legend=False), width="stretch")

    tn, fp, fn, tp = cm.ravel()
    g4.markdown(
        f'<div class="card"><div style="font-family:Space Grotesk;font-weight:700;'
        f'color:{INK};margin-bottom:8px">Reading the matrix</div>'
        f'<div class="chips">'
        f'<div class="chip down"><b>{tp}</b>&nbsp; cancellations caught</div>'
        f'<div class="chip up"><b>{fn}</b>&nbsp; cancellations missed</div>'
        f'<div class="chip flat"><b>{fp}</b>&nbsp; false alarms</div>'
        f'<div class="chip flat"><b>{tn}</b>&nbsp; correct honoured</div>'
        f'</div><div class="small" style="margin-top:12px">Catching a cancellation lets '
        f'dispatch act; a false alarm just means an extra confirmation call — a cheap '
        f'error. That trade-off is why recall is weighted heavily here.</div></div>',
        unsafe_allow_html=True,
    )

    section("04 / What the model weighs", "Top features driving predictions")
    fi = pd.DataFrame(METRICS["feature_importance"]).head(12).iloc[::-1]
    nice = {
        "time_diff": "Lead time (min)", "distance": "Trip distance (km)",
        "online_booking": "Online booking", "mobile_site_booking": "Mobile-site booking",
        "traveltype_pointtopoint": "Point-to-point trip", "traveltype_hourly": "Hourly rental",
    }
    fi["feature"] = fi["feature"].replace(nice).str.replace("_", " ")
    ffi = px.bar(fi, x="importance", y="feature", orientation="h",
                 color="importance", color_continuous_scale=["#FCE2B0", AMBER, STOP],
                 labels={"importance": "Relative importance", "feature": ""},
                 title=f"Feature importance — {best}")
    ffi.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_fig(ffi, 420, legend=False), width="stretch")


# =========================================================================== #
# PAGE: ABOUT
# =========================================================================== #
def page_about():
    hero('Under the <span>hood</span>',
         "The full pipeline, the design decisions, and how to deploy this console.")

    section("01 / Pipeline", "From raw booking to prediction")
    steps = [
        ("Clean", "Drop identifier columns; median-impute missing coordinates."),
        ("Engineer", "Haversine trip distance, booking→trip lead time, calendar & "
                     "day-session features for both timestamps."),
        ("Encode", "Pickup zone → target-encoded risk bucket (fitted on training data "
                   "only); one-hot encode categoricals → 53 features."),
        ("Balance", "SMOTE oversampling on the training split to offset the 7% minority class."),
        ("Train", "Logistic Regression, Decision Tree, Random Forest, AdaBoost, Gradient "
                  "Boosting — compared on a held-out 20% test set."),
        ("Serve", "The winning model + preprocessing artifacts are loaded here; the same "
                  "preprocessing.py transforms live inputs."),
    ]
    cols = st.columns(3)
    for i, (t, d) in enumerate(steps):
        cols[i % 3].markdown(
            f'<div class="card" style="margin-bottom:14px">'
            f'<span class="mono" style="color:{AMBER_D};font-size:.7rem">0{i+1}</span>'
            f'<div style="font-family:Space Grotesk;font-weight:700;color:{INK};'
            f'font-size:1.02rem;margin-top:2px">{t}</div>'
            f'<div class="small" style="margin-top:5px">{d}</div></div>',
            unsafe_allow_html=True,
        )

    section("02 / Two fixes over the original notebook", "")
    st.markdown(
        f'<div class="card" style="border-left:4px solid {GO}">'
        f'<span class="small"><b style="color:{INK};font-family:Space Grotesk">'
        f'1 · Train/serve parity.</b> Feature engineering lives in one module '
        f'(<span class="mono">preprocessing.py</span>) shared by training and the app, so a '
        f'booking entered here is transformed identically to training — no silent drift.'
        f'<br/><br/><b style="color:{INK};font-family:Space Grotesk">2 · Honest target '
        f'encoding.</b> The pickup-zone cancellation rate is mapped correctly via '
        f'<span class="mono">.map()</span> and fitted on the training split only, fixing an '
        f'index-alignment issue in the original notebook and preventing test-set leakage.'
        f'</span></div>',
        unsafe_allow_html=True,
    )

    section("03 / Deploy", "Two commands to go live")
    st.code(
        "pip install -r requirements.txt\n"
        "python train_model.py          # builds models/ artifacts\n"
        "streamlit run app.py           # launches this console",
        language="bash",
    )
    st.markdown(
        f'<div class="card"><span class="small">'
        f'<b style="color:{INK};font-family:Space Grotesk">Streamlit Community Cloud.</b> '
        f'Push this folder to GitHub, then on share.streamlit.io point a new app at '
        f'<span class="mono">app.py</span>. The artifacts in <span class="mono">models/</span> '
        f'are committed (≈180 KB total) so the cloud app runs immediately without retraining.'
        f'</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="small">Dataset: YourCabs, Bangalore · {len(DF):,} bookings · '
        f'2013–2014. Model: {METRICS["best_model"] if MODEL_OK else "—"} · '
        f'scikit-learn. Built for a Summer Training project by Gursimar Singh Kohli.</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
PAGES = {
    "Overview": page_overview,
    "Data Insights": page_eda,
    "Live Prediction": page_predict,
    "Model Performance": page_perf,
    "About": page_about,
}
PAGES[page]()
