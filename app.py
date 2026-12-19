import calendar
import datetime as dt

import folium
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from streamlit_folium import st_folium
from sklearn.metrics import average_precision_score

st.set_page_config(
    page_title="Malaysia Next-Day Heavy Rainfall Prediction — Explainable ML",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CITY_COORDS = {
    "Johor Bahru": (1.4927, 103.7414),
    "Kota Bharu": (6.1254, 102.2381),
    "Kota Kinabalu": (5.9804, 116.0735),
    "Kuala Lumpur": (3.1390, 101.6869),
    "Kuantan": (3.8077, 103.3260),
    "Kuching": (1.5533, 110.3592),
    "Melaka": (2.1896, 102.2501),
    "Shah Alam": (3.0738, 101.5183),
}

FEATURE_LABELS = {
    "Rainfall_3day": "3-day rainfall",
    "Rainfall_7day": "7-day rainfall",
    "Rainfall_14day": "14-day rainfall",
    "Rainfall_cumsum7": "7-day total rainfall",
    "Temperature_C": "Temperature",
    "Humidity_pct": "Humidity",
    "Wind_Speed_ms": "Wind speed",
}

# =====================================================================
# THEME: DARK SLATE + TEAL / CYAN
# =====================================================================
st.markdown(

    """
    <style>
    div[class*="st-key-chip_"] button {
        background: #1e293b !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 12px !important;
        padding: 8px 9px !important;
        color: #cbd5e1 !important;
    }
    div[class*="st-key-chip_"] button[kind="primary"] {
        background: rgba(20, 184, 166, 0.16) !important;
        border: 1.5px solid #14b8a6 !important;
        color: #f8fafc !important;
    }
    div[class*="st-key-chip_"] button:hover {
        border-color: #14b8a6 !important;
    }
    
    .stApp { background: #0f172a; color: #f1f5f9; }
    .block-container { padding-top: 4.0rem; padding-bottom: 1.2rem; max-width: 1400px; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #1e293b;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 16px !important;
        padding: 14px 16px !important;
        margin-bottom: 10px;
    }
    .hero-title { font-size: 1.28rem; font-weight: 700; color: #f8fafc; line-height: 1.32; margin-bottom: 4px; }
    .hero-sub { font-size: 0.82rem; color: #94a3b8; margin-bottom: 8px; }
    .disclaimer {
        background: rgba(245, 158, 11, 0.10);
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-radius: 10px;
        padding: 7px 14px;
        font-size: 0.79rem;
        color: #fde68a;
        margin-bottom: 10px;
    }
.ribbon {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 8px;
        margin-bottom: 10px;
    }
    .ribbon-chip {
        min-width: 0;
        box-sizing: border-box;
        text-align: center;
        background: #1e293b;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 8px 9px;
    }
    .ribbon-chip.active { background: rgba(20, 184, 166, 0.16); border: 1.5px solid #14b8a6; }
    .ribbon-city { font-size: 0.76rem; color: #cbd5e1; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .ribbon-prob { font-size: 1.06rem; font-weight: 700; margin-top: 2px; }
    .pred-card {
        background: #1e293b; border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px; padding: 16px 18px; margin-bottom: 10px;
        min-height: 530px; box-sizing: border-box; display: flex; flex-direction: column; justify-content: space-between;
    }
    .pred-top { display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; }
    .pred-prob { font-size: 3.1rem; font-weight: 800; line-height: 1.05; color: #38bdf8; margin-top: 4px; }
    .pred-risk { font-size: 0.98rem; font-weight: 700; border: 1.5px solid; border-radius: 999px; padding: 6px 16px; }
    .pred-summary { font-size: 0.92rem; color: #e2e8f0; margin: 10px 0; line-height: 1.48; }
    .stat-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px 10px; border-top: 1px solid rgba(148, 163, 184, 0.2); padding-top: 12px; }
    .stat-item { flex: 1 1 0; min-width: 0; }
    .stat-val { font-size: 1.0rem; font-weight: 700; color: #f8fafc; margin-top: 2px; white-space: nowrap; }
    .kpi-label { font-size: 0.70rem; letter-spacing: 0.08em; color: #94a3b8; text-transform: uppercase; font-weight: 600; }
    .ante-card {
        background: #1e293b; border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px; padding: 14px 16px; height: 134px; box-sizing: border-box;
        display: flex; flex-direction: column; justify-content: space-between; margin-bottom: 10px;
    }
    .ante-val { font-size: 1.55rem; font-weight: 700; color: #f8fafc; line-height: 1.1; }
    .ante-val span { font-size: 0.80rem; font-weight: 400; color: #94a3b8; }
    .bar-track { height: 7px; border-radius: 4px; }
    .ante-note { font-size: 0.76rem; color: #94a3b8; }
    .cal-grid { display: grid; grid-template-columns: repeat(7, 1fr); gap: 6px; }
    .cal-h { text-align: center; font-size: 0.74rem; color: #94a3b8; padding-bottom: 2px; }
    .cal-cell {
        background: #172133; border: 1.5px solid transparent; border-radius: 8px;
        padding: 5px 4px; text-align: center; min-height: 48px; box-sizing: border-box;
    }
    .cal-empty { background: transparent; }
    .cal-sel { border-color: #f8fafc; }
    .cal-d { font-size: 0.70rem; color: #94a3b8; }
    .cal-p { font-size: 0.84rem; font-weight: 700; margin-top: 2px; }
    .legend-row { display: flex; gap: 22px; justify-content: center; font-size: 0.78rem; color: #cbd5e1; margin-top: 6px; }
    .model-row { display: flex; justify-content: space-between; gap: 16px; padding: 7px 0; border-bottom: 1px solid rgba(148, 163, 184, 0.14); font-size: 0.86rem; }
    .model-row span:first-child { color: #94a3b8; }
    .stButton button { font-size: 0.78rem; padding: 0.25rem 0.4rem; border-radius: 999px; }
    .cm-grid { display: grid; grid-template-columns: 1.1fr 1fr 1fr; gap: 6px; margin-top: 12px; }
    .cm-h { font-size: 0.74rem; color: #94a3b8; text-align: center; align-self: center; }
    .cm-cell { border-radius: 10px; padding: 8px 6px; text-align: center; font-size: 1.1rem; font-weight: 700; color: #f8fafc; }
    .cm-cell span { display: block; font-size: 0.68rem; font-weight: 400; color: #cbd5e1; margin-top: 2px; }
    .cm-good { background: rgba(20, 184, 166, 0.22); }
    .cm-bad { background: rgba(239, 68, 68, 0.20); }
    .scope-box {
        background: rgba(15, 23, 42, 0.72); border-left: 3px solid #14b8a6; border-radius: 8px;
        padding: 8px 12px; font-size: 0.76rem; color: #94a3b8; margin-top: 8px; line-height: 1.42;
    }
    .card-title { font-size: 0.94rem; font-weight: 700; color: #f1f5f9; margin-bottom: 6px; }
    .st-key-mode div[role="radiogroup"] {
        background: #1e293b; border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 999px;
        padding: 5px 12px; display: inline-flex; flex-direction: row; flex-wrap: nowrap; gap: 10px; float: right;
    }
    .st-key-mode div[role="radiogroup"] label { white-space: nowrap !important; margin-bottom: 0 !important; }
    div[data-testid="stExpander"] {
        background: #1e293b; border: 1px solid rgba(148, 163, 184, 0.18) !important; border-radius: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# HELPERS
# =====================================================================
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def risk_level(p, thr):
    if p >= thr:
        return "HIGH RISK", "#ef4444"
    if p >= thr / 2:
        return "MODERATE RISK", "#f59e0b"
    return "LOW RISK", "#14b8a6"


def summary_sentence(p, thr, city):
    if p >= thr:
        return (
            f"Tomorrow's risk in {city} is <b>above</b> the alert threshold ({p:.1%} vs {thr:.1%}). "
            "Heavy rainfall of 50 mm or more is more likely than usual."
        )
    if p >= thr / 2:
        return (
            f"Tomorrow's risk in {city} is <b>below</b> the alert threshold ({p:.1%} vs {thr:.1%}) "
            "but in the moderate range, so it is worth monitoring."
        )
    return (
        f"Tomorrow's risk in {city} is <b>well below</b> the alert threshold ({p:.1%} vs {thr:.1%}). "
        "Heavy rainfall is unlikely."
    )


def make_explainer(bundle):
    model = bundle["pipe"]["model"]
    if bundle["name"] == "LR":
        return shap.LinearExplainer(model, bundle["background"])
    return shap.TreeExplainer(model)


def pretty_feature(name, row):
    for prefix in ("num__", "cat__", "remainder__"):
        name = name.replace(prefix, "")
    if name.startswith("City_"):
        return "Location: " + name[5:]
    if name.startswith("Month_"):
        try:
            return "Month: " + calendar.month_name[int(float(name[6:]))]
        except (ValueError, IndexError):
            pass
    if name == "Month":
        return "Month: " + calendar.month_name[int(row["Month"])]
    if name == "Is_Monsoon":
        return "Active monsoon" if int(row["Is_Monsoon"]) == 1 else "Inter-monsoon"
    return FEATURE_LABELS.get(name, name.replace("_", " "))


def local_shap_series(explainer, pipe, row_df, cols):
    X_one = pipe["prep"].transform(row_df[cols])
    vals = explainer(X_one).values[0]
    if vals.ndim == 2:
        vals = vals[:, 1]
    row = row_df.iloc[0]
    contrib = pd.Series(vals, index=[pretty_feature(c, row) for c in X_one.columns])
    return contrib.loc[contrib.abs().sort_values(ascending=False).index[:7]].sort_values()


def build_shap_figure(top_series):
    colors = ["#ef4444" if v > 0 else "#06b6d4" for v in top_series.values]
    fig = go.Figure(
        go.Bar(
            x=top_series.values,
            y=top_series.index,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=275,
        margin=dict(l=8, r=12, t=6, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1", size=11.5),
        xaxis=dict(
            zeroline=True,
            zerolinecolor="rgba(148,163,184,0.45)",
            gridcolor="rgba(148,163,184,0.12)",
            title="SHAP Contribution",
        ),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
    )
    return fig


def build_trend_figure(window_df, selected_day, thr):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=window_df["DATE"],
            y=window_df["prob"] * 100,
            mode="lines+markers",
            name="Heavy Rain Risk (%)",
            line=dict(color="#06b6d4", width=2.4),
            marker=dict(size=6, color="#06b6d4"),
            fill="tozeroy",
            fillcolor="rgba(6, 182, 212, 0.16)",
            hovertemplate="%{x|%Y-%m-%d}<br>Risk: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=thr * 100,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Threshold {thr:.1%}",
        annotation_font_color="#fca5a5",
    )
    sel_row = window_df[window_df["DATE"].dt.date == selected_day]
    if len(sel_row) > 0:
        fig.add_trace(
            go.Scatter(
                x=sel_row["DATE"],
                y=sel_row["prob"] * 100,
                mode="markers",
                name="Selected Date",
                marker=dict(color="#14b8a6", size=12, line=dict(color="#f8fafc", width=2)),
                hovertemplate="Selected: %{x|%Y-%m-%d}<br>Risk: %{y:.1f}%<extra></extra>",
            )
        )
    y_top = max(float(window_df["prob"].max()), thr) * 100 * 1.25
    fig.update_layout(
        height=275,
        margin=dict(l=8, r=12, t=10, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1", size=12),
        xaxis=dict(gridcolor="rgba(148,163,184,0.1)", tickformat="%d %b"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.1)", title="Probability (%)", range=[0, y_top]),
        showlegend=False,
    )
    return fig


def build_map(df_cities, selected_city, thr, zoom_center=(4.1, 109.2)):
    fmap = folium.Map(location=list(zoom_center), zoom_start=5, tiles="OpenStreetMap")
    for _, cr in df_cities.iterrows():
        lat, lon = CITY_COORDS[cr["City"]]
LABEL_LEFT = {"Shah Alam", "Melaka"}

DARK_MAP_CSS = """
<style>
.leaflet-container { background: #0f172a; }
.leaflet-tile-pane { filter: invert(100%) hue-rotate(180deg) brightness(95%) contrast(90%); }
.leaflet-control-attribution { background: rgba(15,23,42,0.8) !important; color: #94a3b8 !important; }
.leaflet-control-attribution a { color: #5eead4 !important; }
.leaflet-bar a { background: #1e293b; color: #e2e8f0; border-color: #334155; }
.city-label {
    display: inline-block; white-space: nowrap; pointer-events: none;
    background: rgba(15,23,42,0.9); color: #f1f5f9;
    border: 1px solid rgba(148,163,184,0.35); border-radius: 8px;
    padding: 3px 8px; font: 600 12px system-ui, sans-serif;
    box-shadow: 0 2px 8px rgba(0,0,0,0.5);
}
.city-label-sel { border-color: #14b8a6; font-size: 13px; }
</style>
"""

MALAYSIA_CENTER = (3.2, 108.5)
MALAYSIA_ZOOM = 5
CITY_ZOOM = 9


def build_map(df_cities, selected_city, thr, focus_city=True):
    if focus_city and selected_city in CITY_COORDS:
        center, zoom = CITY_COORDS[selected_city], CITY_ZOOM
    else:
        center, zoom = MALAYSIA_CENTER, MALAYSIA_ZOOM
    fmap = folium.Map(location=list(center), zoom_start=zoom, tiles="OpenStreetMap")
    fmap.get_root().header.add_child(folium.Element(DARK_MAP_CSS))

    rows = sorted(df_cities.to_dict("records"), key=lambda r: r["City"] == selected_city)

    for cr in rows:
        cp = float(cr["prob"])
        _, chex = risk_level(cp, thr)
        glow = 16 + min(cp * 300, 22)
        for radius, opacity in ((glow, 0.16), (glow * 0.62, 0.30)):
            folium.CircleMarker(
                location=list(CITY_COORDS[cr["City"]]),
                radius=radius,
                weight=0,
                fill=True,
                fill_color=chex,
                fill_opacity=opacity,
            ).add_to(fmap)

    for cr in rows:
        cp = float(cr["prob"])
        label, chex = risk_level(cp, thr)
        sel = cr["City"] == selected_city
        folium.CircleMarker(
            location=[lat, lon],
            radius=9 + min(cp * 35, 16),
            color="#111827" if cr["City"] == selected_city else chex,
            weight=2.5 if cr["City"] == selected_city else 1.2,
            location=list(CITY_COORDS[cr["City"]]),
            radius=(8 if sel else 6) + min(cp * 60, 3),
            color="#f8fafc" if sel else chex,
            weight=3 if sel else 1.5,
            fill=True,
            fill_color=chex,
            fill_opacity=1.0,
            tooltip=f"{cr['City']}: {cp:.1%} ({label})",
        ).add_to(fmap)

    for cr in rows:
        cp = float(cr["prob"])
        _, chex = risk_level(cp, thr)
        sel = cr["City"] == selected_city
        left = cr["City"] in LABEL_LEFT
        text = (
            f'<span class="city-label{" city-label-sel" if sel else ""}">'
            f'{cr["City"]} <b style="color:{chex};">{cp:.1%}</b></span>'
        )
        folium.Marker(
            location=list(CITY_COORDS[cr["City"]]),
            icon=folium.DivIcon(
                html=f'<div style="width:170px;text-align:{"right" if left else "left"};">{text}</div>',
                icon_size=(170, 28),
                icon_anchor=(184, 14) if left else (-16, 14),
            ),
        ).add_to(fmap)
    return fmap


def select_city(city_name):
    st.session_state["selected_city"] = city_name


def render_ribbon(df_cities, selected_city, thr):
    rows = df_cities.sort_values("City").to_dict("records")
    for start in range(0, len(rows), 4):
        cols = st.columns(4, gap="small")
        for col, cr in zip(cols, rows[start : start + 4]):
            c_name = cr["City"]
            cp = float(cr["prob"])
            warn = " ⚠️" if cp >= thr else ""
            is_sel = c_name == selected_city
            md_color = "red" if cp >= thr else ("orange" if cp >= thr / 2 else "green")
            col.button(
                f"{c_name}{warn}\n\n:{md_color}[**{cp:.1%}**]",
                key=f"chip_{c_name}",
                type="primary" if is_sel else "secondary",
                use_container_width=True,
                on_click=select_city,
                args=(c_name,),
            )
def prediction_card(city, target_date, p, thr, stats):
    label, hexc = risk_level(p, thr)
    items = "".join(
        f'<div class="stat-item"><div class="kpi-label">{k}</div><div class="stat-val">{v}</div></div>'
        for k, v in stats
    )
    return (
        '<div class="pred-card"><div class="pred-top"><div>'
        f'<div class="kpi-label">Next-day heavy rain probability · {city} · {target_date}</div>'
        f'<div class="pred-prob">{p:.1%}</div></div>'
        f'<div class="pred-risk" style="color:{hexc};border-color:{hexc};">{label}</div></div>'
        f'<div class="pred-summary">{summary_sentence(p, thr, city)}</div>'
        f'<div class="stat-row">{items}</div></div>'
    )


def ante_card(title, val, helper, vmax):
    pct = min(max(val / vmax, 0.0), 1.0) * 100
    return (
        f'<div class="ante-card"><div class="kpi-label">{title}</div>'
        f'<div class="ante-val">{val:.1f}<span> mm/day</span></div>'
        f'<div class="bar-track" style="background:linear-gradient(90deg,#14b8a6 {pct:.0f}%,#0f172a {pct:.0f}%);"></div>'
        f'<div class="ante-note">{helper}</div></div>'
    )


def build_calendar_html(city_df, year, month, selected_day, thr):
    probs = dict(zip(city_df["DATE"].dt.date, city_df["prob"]))
    cells = "".join(f'<div class="cal-h">{d}</div>' for d in ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
    for week in calendar.Calendar(firstweekday=6).monthdayscalendar(year, month):
        for d in week:
            if d == 0:
                cells += '<div class="cal-cell cal-empty"> </div>'
                continue
            this_day = dt.date(year, month, d)
            sel = " cal-sel" if this_day == selected_day else ""
            if this_day in probs:
                cp = float(probs[this_day])
                _, chex = risk_level(cp, thr)
                val = f'<div class="cal-p" style="color:{chex};">{cp:.1%}</div>'
            else:
                val = '<div class="cal-p" style="color:#64748b;">–</div>'
            cells += f'<div class="cal-cell{sel}"><div class="cal-d">{d}</div>{val}</div>'
    return f'<div class="cal-grid">{cells}</div>'


def risk_legend():
    st.markdown(
        '<div class="legend-row">'
        '<span><span style="color:#14b8a6;">●</span> Low</span>'
        '<span><span style="color:#f59e0b;">●</span> Moderate</span>'
        '<span><span style="color:#ef4444;">●</span> Above threshold</span></div>',
        unsafe_allow_html=True,
    )


PRESETS = {
    "Dry Day": dict(monsoon=0, temp=31.0, hum=65.0, wind=2.5, r3=0.5, r7=1.0, r14=2.0),
    "Moderate Monsoon": dict(monsoon=1, temp=27.0, hum=85.0, wind=1.8, r3=12.0, r7=10.0, r14=9.0),
    "Heavy Rain": dict(monsoon=1, temp=25.0, hum=95.0, wind=1.0, r3=60.0, r7=45.0, r14=35.0),
}


def apply_preset(name):
    for key, value in PRESETS[name].items():
        st.session_state[f"fut_{key}"] = value


def shap_takeaway(top):
    ups = top[top > 0].sort_values(ascending=False).index[:2].tolist()
    downs = top[top < 0].sort_values().index[:1].tolist()
    join = lambda items: " and ".join(f"<b>{i}</b>" for i in items)
    up_txt = f"pushed <b>up</b> mainly by {join(ups)}"
    down_txt = f"pulled <b>down</b> mainly by {join(downs)}"
    if ups and downs:
        return f"Risk is {up_txt}, and {down_txt}."
    if ups:
        return f"Risk is {up_txt}; no major factor is pulling it down."
    if downs:
        return f"Risk is {down_txt}; no major factor is pushing it up."
    return "No single feature has a strong influence on this prediction."


def compute_test_metrics(y_true, prob, thr):
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

    y = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(y, prob))
    except ValueError:
        auc = None
    if auc is not None and np.isnan(auc):
        auc = None
    try:
        pr_auc = float(average_precision_score(y, prob))
    except ValueError:
        pr_auc = None
    if pr_auc is not None and np.isnan(pr_auc):
        pr_auc = None
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "pr_auc": pr_auc,
        "auc": auc,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": len(y), "pos": int(y.sum()),
    }


def metrics_html(m):
    auc = "N/A" if m["auc"] is None else f'{m["auc"]:.3f}'
    pr_auc = "N/A" if m["pr_auc"] is None else f'{m["pr_auc"]:.3f}'
    items = [
        ("Precision", f'{m["precision"]:.3f}'),
        ("Recall", f'{m["recall"]:.3f}'),
        ("F1-Score", f'{m["f1"]:.3f}'),
        ("PR-AUC", pr_auc),
        ("ROC-AUC", auc),
    ]
    row = "".join(
        f'<div class="stat-item"><div class="kpi-label">{k}</div><div class="stat-val">{v}</div></div>'
        for k, v in items
    )
    cm = (
        '<div class="cm-grid"><div class="cm-h">Actual ↓ / Predicted →</div>'
        '<div class="cm-h">No heavy rain</div><div class="cm-h">Heavy rain</div>'
        '<div class="cm-h">No heavy rain</div>'
        f'<div class="cm-cell cm-good">{m["tn"]:,}<span>True negative</span></div>'
        f'<div class="cm-cell cm-bad">{m["fp"]:,}<span>False alarm</span></div>'
        '<div class="cm-h">Heavy rain</div>'
        f'<div class="cm-cell cm-bad">{m["fn"]:,}<span>Missed event</span></div>'
        f'<div class="cm-cell cm-good">{m["tp"]:,}<span>True positive</span></div></div>'
    )
    return f'<div class="stat-row" style="border-top:none;padding-top:0;">{row}</div>{cm}'

def render_section(section, ctx):
    p, thr, city = ctx["p"], ctx["thr"], ctx["city"]

    if section == "Prediction":
        st.markdown(prediction_card(city, ctx["target_date"], p, thr, ctx["stats"]), unsafe_allow_html=True)

    elif section == "SHAP":
        with st.container(border=True):
            st.markdown('<div class="card-title">📊 Why this prediction? Local SHAP contributions</div>', unsafe_allow_html=True)
            top = local_shap_series(ctx["explainer"], ctx["pipe"], ctx["row_df"], ctx["cols"])
            st.plotly_chart(build_shap_figure(top), use_container_width=True)
            st.caption("Red = pushes risk UP • Cyan = pushes risk DOWN")
            st.markdown(
                f'<div class="scope-box">💡 <b>Takeaway:</b> {shap_takeaway(top)}</div>',
                unsafe_allow_html=True,
            )

    elif section == "Trend":
        city_df, day = ctx["city_df"], ctx["day"]
        window = city_df[city_df["DATE"].dt.date <= day].tail(12)
        st.plotly_chart(build_trend_figure(window, day, thr), use_container_width=True)
        st.caption("Actual model outputs from the held-out test data. Dashed red line = alert threshold.")

    elif section == "Details":
        r3, r7, r14 = ctx["ante"]
        st.markdown(ante_card("3-day average", r3, "Short-term wetness", 200.0), unsafe_allow_html=True)
        st.markdown(ante_card("7-day average", r7, f"Cumulative total: {r7 * 7:.0f} mm", 180.0), unsafe_allow_html=True)
        st.markdown(ante_card("14-day average", r14, "Longer soil saturation", 150.0), unsafe_allow_html=True)

    elif section == "Map":
        with st.container(border=True):
            st.markdown(f'<div class="card-title">🗺️ 8-City Risk Map ({ctx["map_label"]})</div>', unsafe_allow_html=True)
            view = st.radio(
                "Map view",
                ["Focus on selected city", "Show all Malaysia"],
                horizontal=True,
                label_visibility="collapsed",
                key="map_view",
            )
            focus = view == "Focus on selected city"
            st_folium(
                build_map(ctx["cities_df"], city, thr, focus_city=focus),
                height=390,
                width="stretch",
                returned_objects=[],
                key=f"risk_map_{city}_{focus}",
            )
            risk_legend()

    elif section == "Monthly":
        city_df, day = ctx["city_df"], ctx["day"]
        months = sorted({(d.year, d.month) for d in city_df["DATE"].dt.date})
        ym = st.selectbox(
            "Calendar month",
            months,
            index=months.index((day.year, day.month)),
            format_func=lambda m: f"{calendar.month_name[m[1]]} {m[0]}",
        )
        st.markdown(build_calendar_html(city_df, ym[0], ym[1], day, thr), unsafe_allow_html=True)
        st.caption("Daily next-day risk from test_data.csv. Outlined day = selected date. '–' = no data.")

    elif section == "Model":
        info = ctx["model_info"]
        rows = [
            ("Active model", f'{info["name"]} + SHAP'),
            ("Alert threshold", f"{thr:.1%}"),
            ("Training data", ctx["train_note"]),
            ("Target", "Heavy rainfall ≥ 50 mm/day at t + 1"),
            ("Antecedent windows", "3, 7 and 14 days (plus 7-day cumulative total)"),
            ("Probabilities", "Calibrated on the model's logit score"),
        ]
        html = "".join(f'<div class="model-row"><span>{k}</span><span>{v}</span></div>' for k, v in rows)
        with st.container(border=True):
            st.markdown('<div class="card-title">🧠 Model Information</div>', unsafe_allow_html=True)
            st.markdown(html, unsafe_allow_html=True)
            st.markdown(
                '<div class="scope-box">This model predicts <b>heavy rainfall (≥ 50 mm/day)</b>. '
                "It does not predict or confirm flooding.</div>",
                unsafe_allow_html=True,
            )
        with st.container(border=True):
            st.markdown('<div class="card-title">📋 Held-Out Test Performance (benchmark model)</div>', unsafe_allow_html=True)
            if len(data) == 0:
                st.info("test_data.csv is empty, so held-out metrics are unavailable.")
            else:
                b_thr = float(bench["thr"])
                m = compute_test_metrics(data["target"], data["prob"], b_thr)
                st.caption(
                    f'{m["n"]:,} test rows • {m["pos"]:,} heavy-rain days ({m["pos"] / m["n"]:.1%}) • '
                    f"classification threshold {b_thr:.1%}"
                )
                st.markdown(metrics_html(m), unsafe_allow_html=True)
                st.caption("Heavy-rain days are rare, so precision and recall are more informative than accuracy.")


@st.cache_resource
def load_all():
    bench = joblib.load("model.joblib")
    prod = joblib.load("production_model.joblib")
    data = pd.read_csv("test_data.csv", parse_dates=["DATE", "target_date"])
    if len(data) > 0:
        raw = bench["pipe"].predict_proba(data[bench["cols"]])[:, 1]
        data["prob"] = bench["cal"].predict_proba(logit(raw))[:, 1]
    return bench, prod, data, make_explainer(bench), make_explainer(prod)


bench, prod, data, bench_exp, prod_exp = load_all()
cities = sorted(CITY_COORDS.keys()) if len(data) == 0 else sorted(data["City"].unique())
st.session_state.setdefault("selected_city", "Johor Bahru" if "Johor Bahru" in cities else cities[0])
# =====================================================================
# HEADER & PAGE ROUTER
# =====================================================================
st.session_state.setdefault("page", "dashboard")

h_left, h_right = st.columns([1.95, 1.45], vertical_alignment="center")
with h_left:
    st.markdown(
        '<div class="hero-title">🌧️ An Explainable Machine Learning Approach for Next-Day Heavy Rainfall Prediction in Malaysia Using Antecedent Rainfall Features</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="hero-sub">Active Model: <b>{prod["name"]} + SHAP</b> • Target: Heavy Rainfall ≥ 50 mm/day (t + 1) • Antecedent Windows: 3, 7 & 14 Days</div>',
        unsafe_allow_html=True,
    )

with h_right:
    if st.session_state["page"] == "dashboard":
        r_mode, r_link = st.columns([2.25, 0.85], vertical_alignment="center")
        with r_mode:
            mode = st.radio(
                "Mode",
                ["Future Date Predictor", "Historical Test Explorer"],
                horizontal=True,
                label_visibility="collapsed",
                key="mode",
            )
        with r_link:
            if st.button("🧠 Model Info →", use_container_width=True):
                st.session_state["page"] = "model"
                st.rerun()
    else:
        _, r_back = st.columns([1.8, 1.0])
        with r_back:
            if st.button("← Back to Dashboard", type="primary", use_container_width=True):
                st.session_state["page"] = "dashboard"
                st.rerun()

st.markdown(
    '<div class="disclaimer"><b>Disclaimer:</b> This model predicts <b>heavy rainfall (≥ 50 mm/day)</b> '
    "for the next day. It does <b>not</b> predict or confirm flooding.</div>",
    unsafe_allow_html=True,
)

# =====================================================================
# PAGE 2: MODEL INFORMATION & PERFORMANCE
# =====================================================================
if st.session_state["page"] == "model":
    m_left, m_right = st.columns(2, gap="medium")

    with m_left:
        rows = [
            ("Production model", f'{prod["name"]} + SHAP (threshold {float(prod["thr"]):.1%})'),
            ("Production training", f'Through {prod.get("trained_until", "N/A")} ({prod.get("total_rows", "N/A")} rows)'),
            ("Benchmark model", f'{bench["name"]} + SHAP (threshold {float(bench["thr"]):.1%})'),
            ("Benchmark training", "2022–Jun 2024 (tested on held-out 2025–Mar 2026)"),
            ("Target", "Heavy rainfall ≥ 50 mm/day at t + 1"),
            ("Antecedent windows", "3, 7 and 14 days (plus 7-day cumulative total)"),
            ("Probabilities", "Calibrated on the model's logit score"),
        ]
        html = "".join(f'<div class="model-row"><span>{k}</span><span>{v}</span></div>' for k, v in rows)
        with st.container(border=True):
            st.markdown('<div class="card-title">🧠 Model Information & Methodology</div>', unsafe_allow_html=True)
            st.markdown(html, unsafe_allow_html=True)
            st.markdown(
                '<div class="scope-box">This model predicts <b>heavy rainfall (≥ 50 mm/day)</b> at city level '
                "(8 Malaysian cities). It does not predict or confirm flooding.</div>",
                unsafe_allow_html=True,
            )

    with m_right:
        with st.container(border=True):
            st.markdown('<div class="card-title">📋 Held-Out Test Performance (Benchmark Model)</div>', unsafe_allow_html=True)
            if len(data) == 0:
                st.info("test_data.csv is empty, so held-out metrics are unavailable.")
            else:
                b_thr = float(bench["thr"])
                m = compute_test_metrics(data["target"], data["prob"], b_thr)
                st.caption(
                    f'{m["n"]:,} test rows • {m["pos"]:,} heavy-rain days ({m["pos"] / m["n"]:.1%}) • '
                    f"classification threshold {b_thr:.1%}"
                )
                st.markdown(metrics_html(m), unsafe_allow_html=True)
                st.caption("Heavy-rain days are rare, so precision and recall are more informative than accuracy.")

    st.stop()
left_col, right_col = st.columns([1.0, 2.45], gap="medium")

# =====================================================================
# MODE 1: FUTURE DATE PREDICTOR
# =====================================================================
if mode == "Future Date Predictor":
    thr = float(prod["thr"])

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">🎛️ Future Weather Inputs (Day t)</div>', unsafe_allow_html=True)
            default_idx = cities.index("Johor Bahru") if "Johor Bahru" in cities else 0
            city = st.selectbox("Malaysian City", cities, key="selected_city")
            obs_date = st.date_input("Observation Date (t)", value=dt.date.today())
            target_date = obs_date + dt.timedelta(days=1)
            month = obs_date.month
            default_monsoon = 1 if month in (11, 12, 1, 2, 3, 5, 6, 7, 8, 9) else 0
            for k, v in {"monsoon": default_monsoon, "temp": 27.0, "hum": 85.0, "wind": 1.8,
                         "r3": 12.0, "r7": 10.0, "r14": 9.0}.items():
                st.session_state.setdefault(f"fut_{k}", v)
            is_monsoon = st.selectbox(
                "Monsoon Season",
                [1, 0],
                format_func=lambda x: "1 — Active Monsoon" if x == 1 else "0 — Inter-Monsoon",
                key="fut_monsoon",
            )

            c_t, c_h, c_w = st.columns(3, gap="small")
            temp_c = c_t.number_input("Temp (°C)", min_value=18.0, max_value=38.0, step=0.1, key="fut_temp")
            hum_pct = c_h.number_input("Humid. (%)", min_value=40.0, max_value=100.0, step=0.5, key="fut_hum")
            wind_ms = c_w.number_input("Wind (m/s)", min_value=0.0, max_value=15.0, step=0.1, key="fut_wind")

            st.markdown('<div class="card-title" style="margin-top:12px;">💧 Antecedent Rainfall (mm/day)</div>', unsafe_allow_html=True)
            p_cols = st.columns(3, gap="small")
            for i, name in enumerate(PRESETS):
                p_cols[i].button(name, key=f"preset_{i}", on_click=apply_preset, args=(name,), use_container_width=True)
            st.caption("Demo presets also set temperature, humidity, wind and monsoon.")
            r3 = st.slider("3-Day Rolling Avg", 0.0, 200.0, step=0.5, key="fut_r3")
            r7 = st.slider("7-Day Rolling Avg", 0.0, 180.0, step=0.5, key="fut_r7")
            r14 = st.slider("14-Day Rolling Avg", 0.0, 150.0, step=0.5, key="fut_r14")
            rcum7 = round(r7 * 7.0, 2)

            st.markdown(
                f'<div class="scope-box"><b>Model trained through:</b> {prod.get("trained_until", "N/A")} '
                f'({prod.get("total_rows", "N/A")} rows). Predictions estimate heavy rainfall (≥ 50 mm/day), '
                "not confirmed flooding.</div>",
                unsafe_allow_html=True,
            )

    base_payload = {
        "Month": month,
        "Is_Monsoon": is_monsoon,
        "Temperature_C": temp_c,
        "Humidity_pct": hum_pct,
        "Wind_Speed_ms": wind_ms,
        "Rainfall_3day": r3,
        "Rainfall_7day": r7,
        "Rainfall_14day": r14,
        "Rainfall_cumsum7": rcum7,
    }
    input_row = pd.DataFrame([{**base_payload, "City": city}])
    all_rows = pd.DataFrame([{**base_payload, "City": c} for c in cities])

    p_raw = prod["pipe"].predict_proba(input_row[prod["cols"]])[:, 1]
    p = float(prod["cal"].predict_proba(logit(p_raw))[:, 1][0])
    all_raw = prod["pipe"].predict_proba(all_rows[prod["cols"]])[:, 1]
    all_rows["prob"] = prod["cal"].predict_proba(logit(all_raw))[:, 1]

    ctx = {
        "hist": False,
        "city": city,
        "p": p,
        "thr": thr,
        "target_date": target_date,
        "stats": [
            ("Temp", f"{temp_c:.1f}°C"),
            ("Humidity", f"{hum_pct:.0f}%"),
            ("Wind", f"{wind_ms:.1f} m/s"),
            ("Monsoon", "Active" if is_monsoon == 1 else "Inter-monsoon"),
            ("7-day total", f"{rcum7:.0f} mm"),
        ],
        "ante": (r3, r7, r14),
        "row_df": input_row,
        "pipe": prod["pipe"],
        "cols": prod["cols"],
        "explainer": prod_exp,
        "cities_df": all_rows,
        "map_label": f"Forecast: {target_date}",
        "model_info": prod,
        "train_note": f'Through {prod.get("trained_until", "N/A")} ({prod.get("total_rows", "N/A")} rows)',
    }

# =====================================================================
# MODE 2: HISTORICAL TEST EXPLORER
# =====================================================================
else:
    if len(data) == 0:
        st.warning("test_data.csv is empty. Re-export dashboard_files.zip before using Historical Test Explorer.")
        st.stop()

    thr = float(bench["thr"])

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">📍 Historical Test Explorer (2025–Mar 2026)</div>', unsafe_allow_html=True)
            default_idx = cities.index("Johor Bahru") if "Johor Bahru" in cities else 0
            city = st.selectbox("Malaysian City", cities, key="selected_city")
            city_df = data[data["City"] == city].sort_values("DATE").reset_index(drop=True)
            day = st.selectbox("Observation Date (t)", city_df["DATE"].dt.date.tolist()[::-1])
            row_df = city_df[city_df["DATE"].dt.date == day]
            r = row_df.iloc[0]

            st.text_input(
                "Temp / Humidity / Wind",
                value=f"{r['Temperature_C']:.1f}°C | {r['Humidity_pct']:.0f}% | {r['Wind_Speed_ms']:.1f} m/s",
                disabled=True,
            )
            show_actual = st.checkbox("Show actual next-day outcome", value=False)
            if show_actual:
                st.info("Actual: ≥ 50 mm/day" if int(r["target"]) == 1 else "Actual: < 50 mm/day")
            st.markdown(
                '<div class="scope-box">Strict held-out test data evaluated with the benchmark model (trained 2022–Jun 2024). '
                "Predictions estimate heavy rainfall (≥ 50 mm/day), not confirmed flooding.</div>",
                unsafe_allow_html=True,
            )

    p = float(r["prob"])
    day_all = data[data["DATE"].dt.date == day].copy()
    cum7 = float(r["Rainfall_cumsum7"]) if "Rainfall_cumsum7" in r.index else float(r["Rainfall_7day"]) * 7.0
    monsoon_txt = "N/A"
    if "Is_Monsoon" in r.index:
        monsoon_txt = "Active" if int(r["Is_Monsoon"]) == 1 else "Inter-monsoon"

    ctx = {
        "hist": True,
        "city": city,
        "p": p,
        "thr": thr,
        "target_date": r["target_date"].date(),
        "stats": [
            ("Temp", f"{r['Temperature_C']:.1f}°C"),
            ("Humidity", f"{r['Humidity_pct']:.0f}%"),
            ("Wind", f"{r['Wind_Speed_ms']:.1f} m/s"),
            ("Monsoon", monsoon_txt),
            ("7-day total", f"{cum7:.0f} mm"),
        ],
        "ante": (float(r["Rainfall_3day"]), float(r["Rainfall_7day"]), float(r["Rainfall_14day"])),
        "row_df": row_df,
        "pipe": bench["pipe"],
        "cols": bench["cols"],
        "explainer": bench_exp,
        "cities_df": day_all,
        "map_label": str(day),
        "city_df": city_df,
        "day": day,
        "model_info": bench,
        "train_note": "Benchmark model, trained 2022–Jun 2024 (tested on 2025–Mar 2026)",
    }

# =====================================================================
# RIBBON + COMPACT SINGLE-PAGE SECTIONS
# =====================================================================
with right_col:
    render_ribbon(ctx["cities_df"], ctx["city"], ctx["thr"])

    hero_l, hero_r = st.columns([1.3, 0.9], gap="medium")
    with hero_l:
        render_section("Map", ctx)
    with hero_r:
        render_section("Prediction", ctx)

    shap_c, ante_c = st.columns([1.1, 0.9], gap="medium")
    with shap_c:
        render_section("SHAP", ctx)
    with ante_c:
        render_section("Details", ctx)
