import datetime as dt
import folium
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from streamlit_folium import st_folium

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

# =====================================================================
# THEME: DARK MINIMALIST SLATE + TEAL / CYAN
# =====================================================================
st.markdown(
    """
    <style>
    .stApp {
        background: #0f172a;
        color: #f1f5f9;
    }
    .panel {
        background: #1e293b;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .hero-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.35;
        margin-bottom: 4px;
    }
    .hero-sub {
        font-size: 0.84rem;
        color: #94a3b8;
        margin-bottom: 12px;
    }
    .strip-card {
        background: #1e293b;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 10px 12px;
        text-align: center;
        margin-bottom: 10px;
    }
    .strip-card-active {
        background: rgba(20, 184, 166, 0.14);
        border: 1px solid #14b8a6;
        border-radius: 12px;
        padding: 10px 12px;
        text-align: center;
        margin-bottom: 10px;
    }
    .strip-city {
        font-size: 0.78rem;
        color: #cbd5e1;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .strip-prob {
        font-size: 1.05rem;
        font-weight: 700;
        margin-top: 2px;
    }
    .kpi-label {
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        color: #94a3b8;
        text-transform: uppercase;
    }
    .kpi-val {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-top: 2px;
    }
    .mini-card {
        background: #0f172a;
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .mini-label {
        font-size: 0.74rem;
        color: #94a3b8;
    }
    .mini-val {
        font-size: 1.2rem;
        font-weight: 700;
        color: #06b6d4;
        margin-top: 2px;
    }
    .scope-box {
        background: rgba(15, 23, 42, 0.75);
        border-left: 3px solid #14b8a6;
        border-radius: 8px;
        padding: 10px 12px;
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 10px;
    }
    /* Style radio pill toggle */
    div[role="radiogroup"] {
        background: #1e293b;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 999px;
        padding: 4px 8px;
        display: inline-flex;
        gap: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def risk_level(p, thr):
    if p >= thr:
        return "HIGH RISK", "#ef4444"
    if p >= thr / 2:
        return "MODERATE RISK", "#f59e0b"
    return "LOW RISK", "#14b8a6"


def make_explainer(bundle):
    model = bundle["pipe"]["model"]
    if bundle["name"] == "LR":
        return shap.LinearExplainer(model, bundle["background"])
    return shap.TreeExplainer(model)


def local_shap_series(explainer, pipe, row_df, cols):
    X_one = pipe["prep"].transform(row_df[cols])
    vals = explainer(X_one).values[0]
    if vals.ndim == 2:
        vals = vals[:, 1]
    contrib = pd.Series(vals, index=X_one.columns)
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
        height=370,
        margin=dict(l=10, r=15, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1", size=12),
        xaxis=dict(
            zeroline=True,
            zerolinecolor="rgba(148,163,184,0.45)",
            gridcolor="rgba(148,163,184,0.12)",
            title="SHAP Contribution",
        ),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
    )
    return fig


def build_trend_figure(city_df, selected_day, thr):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=city_df["DATE"],
            y=city_df["prob"] * 100,
            mode="lines",
            name="Heavy Rain Risk (%)",
            line=dict(color="#06b6d4", width=2.2),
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
    sel_row = city_df[city_df["DATE"].dt.date == selected_day]
    if len(sel_row) > 0:
        fig.add_trace(
            go.Scatter(
                x=sel_row["DATE"],
                y=sel_row["prob"] * 100,
                mode="markers",
                name="Selected Date",
                marker=dict(color="#14b8a6", size=11, line=dict(color="#f8fafc", width=2)),
                hovertemplate="Selected: %{x|%Y-%m-%d}<br>Risk: %{y:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(
        height=240,
        margin=dict(l=10, r=15, t=15, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1", size=12),
        xaxis=dict(gridcolor="rgba(148,163,184,0.1)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.1)", title="Probability (%)"),
        showlegend=False,
    )
    return fig


def build_map(df_cities, selected_city, thr, zoom_center=(4.1, 109.2)):
    fmap = folium.Map(location=list(zoom_center), zoom_start=5, tiles="CartoDB dark_matter")
    for _, cr in df_cities.iterrows():
        lat, lon = CITY_COORDS[cr["City"]]
        cp = float(cr["prob"])
        label, chex = risk_level(cp, thr)
        folium.CircleMarker(
            location=[lat, lon],
            radius=9 + min(cp * 35, 16),
            color="#f8fafc" if cr["City"] == selected_city else chex,
            weight=2.5 if cr["City"] == selected_city else 1.2,
            fill=True,
            fill_color=chex,
            fill_opacity=0.88,
            tooltip=f"{cr['City']}: {cp:.1%} ({label})",
        ).add_to(fmap)
    return fmap


def render_city_strip(df_cities, selected_city, thr):
    sorted_df = df_cities.sort_values("prob", ascending=False).reset_index(drop=True)
    cols = st.columns(8, gap="small")
    for i, (_, cr) in enumerate(sorted_df.iterrows()):
        cp = float(cr["prob"])
        _, chex = risk_level(cp, thr)
        warn = " ⚠️" if cp >= thr else ""
        cls = "strip-card-active" if cr["City"] == selected_city else "strip-card"
        cols[i].markdown(
            f'<div class="{cls}">'
            f'<div class="strip-city">{cr["City"]}{warn}</div>'
            f'<div class="strip-prob" style="color:{chex};">{cp:.1%}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )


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

# =====================================================================
# HEADER
# =====================================================================
h_left, h_right = st.columns([2.4, 1.1])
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
    mode = st.radio(
        "Mode",
        ["Future Date Predictor", "Historical Test Explorer"],
        horizontal=True,
        label_visibility="collapsed",
    )

# =====================================================================
# MODE 1: FUTURE DATE PREDICTOR
# =====================================================================
if mode == "Future Date Predictor":
    thr = float(prod["thr"])
    left_col, right_col = st.columns([1.0, 2.45], gap="medium")

    with left_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**🎛️ Future Weather Inputs (Day t)**")
        default_idx = cities.index("Johor Bahru") if "Johor Bahru" in cities else 0
        city = st.selectbox("Malaysian City", cities, index=default_idx)
        obs_date = st.date_input("Observation Date (t)", value=dt.date.today())
        target_date = obs_date + dt.timedelta(days=1)
        month = obs_date.month
        default_monsoon = 1 if month in (11, 12, 1, 2, 3, 5, 6, 7, 8, 9) else 0
        is_monsoon = st.selectbox(
            "Monsoon Season",
            [1, 0],
            index=0 if default_monsoon == 1 else 1,
            format_func=lambda x: "1 — Active Monsoon" if x == 1 else "0 — Inter-Monsoon",
        )

        c_t, c_h, c_w = st.columns(3)
        temp_c = c_t.number_input("Temp (°C)", min_value=18.0, max_value=38.0, value=27.0, step=0.1)
        hum_pct = c_h.number_input("Humidity (%)", min_value=40.0, max_value=100.0, value=85.0, step=0.5)
        wind_ms = c_w.number_input("Wind (m/s)", min_value=0.0, max_value=15.0, value=1.8, step=0.1)

        st.markdown("**💧 Antecedent Rainfall (mm/day)**")
        r3 = st.slider("3-Day Rolling Avg (mm/day)", 0.0, 200.0, 12.0, 0.5)
        r7 = st.slider("7-Day Rolling Avg (mm/day)", 0.0, 180.0, 10.0, 0.5)
        r14 = st.slider("14-Day Rolling Avg (mm/day)", 0.0, 150.0, 9.0, 0.5)
        rcum7 = round(r7 * 7.0, 2)

        st.markdown(
            f'<div class="scope-box"><b>Model trained through:</b> {prod.get("trained_until", "N/A")} '
            f'({prod.get("total_rows", "N/A")} rows). Predictions estimate heavy rainfall (≥ 50 mm/day), '
            "not confirmed flooding.</div>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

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
    risk_text, risk_hex = risk_level(p, thr)

    with right_col:
        render_city_strip(all_rows, city, thr)

        k1, k2, k3 = st.columns(3)
        k1.markdown(
            f'<div class="panel"><div class="kpi-label">Selected City</div>'
            f'<div class="kpi-val">{city}</div>'
            f'<div class="kpi-sub">Forecast Date: {target_date}</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="panel"><div class="kpi-label">Next-Day Heavy Rain Prob.</div>'
            f'<div class="kpi-val" style="color:#06b6d4;">{p:.1%}</div>'
            f'<div class="kpi-sub">Alert Threshold: ≥ {thr:.1%}</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="panel"><div class="kpi-label">Risk Advisory Level</div>'
            f'<div class="kpi-val" style="color:{risk_hex};">{risk_text}</div>'
            f'<div class="kpi-sub">Explained via SHAP</div></div>',
            unsafe_allow_html=True,
        )

        # Weather Details 4-column summary grid (MSN-style)
        d1, d2, d3, d4 = st.columns(4)
        d1.markdown(
            f'<div class="mini-card"><div class="mini-label">Temperature / Humidity</div>'
            f'<div class="mini-val">{temp_c:.1f}°C • {hum_pct:.0f}%</div></div>',
            unsafe_allow_html=True,
        )
        d2.markdown(
            f'<div class="mini-card"><div class="mini-label">3-Day Avg Rainfall</div>'
            f'<div class="mini-val">{r3:.1f} mm/day</div></div>',
            unsafe_allow_html=True,
        )
        d3.markdown(
            f'<div class="mini-card"><div class="mini-label">7-Day Avg / Cumsum</div>'
            f'<div class="mini-val">{r7:.1f} • {rcum7:.0f} mm</div></div>',
            unsafe_allow_html=True,
        )
        d4.markdown(
            f'<div class="mini-card"><div class="mini-label">14-Day Avg Rainfall</div>'
            f'<div class="mini-val">{r14:.1f} mm/day</div></div>',
            unsafe_allow_html=True,
        )

        shap_col, map_col = st.columns([1.05, 1.55], gap="medium")
        with shap_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**📊 Local SHAP Feature Contributions**")
            top = local_shap_series(prod_exp, prod["pipe"], input_row, prod["cols"])
            st.plotly_chart(build_shap_figure(top), use_container_width=True)
            st.caption("Red = pushes risk UP • Cyan = pushes risk DOWN")
            st.markdown("</div>", unsafe_allow_html=True)

        with map_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(f"**🗺️ 8-City Risk Map (Forecast: {target_date})**")
            fmap = build_map(all_rows, city, thr)
            st_folium(fmap, height=405, width="stretch", returned_objects=[])
            st.markdown("</div>", unsafe_allow_html=True)

# =====================================================================
# MODE 2: HISTORICAL TEST EXPLORER
# =====================================================================
else:
    if len(data) == 0:
        st.warning("test_data.csv is empty. Re-export dashboard_files.zip before using Historical Test Explorer.")
        st.stop()

    thr = float(bench["thr"])
    left_col, right_col = st.columns([1.0, 2.45], gap="medium")

    with left_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**📍 Historical Test Explorer (2025–Mar 2026)**")
        default_idx = cities.index("Johor Bahru") if "Johor Bahru" in cities else 0
        city = st.selectbox("Malaysian City", cities, index=default_idx)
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
        st.markdown("</div>", unsafe_allow_html=True)

    p = float(r["prob"])
    risk_text, risk_hex = risk_level(p, thr)
    day_all = data[data["DATE"].dt.date == day].copy()

    with right_col:
        render_city_strip(day_all, city, thr)

        k1, k2, k3 = st.columns(3)
        k1.markdown(
            f'<div class="panel"><div class="kpi-label">Selected City</div>'
            f'<div class="kpi-val">{city}</div>'
            f'<div class="kpi-sub">Forecast Date: {r["target_date"].date()}</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="panel"><div class="kpi-label">Next-Day Heavy Rain Prob.</div>'
            f'<div class="kpi-val" style="color:#06b6d4;">{p:.1%}</div>'
            f'<div class="kpi-sub">Alert Threshold: ≥ {thr:.1%}</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="panel"><div class="kpi-label">Risk Advisory Level</div>'
            f'<div class="kpi-val" style="color:{risk_hex};">{risk_text}</div>'
            f'<div class="kpi-sub">Explained via SHAP</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(f"**📈 Heavy Rainfall Risk Trend — {city}**")
        st.plotly_chart(build_trend_figure(city_df, day, thr), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        shap_col, map_col = st.columns([1.05, 1.55], gap="medium")
        with shap_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**📊 Local SHAP Feature Contributions**")
            top = local_shap_series(bench_exp, bench["pipe"], row_df, bench["cols"])
            st.plotly_chart(build_shap_figure(top), use_container_width=True)
            st.caption("Red = pushes risk UP • Cyan = pushes risk DOWN")
            st.markdown("</div>", unsafe_allow_html=True)

        with map_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(f"**🗺️ 8-City Risk Map ({day})**")
            fmap = build_map(day_all, city, thr)
            st_folium(fmap, height=405, width="stretch", returned_objects=[])
            st.markdown("</div>", unsafe_allow_html=True)