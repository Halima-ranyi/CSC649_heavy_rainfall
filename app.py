import datetime as dt
import folium
import joblib
import numpy as np
import pandas as pd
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

st.markdown(
    """
    <style>
    .stApp { background: #070d16; color: #e6edf7; }
    .panel {
        background: #0d1624;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 14px;
    }
    .kpi-label { font-size: 0.72rem; letter-spacing: 0.08em; color: #94a3b8; text-transform: uppercase; }
    .kpi-val { font-size: 1.65rem; font-weight: 700; color: #f8fafc; margin-top: 2px; }
    .kpi-sub { font-size: 0.82rem; color: #94a3b8; }
    .city-tile {
        background: #0b1320;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 12px 14px;
    }
    .city-name { font-size: 0.82rem; color: #cbd5e1; }
    .city-pct { font-size: 1.25rem; font-weight: 700; color: #38bdf8; margin-top: 2px; }
    .scope-box {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 10px 12px;
        font-size: 0.78rem;
        color: #94a3b8;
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
    return "LOW RISK", "#22c55e"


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


def build_map(df_cities, selected_city, thr, zoom_center=(4.1, 109.2)):
    fmap = folium.Map(location=list(zoom_center), zoom_start=5, tiles="OpenStreetMap")
    for _, cr in df_cities.iterrows():
        lat, lon = CITY_COORDS[cr["City"]]
        cp = float(cr["prob"])
        _, chex = risk_level(cp, thr)
        folium.CircleMarker(
            location=[lat, lon],
            radius=9 + min(cp * 35, 16),
            color="#ffffff",
            weight=2 if cr["City"] == selected_city else 1,
            fill=True,
            fill_color=chex,
            fill_opacity=0.88,
            tooltip=f"{cr['City']}: {cp:.1%}",
        ).add_to(fmap)
    return fmap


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

h_left, h_right = st.columns([2.2, 1.3])
with h_left:
    st.markdown("### 🌧️ An Explainable Machine Learning Approach for Next-Day Heavy Rainfall Prediction in Malaysia Using Antecedent Rainfall Features")
    st.caption(
        f"Active Model: {prod['name']} + SHAP • Target: Heavy Rainfall ≥ 50 mm/day (t + 1) • Antecedent Windows: 3, 7 & 14 Days"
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
    left_col, right_col = st.columns([1.05, 2.45], gap="medium")

    with left_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**🔮 Future Weather Inputs (Day t)**")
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
        k1, k2, k3 = st.columns(3)
        k1.markdown(f'<div class="panel"><div class="kpi-label">Selected City</div><div class="kpi-val">{city}</div><div class="kpi-sub">Forecast: {target_date}</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="panel"><div class="kpi-label">Next-Day Heavy Rain Prob.</div><div class="kpi-val" style="color:#38bdf8;">{p:.1%}</div><div class="kpi-sub">Threshold: ≥ {thr:.1%}</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="panel"><div class="kpi-label">Risk Advisory Level</div><div class="kpi-val" style="color:{risk_hex};">{risk_text}</div><div class="kpi-sub">Explained via SHAP</div></div>', unsafe_allow_html=True)

        shap_col, map_col = st.columns([1.0, 1.65], gap="medium")
        with shap_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**📊 Local SHAP Feature Contributions**")
            top = local_shap_series(prod_exp, prod["pipe"], input_row, prod["cols"])
            st.bar_chart(top, height=390)
            st.caption("Positive = pushes risk UP • Negative = pushes risk DOWN")
            st.markdown("</div>", unsafe_allow_html=True)

        with map_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(f"**🗺️ 8-City Risk Map (Future Input: {target_date})**")
            fmap = build_map(all_rows, city, thr)
            st_folium(fmap, height=430, width="stretch", returned_objects=[])
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(f"**🌐 Comparative Heavy Rainfall Risk Across All 8 Cities ({target_date})**")
        day_sorted = all_rows.sort_values("prob", ascending=False).reset_index(drop=True)
        gcols = st.columns(4)
        for idx, (_, cr) in enumerate(day_sorted.iterrows()):
            with gcols[idx % 4]:
                st.markdown(
                    f'<div class="city-tile" style="margin-bottom:10px;">'
                    f'<div class="city-name">{cr["City"]}</div>'
                    f'<div class="city-pct">{float(cr["prob"]):.1%}</div></div>',
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)

# =====================================================================
# MODE 2: HISTORICAL TEST EXPLORER
# =====================================================================
else:
    if len(data) == 0:
        st.warning("test_data.csv is empty. Re-export dashboard_files.zip from Colab before using Historical Test Explorer.")
        st.stop()

    thr = float(bench["thr"])
    left_col, right_col = st.columns([1.05, 2.45], gap="medium")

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
            '<div class="scope-box">Strict held-out test data evaluated with the benchmark model (trained 2022–Jun 2024).</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    p = float(r["prob"])
    risk_text, risk_hex = risk_level(p, thr)

    with right_col:
        k1, k2, k3 = st.columns(3)
        k1.markdown(f'<div class="panel"><div class="kpi-label">Selected City</div><div class="kpi-val">{city}</div><div class="kpi-sub">Forecast: {r["target_date"].date()}</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="panel"><div class="kpi-label">Next-Day Heavy Rain Prob.</div><div class="kpi-val" style="color:#38bdf8;">{p:.1%}</div><div class="kpi-sub">Threshold: ≥ {thr:.1%}</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="panel"><div class="kpi-label">Risk Advisory Level</div><div class="kpi-val" style="color:{risk_hex};">{risk_text}</div><div class="kpi-sub">Explained via SHAP</div></div>', unsafe_allow_html=True)

        shap_col, map_col = st.columns([1.0, 1.65], gap="medium")
        with shap_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**📊 Local SHAP Feature Contributions**")
            top = local_shap_series(bench_exp, bench["pipe"], row_df, bench["cols"])
            st.bar_chart(top, height=390)
            st.caption("Positive = pushes risk UP • Negative = pushes risk DOWN")
            st.markdown("</div>", unsafe_allow_html=True)

        with map_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(f"**🗺️ 8-City Risk Map ({day})**")
            day_all = data[data["DATE"].dt.date == day].copy()
            fmap = build_map(day_all, city, thr)
            st_folium(fmap, height=430, width="stretch", returned_objects=[])
            st.markdown("</div>", unsafe_allow_html=True)