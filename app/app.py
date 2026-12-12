"""
KL Air Watch - WQD7001 GA2 data product (Group 7)

Run from the product folder:   streamlit run app/app.py
Stage: interface complete with GA1 air-quality data; forecast = placeholder baseline.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import predictor
from config import (CATEGORIES, FEATURE_IMPORTANCE_FILE, MODEL_COMPARISON_FILE, N_TEST_DAYS_BASELINE,
                    POLLUTANT_LABEL, SITE_NAME, STYLE, WEATHER_FILE, category_of)
from data_loader import daily_summary, load_hourly

st.set_page_config(page_title="KL Air Watch", page_icon="🌫️", layout="wide")
plt.rcParams.update({
    "font.family": STYLE["font"], "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": STYLE["grid"], "axes.edgecolor": "#bdbdbd",
    "xtick.color": STYLE["muted"], "ytick.color": STYLE["muted"],
})


@st.cache_data
def get_data():
    h = load_hourly()
    return h, daily_summary(h)


def category_bands(ax, x_text=None):
    """Shade DOE category bands behind a chart."""
    lo = 0
    for upper, label, colour, _ in CATEGORIES[:4]:
        ax.axhspan(lo, upper, color=colour, alpha=0.07, lw=0, zorder=0)
        if x_text is not None:
            ax.text(x_text, (lo + upper) / 2, label, fontsize=8, color=STYLE["muted"],
                    va="center", ha="left", clip_on=False)
        lo = upper
    ax.set_ylim(0, 260)


def status_box(label, colour, text):
    st.markdown(
        f"<div style='padding:12px 16px;border-radius:8px;background:{colour}1a;"
        f"border-left:6px solid {colour};margin:6px 0'><b>{label}</b> — {text}</div>",
        unsafe_allow_html=True)


def hourly_chart(hours, forecast, actual=None, title=""):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    category_bands(ax, x_text=23.7)
    if actual is not None:
        ax.plot(hours, actual, color=STYLE["actual"], lw=2, marker="o", ms=4, label="Actual")
    ax.plot(hours, forecast, color=STYLE["primary"], lw=2.4, marker="o", ms=5, label="Forecast")
    ax.set_xlim(-0.5, 27); ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day (MYT)"); ax.set_ylabel("API")
    ax.legend(frameon=False, loc="upper left", ncol=2); ax.set_title(title, loc="left")
    fig.tight_layout()
    return fig


h, d = get_data()
first, last = d.index.min(), d.index.max()

# ------------------------------------------------------------------ header
st.title("KL Air Watch")
st.caption(f"Air Pollutant Index (API) outlook for {SITE_NAME} · data {first:%d %b} – {last:%d %b %Y} · "
           "WQD7001 Group 7. Constructed API from Open-Meteo CAMS data — not official DOE readings.")

tabs = st.tabs(["Tomorrow's outlook", "Recent air quality", "Daily pattern",
                "Back-test a day", "Weather", "Model performance", "Health guide & data"])

# ------------------------------------------------------------------ 1. outlook
with tabs[0]:
    fc = predictor.predict_next_day(h)
    if fc["is_placeholder"]:
        st.warning("Placeholder forecast: shows the naive baseline (tomorrow = today) "
                   "until the final model is connected.")
    label, colour, advice = category_of(fc["api_max"])
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Forecast max API · {fc['date']:%a %d %b %Y}", f"{fc['api_max']:.0f}")
    c2.metric("Category", label)
    if fc["hourly"] is not None:
        hr = fc["hourly"]
        peak = int(hr.loc[hr["api_forecast"].idxmax(), "hour"])
        c3.metric("Expected peak hour", f"{peak:02d}:00")
    status_box(label, colour, advice)
    if fc["hourly"] is not None:
        risky = hr.loc[hr["api_forecast"] > 100, "hour"]
        if len(risky):
            st.write(f"Hours forecast above 100 (Unhealthy): **{risky.min():02d}:00 – {risky.max():02d}:00**. "
                     "Plan outdoor activities outside this window where possible.")
        st.pyplot(hourly_chart(hr["hour"], hr["api_forecast"], title="Hourly outlook"))
    st.caption(f"Model: {fc['model_name']}")

# ------------------------------------------------------------------ 2. recent
with tabs[1]:
    n_days = st.slider("Show the last N days", 14, len(d), min(60, len(d)), step=7)
    dd = d.iloc[-n_days:]
    fig, ax = plt.subplots(figsize=(11, 4))
    category_bands(ax)
    ax.plot(dd.index, dd["api_mean"], color="#9c9c9c", lw=1.4, label="Daily mean")
    ax.plot(dd.index, dd["api_max"], color=STYLE["actual"], lw=1.4, label="Daily max")
    ax.scatter(dd.index, dd["api_max"], c=[category_of(v)[1] for v in dd["api_max"]],
               s=36, zorder=3, edgecolor="white", linewidth=1)
    ax.set_ylabel("API"); ax.legend(frameon=False, loc="lower left", ncol=2)
    ax.set_title("Daily maximum API (dots coloured by DOE category) and daily mean", loc="left")
    fig.autofmt_xdate(); fig.tight_layout()
    st.pyplot(fig)

    counts = dd["category"].value_counts()
    cols = st.columns(4)
    for col, (_, lab, colour, _) in zip(cols, CATEGORIES[:4]):
        col.metric(f"{lab} days", int(counts.get(lab, 0)))
        col.caption(f"{counts.get(lab, 0) / len(dd) * 100:.0f}% of the period")
    worst = dd.sort_values("api_max", ascending=False).head(5)
    st.markdown("**Worst days in this period**")
    st.dataframe(pd.DataFrame({
        "Date": worst.index.strftime("%a %d %b"),
        "Max API": worst["api_max"].round(0).astype(int),
        "Category": worst["category"],
        "Peak hour": worst["peak_hour"].map(lambda x: f"{x:02d}:00"),
        "Main pollutant": worst["dominant_at_peak"].map(lambda p: POLLUTANT_LABEL.get(p, p)),
    }), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ 3. pattern
with tabs[2]:
    prof = h.groupby("hour")["api"].agg(mean="mean", p90=lambda s: s.quantile(0.9))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    category_bands(ax, x_text=23.7)
    ax.fill_between(prof.index, prof["mean"], prof["p90"], color=STYLE["primary"], alpha=0.15,
                    label="Mean to 90th percentile")
    ax.plot(prof.index, prof["mean"], color=STYLE["primary"], lw=2.4, marker="o", ms=4, label="Average")
    ax.set_xlim(-0.5, 27); ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day (MYT)"); ax.set_ylabel("API")
    ax.set_title("A typical day: average hourly API", loc="left"); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); st.pyplot(fig)

    best = prof["mean"].nsmallest(3).index.sort_values()
    worst_h = prof["mean"].nlargest(3).index.sort_values()
    c1, c2 = st.columns(2)
    c1.success("Cleanest hours on average: " + ", ".join(f"{x:02d}:00" for x in best))
    c2.error("Highest-risk hours on average: " + ", ".join(f"{x:02d}:00" for x in worst_h))

    share = (h["dominant"].value_counts(normalize=True) * 100).round(1)
    st.markdown("**Which pollutant sets the API?** (share of hours)")
    st.bar_chart(share.rename(index=lambda p: POLLUTANT_LABEL.get(p, p)))

# ------------------------------------------------------------------ 4. back-test
with tabs[3]:
    options = [x.strftime("%Y-%m-%d") for x in d.index[1:]]
    pick = st.select_slider("Pick a day: the forecast uses only data from before that day",
                            options=options, value=options[-10])
    day = pd.Timestamp(pick)
    bt = predictor.predict_next_day(h, as_of_date=day - pd.Timedelta(days=1))
    act = h[h["date"] == day][["hour", "api"]]
    a_max = float(act["api"].max())
    c1, c2 = st.columns(2)
    c1.metric("Actual daily max", f"{a_max:.0f}")
    c1.caption(f"Category: {category_of(a_max)[0]}")
    c2.metric("Forecast daily max", f"{bt['api_max']:.0f}")
    c2.caption(f"{bt['api_max'] - a_max:+.0f} vs actual · category: {category_of(bt['api_max'])[0]}")
    if bt["hourly"] is not None:
        m = act.merge(bt["hourly"], on="hour")
        st.pyplot(hourly_chart(m["hour"], m["api_forecast"], m["api"], title=f"Forecast vs actual · {pick}"))
        st.write(f"Mean absolute error over the 24 hours: **{(m['api_forecast'] - m['api']).abs().mean():.1f}** API points.")

# ------------------------------------------------------------------ 5. weather
with tabs[4]:
    if WEATHER_FILE is None:
        st.info("Weather page will be added when the merged air-quality + weather table (M1) is ready: "
                "temperature, humidity, cloud cover, wind and solar radiation against API.")
    else:
        st.write("TODO: weather charts")

# ------------------------------------------------------------------ 6. model performance
METRIC_LABELS = {"MAE": "MAE (lower is better)", "RMSE": "RMSE (lower is better)",
                 "R2": "R² (higher is better)", "category_accuracy": "DOE category accuracy, % (higher is better)",
                 "vu_recall": "Very Unhealthy days caught, % (higher is better)"}


def baseline_scores(daily: pd.DataFrame, n_test: int) -> dict:
    """Naive baseline on the last n_test days: tomorrow's max API = today's max API."""
    t = pd.DataFrame({"actual": daily["api_max"], "pred": daily["api_max"].shift(1)}).dropna().iloc[-n_test:]
    e = t["pred"] - t["actual"]
    cat_a = [category_of(v)[0] for v in t["actual"]]
    cat_p = [category_of(v)[0] for v in t["pred"]]
    vu = t["actual"] > 200
    return {
        "window": (t.index.min(), t.index.max()),
        "MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean())),
        "R2": 1 - (e ** 2).sum() / ((t["actual"] - t["actual"].mean()) ** 2).sum(),
        "category_accuracy": float(np.mean([a == p for a, p in zip(cat_a, cat_p)]) * 100),
        "vu_recall": float(((t["pred"] > 200) & vu).sum() / max(vu.sum(), 1) * 100),
        "n_vu": int(vu.sum()), "table": t,
    }


with tabs[5]:
    if MODEL_COMPARISON_FILE.exists():
        mc = pd.read_csv(MODEL_COMPARISON_FILE)
        st.subheader("Model comparison on the test period")
        st.dataframe(mc.round(2), hide_index=True, use_container_width=True)

        metrics = [m for m in METRIC_LABELS if m in mc.columns]
        pick_m = st.selectbox("Compare models by", metrics, format_func=lambda m: METRIC_LABELS[m])
        has_fs = "feature_set" in mc.columns and mc["feature_set"].nunique() > 1
        fig, ax = plt.subplots(figsize=(9, 0.5 * len(mc) + 1.2))
        lab = mc["model"] + ((" · " + mc["feature_set"]) if has_fs else "")
        colors = [STYLE["primary"] if fs == "air_weather" else "#8fb8ec"
                  for fs in (mc["feature_set"] if has_fs else [None] * len(mc))]
        ax.barh(lab, mc[pick_m], color=colors, height=0.6)
        for i, v in enumerate(mc[pick_m]):
            ax.text(v, i, f" {v:.1f}", va="center", fontsize=9)
        ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlabel(METRIC_LABELS[pick_m]); fig.tight_layout(); st.pyplot(fig)

        if has_fs:
            st.subheader("Does weather help?")
            piv = mc.pivot_table(index="model", columns="feature_set", values=pick_m)
            st.dataframe(piv.round(2), use_container_width=True)
            st.caption("Same models trained with and without the weather features.")

        if FEATURE_IMPORTANCE_FILE.exists():
            fi = pd.read_csv(FEATURE_IMPORTANCE_FILE).sort_values("importance", ascending=False).head(12)
            st.subheader("What drives the forecast?")
            fig, ax = plt.subplots(figsize=(8, 0.4 * len(fi) + 1))
            ax.barh(fi["feature"][::-1], fi["importance"][::-1], color=STYLE["primary"], height=0.6)
            ax.grid(axis="y", visible=False); ax.set_xlabel("Importance")
            fig.tight_layout(); st.pyplot(fig)
    else:
        st.info("Model results from the modelling team are not available yet. "
                "Below is the naive baseline every model must beat, computed from the real data.")

    b = baseline_scores(d, N_TEST_DAYS_BASELINE)
    st.subheader("Reference: naive baseline (tomorrow's max API = today's)")
    st.caption(f"Test period {b['window'][0]:%d %b} – {b['window'][1]:%d %b %Y} "
               f"({N_TEST_DAYS_BASELINE} days, {b['n_vu']} Very Unhealthy days).")
    c = st.columns(4)
    c[0].metric("MAE", f"{b['MAE']:.1f}")
    c[1].metric("RMSE", f"{b['RMSE']:.1f}")
    c[2].metric("Category accuracy", f"{b['category_accuracy']:.0f}%")
    c[3].metric("VU days caught", f"{b['vu_recall']:.0f}%")
    bt_tab = b["table"]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    category_bands(ax)
    ax.plot(bt_tab.index, bt_tab["actual"], color=STYLE["actual"], lw=2, marker="o", ms=4, label="Actual daily max")
    ax.plot(bt_tab.index, bt_tab["pred"], color=STYLE["secondary"], lw=1.6, marker="o", ms=4, label="Naive forecast")
    ax.set_ylabel("API"); ax.legend(frameon=False, loc="lower left", ncol=2)
    ax.set_title("Naive baseline on the test period", loc="left")
    fig.autofmt_xdate(); fig.tight_layout(); st.pyplot(fig)

# ------------------------------------------------------------------ 7. guide
with tabs[6]:
    st.subheader("DOE API categories and what to do")
    lo = 0
    for upper, lab, colour, advice in CATEGORIES:
        rng = f"{lo + 1 if lo else 0}–{int(upper)}" if np.isfinite(upper) else f"> {lo}"
        status_box(f"{lab} ({rng})", colour, advice)
        lo = int(upper) if np.isfinite(upper) else lo
    st.subheader("About the data")
    st.markdown(f"""
- **Air quality:** Open-Meteo Air Quality API (CAMS model), grid cell {SITE_NAME}, hourly,
  {first:%d %b} – {last:%d %b %Y} (Malaysia time), {len(d)} complete days, {len(h):,} hours. Licence CC BY 4.0.
- **API:** reconstructed with the DOE APIMS sub-index formulas from PM2.5, PM10, O₃, CO, NO₂ and SO₂.
  It is an *API-like index* from modelled concentrations and can differ from official station readings.
- **Not an official warning.** Always follow DOE / APIMS and Ministry of Health advisories.
""")
