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
from config import CATEGORIES, POLLUTANT_LABEL, SITE_NAME, STYLE, WEATHER_FILE, category_of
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
                "Back-test a day", "Weather", "Health guide & data"])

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

# ------------------------------------------------------------------ 6. guide
with tabs[5]:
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
