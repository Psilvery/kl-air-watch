"""
KL Air Watch - WQD7001 data product (Group 7)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import live_data
import predictor
import results
from config import (CARD_LIGHT, CARD_MID, CATEGORIES, DAILY_API_FIGURE, DAILY_CORRELATION_FIGURE, EDGE_COLOR,
                    EFFECT_DOWN, EFFECT_UP, FEATURE_LABELS, GRID_COLOR, HIGH_API_THRESHOLD, LIGHT_LINE, LIVE_PAST_DAYS,
                    LIVE_REFRESH_SECONDS, MODEL_COLORS, NAVY, NOTE_TEXT, POLLUTANT_LABEL, REQUIRED_FILES, SITE_NAME,
                    TEMPERATURE_FIGURE, TEXT, TEXT_MUTED, THRESHOLD_COLOR, UNHEALTHY_FROM, WEATHER_SITE, category_of)
from data_loader import add_time_columns, daily_summary, load_hourly

MAIN = predictor.MAIN_MODEL      # "Ridge"
ALERT = predictor.ALERT_MODEL    # "XGBoost"
BASE = predictor.BASELINE        # "Persistence (baseline)"
ROLES = {
    MAIN: "Main model",
    ALERT: "High-pollution alert model",
    BASE: "Baseline: highest API in the past 24 h",
}

st.set_page_config(page_title="KL Air Watch", page_icon="🌫️", layout="wide")

# Page style (CSS) in the colours of M4's slides. "!important" makes a rule win over Streamlit's own style.
PAGE_STYLE = f"""
<style>
h1 {{ color: {NAVY} !important; font-style: italic !important; font-weight: 800 !important; }}
h2, h3 {{ color: {NAVY} !important; }}
/* limit the page width, so that the charts shrink together with the text when the browser is zoomed out */
.block-container, [data-testid='stMainBlockContainer'] {{ max-width: 1200px !important; }}
/* a box around every number */
[data-testid='stMetric'] {{ background: #F4F8FA; border: 1px solid #C9D6DE; border-radius: 10px; }}
[data-testid='stMetric'] {{ padding: 12px 16px; }}
[data-testid='stMetric'] label, [data-testid='stMetric'] label p {{ color: {TEXT} !important; }}
[data-testid='stMetricValue'] {{ color: {NAVY} !important; }}
/* key message at the top of a page */
p.page-message {{ color: {TEXT_MUTED} !important; font-size: 1.15rem !important; }}
p.page-message {{ margin: 0.2rem 0 0.8rem 0 !important; }}
/* cards: label in capitals, big value, note */
.card {{ border-radius: 10px; padding: 14px 18px; margin: 6px 0; }}
.card-label {{ font-size: 0.8rem; font-weight: 700; letter-spacing: 0.04em; }}
.card-value {{ font-size: 1.5rem; font-weight: 700; line-height: 1.3; }}
.card-note {{ font-size: 0.95rem; margin-top: 2px; }}
.card-light {{ background: {CARD_LIGHT}; color: {NAVY}; }}
.card-light .card-note {{ color: {NOTE_TEXT}; }}
.card-mid {{ background: {CARD_MID}; color: {NAVY}; }}
.card-dark {{ background: {NAVY}; color: #FFFFFF; }}
.card-dark .card-note {{ color: {CARD_LIGHT}; }}
/* box with a DOE category and its advice */
.status-box {{ border-radius: 10px; padding: 12px 16px; margin: 6px 0; color: {TEXT}; }}
.status-box b {{ color: {NAVY}; }}
.status-dot {{ display: inline-block; width: 0.8em; height: 0.8em; border-radius: 50%; border: 1px solid #00000033;
              margin-right: 6px; vertical-align: -0.05em; }}
/* DOE colour scale with a marker for every forecast */
.scale {{ display: flex; border-radius: 8px; overflow: hidden; }}
.scale div {{ color: {TEXT}; text-align: center; padding: 6px 0; font-size: 0.8rem; }}
.marker {{ height: 1.5rem; font-size: 0.9rem; white-space: nowrap; }}
.marker-left {{ text-align: right; }}
.triangle {{ display: inline-block; width: 1em; text-align: center; }}
</style>
"""
st.markdown(PAGE_STYLE, unsafe_allow_html=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID_COLOR,
    "axes.edgecolor": EDGE_COLOR,
    "axes.titlecolor": NAVY,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
})

missing_files = [path.name for path in REQUIRED_FILES if not path.exists()]
if missing_files:
    st.error("These files are missing from the app folder: " + ", ".join(missing_files))
    st.stop()


# st.cache_data: read the files once, not on every click
# st.fragment: a click inside the function reruns only that function
@st.cache_data
def get_data():
    hourly = load_hourly()
    return hourly, daily_summary(hourly)


@st.cache_data
def get_results():
    return (results.load_comparison(), results.load_test_predictions(), results.load_high_api(),
            results.load_coefficients(), results.load_feature_importance(), results.load_model_selection())


# ttl: download again after one hour
@st.cache_data(ttl=LIVE_REFRESH_SECONDS, show_spinner="Downloading the latest data from Open-Meteo ...")
def get_live_table():
    return add_time_columns(live_data.get_latest())


hourly, daily = get_data()
first = daily.index.min()
last = daily.index.max()
comparison, test_pred, high_api, coefficients, importance, selection = get_results()


def show_fig(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def category_bands(ax, x_text=None):
    lower = 0
    for upper, label, colour, _advice in CATEGORIES[:4]:
        ax.axhspan(lower, upper, color=colour, alpha=0.08, lw=0, zorder=0)
        if x_text is not None:
            ax.text(x_text, (lower + upper) / 2, label, fontsize=8, color=TEXT_MUTED,
                    va="center", ha="left", clip_on=False)
        lower = upper
    ax.axhline(HIGH_API_THRESHOLD, color=THRESHOLD_COLOR, lw=1.2, ls="--", zorder=1)
    ax.set_ylim(0, 260)


def time_axis(ax, hours=True):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
    if hours:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def page_message(text):
    st.markdown(f"<p class='page-message'>{text}</p>", unsafe_allow_html=True)


def card(label, value, note, where, tone="light"):
    where.markdown(f"<div class='card card-{tone}'>"
                   f"<div class='card-label'>{label.upper()}</div>"
                   f"<div class='card-value'>{value}</div>"
                   f"<div class='card-note'>{note}</div></div>", unsafe_allow_html=True)


def tint(colour, strength):
    return f"linear-gradient({colour}{strength}, {colour}{strength}) #FFFFFF"


def status_box(label, colour, text):
    st.markdown(f"<div class='status-box' style='background:{tint(colour, '24')}'>"
                f"<span class='status-dot' style='background:{colour}'></span><b>{label}</b> — {text}</div>",
                unsafe_allow_html=True)


def model_scale(forecasts):
    html = "<div class='scale'>"
    lower = 0
    for upper, label, colour, _advice in CATEGORIES[:4]:
        html += f"<div style='flex:{upper - lower};background:{tint(colour, '66')}'>{label}</div>"
        lower = upper
    html += "</div>"
    scale_end = lower

    triangle = "<span class='triangle'>▲</span>"
    lowest_first = sorted(forecasts.items(), key=lambda item: item[1])
    for name, value in lowest_first:
        position = min(value / scale_end * 100, 100)
        if position <= 50:
            html += (f"<div class='marker' style='margin-left:calc({position:.1f}% - 0.5em)'>"
                     f"{triangle}{name} {value:.0f}</div>")
        else:      # keeps the text on the page on small screens
            html += (f"<div class='marker marker-left' style='margin-right:calc({100 - position:.1f}% - 0.5em)'>"
                     f"{name} {value:.0f}{triangle}</div>")
    st.markdown(html, unsafe_allow_html=True)


def average_error(predicted, actual):
    return (predicted - actual).abs().mean()


def choose_data():
    live_label = "Live: latest Open-Meteo data"
    study_label = f"Study period: {first:%d %b} – {last:%d %b %Y}"
    source = st.radio("Data", [live_label, study_label], horizontal=True)

    if source == live_label:
        try:
            table = get_live_table()
            forecast = predictor.forecast_next_24h(table)
            st.caption(f"Live data up to {table['time'].max():%a %d %b %Y %H:%M} (Malaysia time).")
            now_myt = pd.Timestamp.now(tz="UTC").tz_localize(None) + pd.Timedelta(hours=8)
            if now_myt - table["time"].max() > pd.Timedelta(hours=3):
                st.warning("The latest complete data are more than 3 hours old.")
            return table, forecast
        except Exception as error:      # any problem with the download or the data: use the study data
            st.warning(f"Could not use the latest data ({type(error).__name__}). Showing the study period instead.")
    return hourly, predictor.forecast_next_24h(hourly)


def show_current_conditions(table):
    now = table.iloc[-1]
    pollutant = POLLUTANT_LABEL[now["dominant"]].split(" (")[0]
    st.markdown(f"**Latest hour in the data: {now['time']:%a %d %b %H:%M}**")
    cols = st.columns(5)
    cols[0].metric("API", f"{now['api']:.0f}")
    cols[1].metric("Main pollutant", pollutant)
    cols[2].metric("Temperature", f"{now['temp']:.0f} °C")
    cols[3].metric("Humidity", f"{now['rh']:.0f}%")
    cols[4].metric("Wind", f"{now['wind']:.0f} km/h")


def category_rank(value):
    rank = 0
    for upper, _label, _colour, _advice in CATEGORIES:
        if value > upper:
            rank += 1
    return rank


def show_forecast(forecast, check):
    forecasts = forecast["forecasts"]
    label, colour, advice = category_of(forecast["main"])

    col1, col2, col3 = st.columns(3)
    col1.metric("Highest API expected in the next 24 hours", f"{forecast['main']:.0f}")
    col1.caption(f"{forecast['window_start']:%a %d %b %H:%M} – {forecast['window_end']:%a %d %b %H:%M} · {MAIN}")
    col2.metric("Category", label)
    col3.metric("Likely range", f"{forecast['likely_low']:.0f} – {forecast['likely_high']:.0f}")
    range_note = "Based on 80% of the test-period errors."
    if len(check) > 0:
        last_days = check.tail(7)
        range_note += f" It held the actual value on {last_days['in_range'].sum()} of the last {len(last_days)} days."
    col3.caption(range_note)
    status_box(label, colour, advice)
    model_scale(forecasts)

    # M3's rule: remind the user when both reference models are in a higher category than Ridge
    main_rank = category_rank(forecasts[MAIN])
    reminder = ""
    if category_rank(forecasts[ALERT]) > main_rank and category_rank(forecasts[BASE]) > main_rank:
        reminder = ("The two reference forecasts (XGBoost and persistence) show a higher API category. "
                    "Please watch for changes in air quality.")

    if forecasts[MAIN] > HIGH_API_THRESHOLD or forecasts[ALERT] > HIGH_API_THRESHOLD:
        st.error(f"Warning: Very Unhealthy air (API above {HIGH_API_THRESHOLD}) is possible in the next 24 hours. "
                 f"{reminder}")
    elif reminder:
        st.warning(reminder)


def recent_record_warning(check, forecast):
    recent_days = check.tail(7)
    if len(recent_days) < 3:
        return
    main_error = average_error(recent_days[MAIN], recent_days["actual"])
    base_error = average_error(recent_days[BASE], recent_days["actual"])
    if main_error <= base_error:
        return
    direction = "too low"
    if recent_days[MAIN].mean() > recent_days["actual"].mean():
        direction = "too high"
    st.warning(f"Last {len(recent_days)} days: the main model was off by {main_error:.0f} API points on average "
               f"({direction}), the persistence baseline by {base_error:.0f}. Persistence "
               f"({forecast['forecasts'][BASE]:.0f}) is currently the better guide.")


def forecast_table(forecast):
    rows = []
    for name, value in forecast["forecasts"].items():
        rows.append({
            "Model": name,
            "Role": ROLES[name],
            "Highest API, next 24 h": round(value),
            "Category": category_of(value)[0],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def forecast_chart(table, forecast):
    past_48h = table[table["time"] > forecast["issued_at"] - pd.Timedelta(hours=48)]
    line_styles = {MAIN: (2.4, "--"), ALERT: (1.8, "--"), BASE: (1.8, ":")}      # width, pattern
    fig, ax = plt.subplots(figsize=(11, 3.8))
    category_bands(ax)
    ax.axvspan(forecast["window_start"], forecast["window_end"], color=NAVY, alpha=0.05, lw=0)
    ax.plot(past_48h["time"], past_48h["api"], color=NAVY, lw=2, label="Hourly API, past 48 h")
    for name, value in forecast["forecasts"].items():
        width, pattern = line_styles[name]
        ax.hlines(value, forecast["window_start"], forecast["window_end"], colors=MODEL_COLORS[name],
                  lw=width, linestyles=pattern, label=f"{name}: {value:.0f}")
    ax.axvline(forecast["issued_at"], color=TEXT_MUTED, lw=1, ls=":")
    ax.set_xlim(past_48h["time"].min(), forecast["window_end"])
    ax.set_ylabel("API")
    ax.legend(frameon=False, loc="lower left", ncol=4, fontsize=9)
    ax.set_title("Past 48 hours and the forecasts of the highest API in the next 24 hours", loc="left")
    time_axis(ax)
    show_fig(fig)


def daily_record(check):
    st.subheader("Forecast vs what happened, day by day", anchor=False)
    if len(check) == 0:
        st.info("Not enough data yet to compare forecasts with what happened.")
        return

    line_patterns = {MAIN: "-", ALERT: "-", BASE: ":"}
    for col, name in zip(st.columns(3), line_patterns):
        error = average_error(check[name], check["actual"])
        col.metric(f"{name}: average error ({len(check)} days)", f"{error:.1f}")
    st.caption("Each forecast was made at 23:00 the evening before, using only data up to that hour. "
               "Days from the training period are left out.")

    fig, ax = plt.subplots(figsize=(11, 3.8))
    category_bands(ax)
    dates = pd.to_datetime(check["date"])
    ax.plot(dates, check["actual"], color=NAVY, lw=2.2, marker="o", ms=5, label="Actual highest API")
    for name, pattern in line_patterns.items():
        ax.plot(dates, check[name], color=MODEL_COLORS[name], lw=1.6, marker="o", ms=4, ls=pattern, label=name)
    ax.set_ylabel("Highest API of the day")
    ax.legend(frameon=False, loc="lower left", ncol=4, fontsize=9)
    ax.set_title(f"Forecast made at 23:00 the evening before vs the day's highest API (last {len(check)} days)",
                 loc="left")
    time_axis(ax, hours=False)
    show_fig(fig)


def day_by_day():
    st.subheader("Day by day", anchor=False)
    unhealthy_days = (daily["api_max"] > UNHEALTHY_FROM).sum()
    worst_date = daily["api_max"].idxmax()
    worst = daily.loc[worst_date]
    col1, col2 = st.columns(2)
    card("Health burden", f"{unhealthy_days} of {len(daily)} days",
         f"reached Unhealthy or above (highest API of the day above {UNHEALTHY_FROM})", col1, tone="mid")
    card("Worst day", f"API {worst['api_max']:.0f} on {worst_date:%a %d %b}",
         f"{worst['category']}, peak at {worst['peak_hour']:02d}:00, set by "
         f"{POLLUTANT_LABEL[worst['dominant_at_peak']]}", col2)

    st.image(DAILY_API_FIGURE)

    for col, (_upper, label, _colour, _advice) in zip(st.columns(4), CATEGORIES[:4]):
        days = (daily["category"] == label).sum()
        col.metric(f"{label} days", days)
        col.caption(f"{days / len(daily) * 100:.0f}% of the {len(daily)} days")


def typical_day():
    st.subheader("A typical day", anchor=False)
    api_by_hour = hourly.groupby("hour")["api"]
    average = api_by_hour.mean()
    high = api_by_hour.quantile(0.9)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    category_bands(ax, x_text=23.7)
    ax.fill_between(average.index, average, high, color=NAVY, alpha=0.15, label="Mean to 90th percentile")
    ax.plot(average.index, average, color=NAVY, lw=2.4, marker="o", ms=4, label="Average")
    ax.set_xlim(-0.5, 27)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day (MYT)")
    ax.set_ylabel("API")
    ax.set_title("Average hourly API over all days", loc="left")
    ax.legend(frameon=False, loc="upper left")
    show_fig(fig)

    peaks_15_19 = daily["peak_hour"].between(15, 19).mean() * 100
    most_common_hour = daily["peak_hour"].mode().iloc[0]
    col1, col2, col3 = st.columns(3)
    card("Lowest mean API", f"{average.min():.1f} at {average.idxmin():02d}:00", "mean of all days", col1)
    card("Highest mean API", f"{average.max():.1f} at {average.idxmax():02d}:00",
         f"90th percentile {high[average.idxmax()]:.1f}", col2, tone="mid")
    card("Peak timing", f"{peaks_15_19:.1f}% of peaks",
         f"15:00 to 19:00, most often at {most_common_hour:02d}:00", col3)


def main_pollutant():
    st.subheader("Which pollutant sets the API?", anchor=False)
    pm25_hours = (hourly["dominant"] == "pm25").mean() * 100
    ozone_hours = (hourly["dominant"] == "o3").mean() * 100
    ozone_days = (daily["dominant_at_peak"] == "o3").sum()
    very_unhealthy = daily[daily["api_max"] > HIGH_API_THRESHOLD]
    ozone_very_unhealthy = (very_unhealthy["dominant_at_peak"] == "o3").sum()
    col1, col2, col3 = st.columns(3)
    card("Typical level", f"{pm25_hours:.1f}% of hours",
         f"PM2.5 gives the highest sub-index (ozone in {ozone_hours:.1f}% of hours)", col1)
    card("Daily peak", f"{ozone_days} of {len(daily)} days",
         f"ozone sets the daily peak ({ozone_days / len(daily) * 100:.1f}% of days)", col2, tone="mid")
    card("Very Unhealthy days", f"{ozone_very_unhealthy} of {len(very_unhealthy)}",
         "Very Unhealthy days with ozone at the peak", col3, tone="dark")
    st.caption("The overall API is the highest sub-index among the six pollutants. Late-afternoon ozone is the main "
               "contributor to extreme daily values, while PM2.5 sets the typical level for most hours.")


def choose_test_forecast():
    st.caption(f"Test set: {len(test_pred)} hourly forecasts, {test_pred['time'].min():%d %b %H:%M} – "
               f"{test_pred['time'].max():%d %b %Y %H:%M}, not used for training.")

    models = [name for name in test_pred.columns if name not in ("time", "actual", BASE)]
    days = test_pred["time"].dt.strftime("%a %d %b")
    hours = test_pred["time"].dt.strftime("%H:%M")

    # the sliders start at the most polluted forecast hour of the test period
    worst = test_pred["actual"].idxmax()
    col1, col2, col3 = st.columns([1, 2, 2])
    model = col1.selectbox("Model", models, index=models.index(MAIN))
    day = col2.select_slider("Day", options=days.unique(), value=days[worst])
    hours_that_day = hours[days == day].tolist()
    start_hour = hours[worst]
    if start_hour not in hours_that_day:
        start_hour = hours_that_day[0]
    hour = col3.select_slider("Hour the forecast was made", options=hours_that_day, value=start_hour)
    row = test_pred[(days == day) & (hours == hour)].iloc[0]
    return model, row


def yes_no(value):
    if value:
        return "yes"
    return "no"


def replay_forecast(model, row):
    made_at = row["time"]
    window_start = made_at + pd.Timedelta(hours=1)
    window_end = made_at + pd.Timedelta(hours=24)
    st.caption(f"Forecast made at {made_at:%a %d %b %H:%M}. It covers the next 24 hours: "
               f"{window_start:%a %d %b %H:%M} – {window_end:%a %d %b %H:%M}.")
    actual = row["actual"]
    predicted = row[model]
    baseline = row[BASE]
    col1, col2, col3 = st.columns(3)
    col1.metric("Actual highest API, next 24 h", f"{actual:.0f}")
    col1.caption(f"Category: {category_of(actual)[0]}")
    col2.metric(f"{model} forecast", f"{predicted:.0f}")
    col2.caption(f"{predicted - actual:+.1f} vs actual · category: {category_of(predicted)[0]}")
    col3.metric("Persistence baseline", f"{baseline:.0f}")
    col3.caption(f"{baseline - actual:+.1f} vs actual · category: {category_of(baseline)[0]}")

    before = hourly[(hourly["time"] > made_at - pd.Timedelta(hours=24)) & (hourly["time"] <= made_at)]
    after = hourly[(hourly["time"] >= window_start) & (hourly["time"] <= window_end)]
    peak = after.loc[after["api"].idxmax()]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    category_bands(ax)
    ax.axvspan(window_start, window_end, color=NAVY, alpha=0.05, lw=0)
    ax.plot(before["time"], before["api"], color=LIGHT_LINE, lw=1.8, label="Hourly API before the forecast")
    ax.plot(after["time"], after["api"], color=NAVY, lw=2, marker="o", ms=3, label="What happened next")
    ax.hlines(predicted, window_start, window_end, colors=MODEL_COLORS[model], lw=2.6, linestyles="--",
              label=f"{model}: forecast highest API")
    ax.hlines(baseline, window_start, window_end, colors=MODEL_COLORS[BASE], lw=2, linestyles=":",
              label="Persistence baseline")
    ax.annotate(f"actual peak {peak['api']:.0f} at {peak['time']:%H:%M}", (peak["time"], peak["api"]),
                xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    ax.axvline(made_at, color=TEXT_MUTED, lw=1, ls=":")
    ax.set_ylabel("API")
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=9)
    ax.set_title(f"Forecast made at {made_at:%a %d %b %H:%M} vs the next 24 hours", loc="left")
    time_axis(ax)
    show_fig(fig)

    alert = predicted > HIGH_API_THRESHOLD
    really_high = actual > HIGH_API_THRESHOLD
    if alert and really_high:
        verdict = "correct alert"
    elif really_high:
        verdict = "missed"
    elif alert:
        verdict = "false alert"
    else:
        verdict = "correctly no alert"
    st.write(f"Very Unhealthy (API > {HIGH_API_THRESHOLD}) in the next 24 h: "
             f"actual **{yes_no(really_high)}**, {model} alert **{yes_no(alert)}** → {verdict}.")


@st.fragment
def back_test():
    model, row = choose_test_forecast()
    replay_forecast(model, row)


def ozone_by_temperature():
    st.subheader("Ozone by temperature", anchor=False)
    st.image(TEMPERATURE_FIGURE, width=760)
    st.caption("Hours split into five temperature groups of about equal size. Bars: mean ozone, from 16 µg/m³ in "
               "the coolest group to 197 µg/m³ in the hottest. Line: share of hours in which ozone sets the API. "
               "Hour by hour, temperature and ozone correlate at 0.78, relative humidity and ozone at -0.73.")


def daily_correlations():
    st.subheader("Day by day: weather and the daily maximum API", anchor=False)
    st.image(DAILY_CORRELATION_FIGURE, width=700)
    st.caption("Pearson correlations of daily values; the first column is the daily maximum API (api_max). "
               "rh = relative humidity, precip = rainfall. The strongest weather correlation with the daily maximum is "
               "cloud cover at -0.34. The day-to-day level of the daily maximum API relates more closely to pollutant "
               f"concentrations. Hourly API has a lag-one correlation of {hourly['api'].autocorr(lag=1):.2f}.")


def model_choice():
    st.subheader("Model comparison and selection", anchor=False)
    baseline = comparison[comparison["Model"] == BASE].rename(columns={
        "MAE": "Test_MAE", "RMSE": "Test_RMSE", "R2": "Test_R2"})
    rows = pd.concat([selection.sort_values("CV_Rank"), baseline])      # the baseline has no CV score
    table = pd.DataFrame({
        "Model": rows["Model"],
        "CV RMSE (training period)": rows["CV_RMSE"],
        "CV rank": rows["CV_Rank"],
        "Test MAE": rows["Test_MAE"],
        "Test RMSE": rows["Test_RMSE"],
        "Test R²": rows["Test_R2"],
    })
    decimals = {"CV RMSE (training period)": "{:.1f}", "CV rank": "{:.0f}", "Test MAE": "{:.1f}",
                "Test RMSE": "{:.1f}", "Test R²": "{:.3f}"}
    st.dataframe(table.style.format(decimals), hide_index=True, placeholder="not computed")
    st.caption("Ridge regression is the selected model because it has the lowest CV RMSE. The choice uses "
               "training data only (4-fold time-series cross-validation with a 24-hour gap); test results do "
               "not influence it. All five models beat persistence on the test set, cutting RMSE by 6% to 12%. "
               "The test differences between models are small.")


@st.fragment
def forecast_vs_actual():
    st.subheader("Forecast vs actual over the test period", anchor=False)
    models = [name for name in test_pred.columns if name not in ("time", "actual")]
    selected = st.multiselect("Show models", models, default=[MAIN, BASE])
    fig, ax = plt.subplots(figsize=(11, 4))
    category_bands(ax)
    ax.plot(test_pred["time"], test_pred["actual"], color=NAVY, lw=2, label="Actual")
    for name in selected:
        if name == BASE:
            ax.plot(test_pred["time"], test_pred[name], color=MODEL_COLORS[name], lw=1.4, ls="--", label=name)
        else:
            ax.plot(test_pred["time"], test_pred[name], color=MODEL_COLORS[name], lw=1.8, label=name)
    ax.set_ylabel("Highest API in the next 24 h")
    ax.legend(frameon=False, loc="lower left", ncol=min(len(selected) + 1, 5))
    time_axis(ax, hours=False)
    show_fig(fig)


def high_pollution_check():
    st.subheader("High-pollution hours (API above 200)", anchor=False)
    cases = high_api["High_cases"].iloc[0]
    xgboost = high_api[high_api["Model"] == ALERT].iloc[0]
    card("High-API detection remains limited", f"{ALERT} caught {xgboost['High_cases_caught']} of {cases} hours",
         "It has the smallest error when API is above 200, but every model still misses most of these hours.",
         st, tone="mid")

    table = pd.DataFrame({
        "Model": high_api["Model"],
        "MAE when API > 200": high_api["MAE_when_actual_over_200"],
        "Mean error": high_api["Mean_error_when_actual_over_200"],
        f"Caught (of {cases})": high_api["High_cases_caught"],
        "False alerts": high_api["False_alerts"],
    }).sort_values("MAE when API > 200")
    decimals = {"MAE when API > 200": "{:.2f}", "Mean error": "{:.2f}"}
    st.dataframe(table.style.format(decimals), hide_index=True)
    st.caption("Caught = the prediction also exceeded 200. Negative mean error means under-prediction. Persistence "
               "catches the most hours, but 47 of its 76 alerts are false. Ridge catches only 1 hour, so it is weak "
               "as a stand-alone warning tool. On cleaner days (117 test hours with API of 100 or below) the five "
               "trained models over-predict by about 35 to 46 points on average, persistence by 15.")


def ridge_effects():
    st.subheader("How the linear model (Ridge) reads the data", anchor=False)
    ordered = coefficients.sort_values("coefficient", key=abs, ascending=False)
    names = [FEATURE_LABELS[feature] for feature in ordered["feature"]]
    top = ordered["coefficient"].head(12).tolist()
    limit = max(abs(value) for value in top) * 1.25

    fig, ax = plt.subplots(figsize=(9, 0.38 * len(top) + 1.3))
    for i, value in enumerate(top):
        if value > 0:
            ax.barh(i, value, color=EFFECT_UP, height=0.6)
            ax.text(value, i, f" {value:+.1f}", va="center", fontsize=8, ha="left")
        else:
            ax.barh(i, value, color=EFFECT_DOWN, height=0.6)
            ax.text(value, i, f"{value:+.1f} ", va="center", fontsize=8, ha="right")
    ax.set_yticks(range(len(top)), names[:12])
    ax.invert_yaxis()
    ax.axvline(0, color=EDGE_COLOR, lw=1)
    ax.set_xlim(-limit, limit)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in forecast (API points) for a typical (1 SD) rise in the feature")
    show_fig(fig)
    st.caption("12 largest of the 29 features. Current API, 24-hour maximum ozone, aerosol optical depth and "
               "recent API summaries rank highly across model families.")


@st.fragment
def tree_importance():
    st.subheader("Which inputs the tree models use most", anchor=False)
    columns = {"Random Forest": "rf_importance", "XGBoost": "xgb_gain"}
    model = st.selectbox("Tree model", list(columns))
    share = importance[columns[model]] / importance[columns[model]].sum() * 100
    top = share.sort_values(ascending=False).head(12)
    names = [FEATURE_LABELS[feature] for feature in importance.loc[top.index, "feature"]]

    fig, ax = plt.subplots(figsize=(9, 0.38 * len(top) + 1.3))
    ax.barh(names, top, color=MODEL_COLORS[model], height=0.6)
    for i, value in enumerate(top):
        ax.text(value, i, f" {value:.0f}%", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of total importance (%)")
    show_fig(fig)
    st.caption("Random Forest: impurity; XGBoost: gain. Both tree models rely most on the current API and the 24 h "
               "maximum ozone. These scores show what the models use for prediction, not what causes pollution.")


def category_guide():
    st.subheader("DOE API categories and what to do", anchor=False)
    ranges = ["0–50", "51–100", "101–200", "201–300", "> 300"]
    for api_range, (_upper, label, colour, advice) in zip(ranges, CATEGORIES):
        status_box(f"{label} ({api_range})", colour, advice)


def about_the_data():
    st.subheader("About the data and the forecast", anchor=False)
    st.markdown(f"""
- **Data:** hourly data from Open-Meteo for central Kuala Lumpur (3.10°N, 101.70°E) over {len(daily)} complete days,
  {first:%d %b} – {last:%d %b %Y} (Malaysia time). Licence CC BY 4.0.
- **API:** pollutant concentrations (CAMS) are converted into API values with the DOE APIMS formulas. The data come from
  gridded models, not from ground stations, so the results represent the wider area covering central Kuala Lumpur.
- **Weather:** temperature, humidity, rainfall, wind speed, pressure, cloud cover and visibility, from the
  {WEATHER_SITE}.
- **Forecast:** at each hour, the maximum API over the next 24 hours.
- **Models:** OLS, Ridge, Lasso, Random Forest and XGBoost use the same 29 features. Chronological 80/20 split with a
  24-hour gap. Persistence baseline: the next 24 h maximum equals the past 24 h maximum.
- **Live data:** the first page downloads the last {LIVE_PAST_DAYS} days from Open-Meteo, at most once an hour. The
  models are not retrained on live data.
- **Not an official warning.** Always follow DOE / APIMS.
""")


def intended_use():
    st.subheader("Model choice should follow the intended use", anchor=False)
    col1, col2 = st.columns(2)
    card("General forecasting", MAIN, "The recommendation from cross-validation.", col1)
    card("Warning", ALERT, "Random Forest and XGBoost improve high-API detection and suit the warning component.",
         col2, tone="mid")


def limitations():
    st.subheader("Limitations", anchor=False)
    st.markdown("""
- The findings are limited to 95 days and the studied grid cells, and the API is reconstructed from modelled data.
- About three months of data cannot show how the models behave across seasons or other haze episodes.
- The 76 high-API test hours come from two events in mid-October.
- Consecutive hours are strongly correlated, so the 447 test rows carry less independent information than the count
  suggests.
- Tree models cannot predict above the range of the training targets.
- Forecast rain and wind are not inputs, which may explain the slow response to sudden improvements.
- The last days of the air-quality data were still forecasts when they were downloaded.
- Longer series, official station readings and more pollution episodes are needed before operational use.
""")


st.title("KL Air Watch", anchor=False)
st.caption(f"Air Pollutant Index (API) outlook for {SITE_NAME} · data {first:%d %b} – {last:%d %b %Y} · "
           "WQD7001 Group 7. Constructed API from Open-Meteo CAMS data — not official DOE readings.")
page1, page2, page3, page4, page5, page6 = st.tabs([
    "Next 24 hours", f"Air quality, {first:%b}–{last:%b}", "Back-test", "Weather", "Model performance",
    "Health guide & data"])

with page1:
    table, forecast = choose_data()
    check = predictor.daily_check(table)
    show_current_conditions(table)
    show_forecast(forecast, check)
    recent_record_warning(check, forecast)
    st.markdown("**All models for the same 24 hours**")
    forecast_table(forecast)
    forecast_chart(table, forecast)
    daily_record(check)

with page2:
    page_message("PM2.5 sets the typical level. Ozone sets the peak.")
    day_by_day()
    typical_day()
    main_pollutant()

with page3:
    back_test()

with page4:
    page_message("Recent history is highly predictive. Weather acts mainly within the day.")
    st.caption(f"Hourly weather from the {WEATHER_SITE}, matched to the air-quality data hour by hour "
               "(Malaysia time).")
    ozone_by_temperature()
    daily_correlations()

with page5:
    page_message("Recent pollution and ozone history drive the forecast. High-API detection remains limited.")
    st.caption(f"Target: the highest API in the next 24 hours, forecast every hour. Test period: "
               f"{test_pred['time'].min():%d %b %H:%M} – {test_pred['time'].max():%d %b %Y %H:%M} "
               f"({len(test_pred)} hourly forecasts).")
    model_choice()
    forecast_vs_actual()
    high_pollution_check()
    with st.expander("Ridge coefficients and feature importance"):
        ridge_effects()
        tree_importance()

with page6:
    category_guide()
    about_the_data()
    intended_use()
    limitations()
