"""
KL Air Watch - WQD7001 GA2 data product (Group 7)

Run from the 04_Data_Product folder:   streamlit run app/app.py

Data:   the team dataset hourly_api_weather_v2.csv (M1), and on page 1 the latest Open-Meteo data,
        downloaded when the app is opened (live_data.py).
Models: Ridge regression (M2) is the main model, XGBoost (M3) is the high-pollution alert model,
        and the persistence baseline (highest API in the past 24 hours) is shown for comparison.
        Test-period results of all models come from the modelling team (data/model_results/).

The app has six pages (tabs). Each page is one block below, marked with a line of "=".
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import live_data
import predictor
from config import (BASELINE_COLOR, CARD_LIGHT, CARD_MID, CATEGORIES, DEFAULT_MODEL, EFFECT_DOWN, EFFECT_UP,
                    FEATURE_LABELS, HIGH_API_THRESHOLD, LIGHT_LINE, LIVE_LATITUDE, LIVE_LONGITUDE, LIVE_PAST_DAYS,
                    LIVE_REFRESH_SECONDS, NAVY, NOTE_TEXT, OUTCOMES, POLLUTANT_LABEL, SAMPLE_INPUT_FILE, SITE_NAME,
                    STYLE, TEXT, TEXT_MUTED, THRESHOLD_COLOR, UNHEALTHY_FROM, WEATHER_SITE, WEATHER_VARS, category_of)
from data_loader import daily_summary, load_hourly, prepare
from features import MIN_HOURS, REQUIRED_COLUMNS, check_input
from results import (high_api_episodes, is_baseline, load_coefficients, load_comparison,
                     load_feature_importance, load_high_api, load_model_selection, load_test_predictions,
                     model_colours, model_columns)

st.set_page_config(page_title="KL Air Watch", page_icon="🌫️", layout="wide")
# page style in the colours of M4's slides: navy bold italic title, navy headings and big numbers
# (the rest of the colours come from .streamlit/config.toml)
# ("!important" so that these win over Streamlit's own heading styles)
st.markdown(
    f"<style>h1 {{color:{NAVY} !important; font-style:italic !important; font-weight:800 !important;}} "
    f"h2, h3 {{color:{NAVY} !important;}} "
    f"[data-testid='stMetricValue'] {{color:{NAVY} !important;}} "
    # limit the page width, so that the charts shrink together with the text when the browser is zoomed out
    f".block-container, [data-testid='stMainBlockContainer'] {{max-width:1200px !important;}} "
    # a box around every number, so that the figures stand out
    f"[data-testid='stMetric'] {{background:#F4F8FA; border:1px solid #C9D6DE; border-radius:10px; "
    f"padding:12px 16px;}} "
    f"[data-testid='stMetric'] label, [data-testid='stMetric'] label p {{color:{TEXT} !important;}}</style>",
    unsafe_allow_html=True)
plt.rcParams.update({
    "font.family": STYLE["font"],
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,      # grid lines behind the bars and lines
    "grid.color": STYLE["grid"],
    "axes.edgecolor": STYLE["edge"],
    "axes.titlecolor": NAVY,
    "xtick.color": STYLE["muted"],
    "ytick.color": STYLE["muted"],
})


# =============================================================================== loading the data
# st.cache_data keeps the result in memory, so the files are read once and not on every click.

@st.cache_data
def get_data():
    hourly = load_hourly()
    daily = daily_summary(hourly)
    return hourly, daily


@st.cache_data
def get_results():
    comparison = load_comparison()
    test_pred = load_test_predictions()
    high_api = load_high_api()
    coefficients = load_coefficients()
    importance = load_feature_importance()
    selection = load_model_selection()
    return comparison, test_pred, high_api, coefficients, importance, selection


@st.cache_data(ttl=LIVE_REFRESH_SECONDS, show_spinner="Downloading the latest data from Open-Meteo ...")
def get_live_table():
    """The latest data. ttl = keep it for one hour, then download again: this keeps the forecast up to date."""
    latest = live_data.get_latest()
    return prepare(latest)


# =============================================================================== small helpers for the pages

def category_bands(ax, x_text=None):
    """Shade the DOE category bands (Good, Moderate, ...) behind a chart and draw a dashed line at API 200."""
    lower = 0
    for upper, label, colour, _advice in CATEGORIES[:4]:
        ax.axhspan(lower, upper, color=colour, alpha=0.08, lw=0, zorder=0)
        if x_text is not None:
            ax.text(x_text, (lower + upper) / 2, label, fontsize=8, color=STYLE["muted"],
                    va="center", ha="left", clip_on=False)
        lower = upper
    ax.axhline(HIGH_API_THRESHOLD, color=THRESHOLD_COLOR, lw=1.2, ls="--", zorder=1)
    ax.set_ylim(0, 260)


def show_fig(fig):
    """Draw a matplotlib figure on the page, then free its memory."""
    st.pyplot(fig)
    plt.close(fig)


def status_box(label, colour, text):
    """A rounded card in a light tint of a DOE category colour: a coloured dot, the bold label and the advice."""
    dot = (f"<span style='display:inline-block;width:0.8em;height:0.8em;border-radius:50%;background:{colour};"
           f"border:1px solid #00000033;margin-right:6px;vertical-align:-0.05em'></span>")
    # the tint is laid over white and the text colour is set, so the box looks the same in a dark theme
    st.markdown(
        f"<div style='padding:12px 16px;border-radius:10px;background:linear-gradient({colour}24, {colour}24) #FFFFFF;"
        f"color:{TEXT};margin:6px 0'>{dot}<b style='color:{NAVY}'>{label}</b> — {text}</div>",
        unsafe_allow_html=True)


# card colours as on M4's slides: (background, text colour, colour of the small note)
CARD_TONES = {
    "light": (CARD_LIGHT, NAVY, NOTE_TEXT),
    "mid": (CARD_MID, NAVY, NAVY),
    "dark": (NAVY, "#FFFFFF", CARD_LIGHT),
}


def card(label, value, note="", tone="light", where=st):
    """An M4-style card: a small capital label, one big value and a note under it (label or value may be "").
    where = st for the page, or a column (for example col1) to put the card in that column."""
    background, text_colour, note_colour = CARD_TONES[tone]
    html = f"<div style='background:{background};border-radius:10px;padding:14px 18px;margin:6px 0'>"
    if label:
        html += (f"<div style='color:{text_colour};font-size:0.8rem;font-weight:700;letter-spacing:0.04em'>"
                 f"{label.upper()}</div>")
    if value:
        html += f"<div style='color:{text_colour};font-size:1.5rem;font-weight:700;line-height:1.3'>{value}</div>"
    if note:
        html += f"<div style='color:{note_colour};font-size:0.95rem;margin-top:2px'>{note}</div>"
    html += "</div>"
    where.markdown(html, unsafe_allow_html=True)


def page_message(text):
    """The key message of a page, in the style of the subtitles on M4's slides."""
    st.markdown(f"<p style='color:{TEXT_MUTED};font-size:1.15rem;margin:0.2rem 0 0.8rem 0'>{text}</p>",
                unsafe_allow_html=True)


def time_axis(ax, hours=True):
    """Readable date labels on the x axis: '17 Oct' and, if hours=True, the time below it."""
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
    if hours:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def join_words(words):
    """['a', 'b', 'c'] -> 'a, b and c'."""
    words = list(words)
    if len(words) == 1:
        return words[0]
    return ", ".join(words[:-1]) + " and " + words[-1]


def hours_text(hours):
    """[7, 6, 8] -> '06:00, 07:00 and 08:00'."""
    texts = []
    for hour in sorted(hours):
        texts.append(f"{int(hour):02d}:00")
    return join_words(texts)


def peak_timing(daily_table):
    """Share of days (%) whose highest API came between 15:00 and 19:00, and the most common peak hour."""
    share = daily_table["peak_hour"].between(15, 19).mean() * 100
    most_common_hour = int(daily_table["peak_hour"].mode().iloc[0])
    return share, most_common_hour


def mean_absolute_error(predicted, actual):
    return (predicted - actual).abs().mean()


# =============================================================================== data used by all pages
hourly, daily = get_data()
first, last = daily.index.min(), daily.index.max()
comparison, test_pred, high_api, coefficients, importance, selection = get_results()
colours = model_colours(comparison, test_pred)   # one fixed colour per model name

st.title("KL Air Watch")
st.caption(f"Air Pollutant Index (API) outlook for {SITE_NAME} · data {first:%d %b} – {last:%d %b %Y} · "
           "WQD7001 Group 7. Constructed API from Open-Meteo CAMS data — not official DOE readings.")

tabs = st.tabs(["Next 24 hours", f"Air quality, {first:%b}–{last:%b}",
                "Back-test", "Weather", "Model performance", "Health guide & data"])


# =============================================================================== page 1: next 24 hours
MAIN = predictor.MAIN_MODEL      # "Ridge"
ALERT = predictor.ALERT_MODEL    # "XGBoost"
BASE = predictor.BASELINE        # "Persistence (baseline)"
ROLES = {
    MAIN: "Main model",
    ALERT: "High-pollution alert model",
    BASE: "Baseline: highest API in the past 24 h",
}


def model_scale(forecast):
    """DOE colour scale with one marker per forecast, so that disagreement between the models is visible."""
    html, lower = "<div style='display:flex;border-radius:8px;overflow:hidden'>", 0
    for upper, label, colour, _advice in CATEGORIES[:4]:
        html += (f"<div style='flex:{upper - lower};background:linear-gradient({colour}66, {colour}66) #FFFFFF;"
                 f"color:{TEXT};text-align:center;padding:6px 0;font-size:0.8rem'>{label}</div>")
        lower = upper
    html += "</div>"
    for name, value in sorted(forecast["forecasts"].items(), key=lambda item: item[1]):
        position = min(max(value / lower * 100, 0), 100)
        # the middle of the triangle sits exactly on the value; near the right end the text goes to the left
        if position <= 70:
            side, offset, parts = "left", position, ("▲", f"{name} {value:.0f}")
        else:
            side, offset, parts = "right", 100 - position, (f"{name} {value:.0f}", "▲")
        spans = "".join(f"<span style='display:inline-block;{'width:1em;text-align:center;' if p == '▲' else ''}'>"
                        f"{p}</span>" for p in parts)
        html += (f"<div style='position:relative;height:1.5rem'><span style='position:absolute;"
                 f"{side}:calc({offset:.1f}% - 0.5em);white-space:nowrap;font-size:0.9rem'>{spans}</span></div>")
    st.markdown(html, unsafe_allow_html=True)


def show_forecast(forecast, title):
    """Headline number (main model), its DOE category, the likely range and the health advice."""
    main_value = forecast["main"]
    label, colour, advice = category_of(main_value)
    window = (
        f"{forecast['window_start']:%a %d %b %H:%M} –"
        f" {forecast['window_end']:%a %d %b %H:%M}"
    )

    col1, col2, col3 = st.columns(3)
    col1.metric(title, f"{main_value:.0f}")
    col1.caption(f"{window} · {forecast['main_name']}")
    col2.metric("Category", label)
    if forecast["interval"] is not None:
        low = max(forecast["interval"][0], 0)
        high = forecast["interval"][1]
        col3.metric("Likely range", f"{low:.0f} – {high:.0f}")
        col3.caption(
            "80% of test-period forecasts were this close to the actual value. This"
            " may not hold in other seasons."
        )
    status_box(label, colour, advice)
    model_scale(forecast)

    # red warning when the main model or the alert model expects Very Unhealthy air
    warn = main_value > HIGH_API_THRESHOLD
    alert_value = forecast["forecasts"].get(ALERT)
    if alert_value is not None and alert_value > HIGH_API_THRESHOLD:
        warn = True
    if warn:
        st.error(
            f"Warning: Very Unhealthy air (API above {HIGH_API_THRESHOLD}) is"
            " possible in the next 24 hours."
        )


def forecast_table(forecast):
    """One row per model: its role, its forecast and the DOE category of that forecast."""
    rows = []
    for name, value in forecast["forecasts"].items():
        rows.append({
            "Model": name,
            "Role": ROLES.get(name, ""),
            "Highest API, next 24 h": round(value),
            "Category": category_of(value)[0],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def recent_record_warning(check, forecast):
    """Yellow note when, over the last 7 days, the main model was further off than the persistence baseline."""
    recent_days = check.tail(7)
    if len(recent_days) < 3 or MAIN not in recent_days.columns:
        return
    main_mae = mean_absolute_error(recent_days[MAIN], recent_days["actual"])
    base_mae = mean_absolute_error(recent_days[BASE], recent_days["actual"])
    if main_mae <= base_mae:
        return
    average_difference = (recent_days[MAIN] - recent_days["actual"]).mean()
    if average_difference > 0:
        direction = "too high"
        reason = "the air has been cleaner than in August–November 2026, the months the models learned from"
    else:
        direction = "too low"
        reason = "the air has been more polluted than the models expected from the August–November 2026 data"
    st.warning(f"Recent record (below): over the last {len(recent_days)} days the main model was off by "
               f"{main_mae:.0f} API points on average ({direction}), while the persistence baseline was off by "
               f"{base_mae:.0f}. Possibly {reason}. For now, the persistence value "
               f"({forecast['forecasts'][BASE]:.0f}) is the better guide.")


with tabs[0]:
    live_label = "Live: latest Open-Meteo data"
    study_label = f"Study period: {first:%d %b} – {last:%d %b %Y}"
    source = st.radio("Data", [live_label, study_label], horizontal=True)

    # use the live data if they can be downloaded and are complete; otherwise the study data
    table = hourly
    forecast = None
    if source == live_label:
        try:
            live_table = get_live_table()
            forecast = predictor.forecast_next_24h(live_table)   # fails if the last 25 hours are incomplete
            table = live_table
            st.caption(f"Live data up to {table['time'].max():%a %d %b %Y %H:%M} (Malaysia time). The app "
                       "downloads new data when it is opened (at most once an hour).")
            now_myt = pd.Timestamp.now(tz="UTC").tz_localize(None) + pd.Timedelta(hours=8)
            if now_myt - table["time"].max() > pd.Timedelta(hours=3):
                st.warning("The latest complete data are more than 3 hours old.")
        except Exception as error:  # noqa: BLE001 - any download or data problem: use the study data
            st.warning(f"Could not use the latest data ({type(error).__name__}). Showing the study period instead.")
    if forecast is None:
        forecast = predictor.forecast_next_24h(table)
    check = predictor.daily_check(table)

    # what the air is like in the latest hour of the data
    now = table.iloc[-1]
    st.markdown(f"**Latest hour in the data: {now['time']:%a %d %b %H:%M}**")
    now_cols = st.columns(5)
    now_cols[0].metric("API", f"{now['api']:.0f}")
    now_cols[1].metric("Main pollutant", POLLUTANT_LABEL.get(now["dominant"], now["dominant"]))
    now_cols[2].metric("Temperature", f"{now['temp']:.0f} °C")
    now_cols[3].metric("Humidity", f"{now['rh']:.0f}%")
    now_cols[4].metric("Wind", f"{now['wind']:.0f} km/h")
    st.caption(
        "Current conditions from the latest hour of data (weather is shown as"
        " context and model input — the forecast below is for API only)."
    )

    show_forecast(forecast, "Highest API expected in the next 24 hours")
    recent_record_warning(check, forecast)       # right under the category card
    st.markdown("**All models for the same 24 hours**")
    forecast_table(forecast)

    # chart: the past 48 hours, then one line per model over the next 24 hours
    past_48h = table[table["time"] > forecast["issued_at"] - pd.Timedelta(hours=48)]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    category_bands(ax)
    ax.axvspan(forecast["window_start"], forecast["window_end"], color=STYLE["primary"], alpha=0.05, lw=0)
    ax.plot(past_48h["time"], past_48h["api"], color=STYLE["actual"], lw=2, label="Hourly API, past 48 h")
    for name, value in forecast["forecasts"].items():
        if name == MAIN:
            line_width, line_style = 2.4, "--"
        elif name == BASE:
            line_width, line_style = 1.8, ":"
        else:
            line_width, line_style = 1.8, "--"
        ax.hlines(value, forecast["window_start"], forecast["window_end"], colors=colours.get(name, STYLE["primary"]),
                  lw=line_width, linestyles=line_style, label=f"{name}: {value:.0f}")
    ax.axvline(forecast["issued_at"], color=STYLE["muted"], lw=1, ls=":")
    ax.set_xlim(past_48h["time"].min(), forecast["window_end"])
    ax.set_ylabel("API")
    ax.legend(frameon=False, loc="lower left", ncol=4, fontsize=9)
    ax.set_title("Past 48 hours and the forecasts of the highest API in the next 24 hours", loc="left")
    time_axis(ax)
    fig.tight_layout()
    show_fig(fig)

    # advice from the typical day in the study data (page 2), not from the forecast
    hourly_average = hourly.groupby("hour")["api"].mean()
    share_15_19, most_common_hour = peak_timing(daily)
    ozone_days = (daily["dominant_at_peak"] == "o3").mean() * 100
    st.write(f"**When to plan outdoor activities:** on an average day the API is lowest around "
             f"{hours_text(hourly_average.nsmallest(3).index)} and highest around "
             f"{hours_text(hourly_average.nlargest(3).index)}. Most daily peaks ({share_15_19:.0f}% of days) "
             f"come between 15:00 and 19:00, most often at {most_common_hour:02d}:00, and on {ozone_days:.0f}% "
             "of days ozone sets the peak. So plan outdoor exercise for the morning. This advice comes from the "
             "typical daily pattern in the study period, not from the forecast.")

    # forecasts made at 23:00 each evening compared with the next day's highest API
    st.subheader("Forecast vs what happened, day by day")
    if len(check) == 0:
        st.info("Not enough data yet to compare forecasts with what happened.")
    else:
        model_names = [column for column in check.columns if column not in ("date", "actual")]
        metric_cols = st.columns(len(model_names))
        for col, name in zip(metric_cols, model_names):
            col.metric(f"{name}: average error ({len(check)} days)",
                       f"{mean_absolute_error(check[name], check['actual']):.1f}")
        note = (f"Each forecast was made at 23:00 the evening before, from the data up to that hour only. Average "
                f"error = the average gap between the forecast and the day's actual highest API, over all "
                f"{len(check)} days in the chart. Forecasts are recomputed from the currently downloaded data, "
                "not saved at the time they were made.")
        if len(check) > 7:
            note += (" The yellow note near the top of the page (shown only when the main model is doing worse "
                     "than the baseline) uses the last 7 days only, so its numbers differ.")
        st.caption(note)

        fig, ax = plt.subplots(figsize=(11, 3.8))
        category_bands(ax)
        dates = pd.to_datetime(check["date"])
        ax.plot(dates, check["actual"], color=STYLE["actual"], lw=2.2, marker="o", ms=5, label="Actual highest API")
        for name in model_names:
            if name == BASE:
                line_style = ":"
            else:
                line_style = "-"
            ax.plot(dates, check[name], color=colours.get(name, STYLE["primary"]), lw=1.6, marker="o", ms=4,
                    ls=line_style, label=name)
        ax.set_ylabel("Highest API of the day")
        ax.legend(frameon=False, loc="lower left", ncol=4, fontsize=9)
        ax.set_title(f"Forecast made at 23:00 the evening before vs the day's highest API (last {len(check)} days)",
                     loc="left")
        time_axis(ax, hours=False)
        fig.tight_layout()
        show_fig(fig)

    # upload: the same forecast for a table supplied by the user
    with st.expander("Try it with your own data"):
        st.write(f"Upload an hourly table with the same columns as the sample file. It needs at least "
                 f"{MIN_HOURS} consecutive hours; the forecast covers the 24 hours after the last row. "
                 "You can download the sample, change some values (for example raise the ozone or the API "
                 "in the last hours) and upload it again to see how the forecast reacts.")
        if SAMPLE_INPUT_FILE.exists():
            st.download_button("Download the sample (last 48 hours of our data)", SAMPLE_INPUT_FILE.read_bytes(),
                               file_name=SAMPLE_INPUT_FILE.name, mime="text/csv")
        st.caption("Required columns: " + ", ".join(REQUIRED_COLUMNS))
        uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
        if uploaded_file is not None:
            user_table = None
            try:
                user_table = pd.read_csv(uploaded_file)
            except Exception as error:  # noqa: BLE001 - show any read error to the user
                st.error(f"Could not read the file: {error}")
            if user_table is not None:
                problems = check_input(user_table)
                if problems:
                    st.error("Cannot make a forecast from this file: " + "; ".join(problems) + ".")
                else:
                    try:
                        user_forecast = predictor.forecast_next_24h(user_table)
                        show_forecast(user_forecast, "Your data: highest API in the next 24 hours")
                        forecast_table(user_forecast)
                    except ValueError as error:
                        st.error(str(error))


# =============================================================================== page 2: air quality in the study period
with tabs[1]:
    page_message("PM2.5 sets the typical level. Ozone sets the peak.")

    # ---------- day by day
    st.subheader("Day by day")

    # headline cards, in the style of M4's slides
    n_unhealthy = int((daily["api_max"] > UNHEALTHY_FROM).sum())
    worst_date = daily["api_max"].idxmax()
    worst = daily.loc[worst_date]
    col1, col2 = st.columns(2)
    card("Health burden", f"{n_unhealthy} of {len(daily)} days",
         f"reached Unhealthy or above (highest API of the day above {UNHEALTHY_FROM})", tone="mid", where=col1)
    card("Worst day", f"API {worst['api_max']:.0f} on {worst_date:%a %d %b}",
         f"{worst['category']}, peak at {int(worst['peak_hour']):02d}:00, set by "
         f"{POLLUTANT_LABEL.get(worst['dominant_at_peak'], worst['dominant_at_peak'])}", where=col2)

    dot_colours = []
    for value in daily["api_max"]:
        dot_colours.append(category_of(value)[1])
    fig, ax = plt.subplots(figsize=(11, 4))
    category_bands(ax)
    ax.plot(daily.index, daily["api_mean"], color=LIGHT_LINE, lw=1.6, label="Daily mean")
    ax.plot(daily.index, daily["api_max"], color=STYLE["actual"], lw=1.4, label="Daily max")
    ax.scatter(daily.index, daily["api_max"], c=dot_colours, s=36, zorder=3, edgecolor="white", linewidth=1)
    for _upper, label, colour, _advice in CATEGORIES[:4]:      # legend entries for the dot colours
        ax.scatter([], [], color=colour, s=36, edgecolor="white", label=f"{label} day")
    ax.set_ylabel("API")
    ax.legend(frameon=False, loc="lower left", ncol=6, fontsize=9)
    ax.set_title("Daily maximum API (dots coloured by DOE category) and daily mean", loc="left")
    fig.autofmt_xdate()
    fig.tight_layout()
    show_fig(fig)

    counts = daily["category"].value_counts()
    cols = st.columns(4)
    for col, (_upper, label, _colour, _advice) in zip(cols, CATEGORIES[:4]):
        n = int(counts.get(label, 0))
        col.metric(f"{label} days", n)
        col.caption(f"{n / len(daily) * 100:.0f}% of the {len(daily)} days")

    # ---------- a typical day
    st.subheader("A typical day")
    by_hour = hourly.groupby("hour")["api"]
    profile = pd.DataFrame({"mean": by_hour.mean(), "p90": by_hour.quantile(0.9)})

    fig, ax = plt.subplots(figsize=(10, 3.6))
    category_bands(ax, x_text=23.7)
    ax.fill_between(profile.index, profile["mean"], profile["p90"], color=STYLE["primary"], alpha=0.15,
                    label="Mean to 90th percentile")
    ax.plot(profile.index, profile["mean"], color=STYLE["primary"], lw=2.4, marker="o", ms=4, label="Average")
    ax.set_xlim(-0.5, 27)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day (MYT)")
    ax.set_ylabel("API")
    ax.set_title("Average hourly API over all days", loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    show_fig(fig)

    # when is the air cleanest, and when does the daily peak come?
    cleanest_hours = profile["mean"].nsmallest(3).index
    riskiest_hours = profile["mean"].nlargest(3).index
    share_15_19, most_common_hour = peak_timing(daily)
    col1, col2, col3 = st.columns(3)
    card("Cleanest hours on average", hours_text(cleanest_hours), "lowest average API of the day",
         where=col1)
    card("Highest-risk hours on average", hours_text(riskiest_hours), "highest average API", tone="mid", where=col2)
    card("Peak timing", f"{share_15_19:.1f}% of peaks, 15:00–19:00",
         f"most often at {most_common_hour:02d}:00", where=col3)

    # ---------- which pollutant sets the API: PM2.5 most of the time, ozone at the daily peak
    st.subheader("Which pollutant sets the API?")
    pm25_hours = (hourly["dominant"] == "pm25").mean() * 100
    ozone_hours = (hourly["dominant"] == "o3").mean() * 100
    ozone_peak_days = int((daily["dominant_at_peak"] == "o3").sum())
    very_unhealthy_days = daily[daily["api_max"] > HIGH_API_THRESHOLD]
    ozone_very_unhealthy = int((very_unhealthy_days["dominant_at_peak"] == "o3").sum())
    col1, col2, col3 = st.columns(3)
    card("Typical level", f"{pm25_hours:.1f}% of hours",
         f"PM2.5 gives the highest sub-index (ozone in {ozone_hours:.1f}% of hours)", where=col1)
    card("Daily peak", f"{ozone_peak_days} of {len(daily)} days",
         f"ozone sets the daily peak ({ozone_peak_days / len(daily) * 100:.1f}% of days)", tone="mid", where=col2)
    card("Very Unhealthy days", f"{ozone_very_unhealthy} of {len(very_unhealthy_days)}",
         "Very Unhealthy days with ozone at the peak", tone="dark", where=col3)
    st.caption("The API of an hour is the highest of the pollutant sub-indices, so the pollutant with that "
               "sub-index 'sets' the API. Ozone forms in hot, sunny afternoons, which is why it sets most daily peaks.")


# =============================================================================== page 3: back-test
with tabs[2]:
    if test_pred is None:
        st.info("The back-test needs test_predictions.csv from the modelling team (data/model_results/).")
    else:
        baseline_name = None
        choices = []
        for name in model_columns(test_pred):
            if is_baseline(name):
                baseline_name = name
            else:
                choices.append(name)
        st.caption(f"Replay a forecast from the test period ({test_pred['time'].min():%d %b %H:%M} – "
                   f"{test_pred['time'].max():%d %b %Y %H:%M}). The models were trained on earlier hours only, "
                   "so these are genuine out-of-sample forecasts. The air-quality file was downloaded on "
                   "02 Nov 2026, so the values after that time are Open-Meteo forecasts, not observations.")

        default_index = 0
        if DEFAULT_MODEL in choices:
            default_index = choices.index(DEFAULT_MODEL)
        # choose the model, then the day, then the hour. The day slider has one step per day, so it stays on
        # the last day once it gets there; the hour slider then picks the hour within that day.
        times = test_pred["time"]
        day_of = times.dt.strftime("%a %d %b")              # for example "Wed 04 Nov"
        day_labels = list(dict.fromkeys(day_of))            # the test days, in time order
        worst_time = times[test_pred["actual"].idxmax()]    # start at the most polluted forecast hour
        col1, col2, col3 = st.columns([1, 2, 2])
        model = col1.selectbox("Model", choices, index=default_index)
        pick_day = col2.select_slider("Day", options=day_labels, value=f"{worst_time:%a %d %b}")
        hours_that_day = times[day_of == pick_day].dt.strftime("%H:%M").tolist()
        # start at the hour of the most polluted forecast (18:00), or at the first hour if that day has no 18:00
        default_hour = f"{worst_time:%H:%M}"
        if default_hour not in hours_that_day:
            default_hour = hours_that_day[0]
        pick_hour = col3.select_slider("Hour the forecast was made", options=hours_that_day, value=default_hour)

        row = test_pred[(day_of == pick_day) & (times.dt.strftime("%H:%M") == pick_hour)].iloc[0]
        made_at = row["time"]
        window_start = made_at + pd.Timedelta(hours=1)
        window_end = made_at + pd.Timedelta(hours=24)
        st.caption(f"Forecast made at {made_at:%a %d %b %H:%M}. It covers the next 24 hours: "
                   f"{window_start:%a %d %b %H:%M} – {window_end:%a %d %b %H:%M}.")
        actual = float(row["actual"])
        predicted = float(row[model])
        baseline_value = None
        if baseline_name is not None:
            baseline_value = float(row[baseline_name])

        metric_cols = st.columns(3)
        metric_cols[0].metric("Actual highest API, next 24 h", f"{actual:.0f}")
        metric_cols[0].caption(f"Category: {category_of(actual)[0]}")
        metric_cols[1].metric(f"{model} forecast", f"{predicted:.0f}")
        metric_cols[1].caption(f"{predicted - actual:+.0f} vs actual · category: {category_of(predicted)[0]}")
        if baseline_value is not None:
            metric_cols[2].metric("Persistence baseline", f"{baseline_value:.0f}")
            metric_cols[2].caption(f"{baseline_value - actual:+.0f} vs actual · "
                                   f"category: {category_of(baseline_value)[0]}")

        # chart: 24 hours before the forecast, the forecast line, and what happened in the next 24 hours
        before = hourly[(hourly["time"] > made_at - pd.Timedelta(hours=24)) & (hourly["time"] <= made_at)]
        after = hourly[(hourly["time"] > made_at) & (hourly["time"] <= made_at + pd.Timedelta(hours=24))]
        fig, ax = plt.subplots(figsize=(11, 3.8))
        category_bands(ax)
        ax.axvspan(window_start, window_end, color=STYLE["primary"], alpha=0.05, lw=0)
        ax.plot(before["time"], before["api"], color=LIGHT_LINE, lw=1.8, label="Hourly API before the forecast")
        ax.plot(after["time"], after["api"], color=STYLE["actual"], lw=2, marker="o", ms=3, label="What happened next")
        ax.hlines(predicted, window_start, window_end, colors=colours.get(model, STYLE["primary"]), lw=2.6,
                  linestyles="--", label=f"{model}: forecast highest API")
        if baseline_value is not None:
            ax.hlines(baseline_value, window_start, window_end, colors=BASELINE_COLOR, lw=2, linestyles=":",
                      label="Persistence baseline")
        peak = after.loc[after["api"].idxmax()]
        ax.annotate(f"actual peak {peak['api']:.0f} at {peak['time']:%H:%M}", (peak["time"], peak["api"]),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
        ax.axvline(made_at, color=STYLE["muted"], lw=1, ls=":")
        ax.set_ylabel("API")
        ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=9)
        ax.set_title(f"Forecast made at {made_at:%a %d %b %H:%M} vs the next 24 hours", loc="left")
        time_axis(ax)
        fig.tight_layout()
        show_fig(fig)

        # was a Very Unhealthy alert raised, and was it right?
        alert_raised = predicted > HIGH_API_THRESHOLD
        really_high = actual > HIGH_API_THRESHOLD
        if alert_raised and really_high:
            verdict = "correct alert"
        elif really_high:
            verdict = "missed"
        elif alert_raised:
            verdict = "false alert"
        else:
            verdict = "correctly no alert"
        actual_text = "yes" if really_high else "no"
        alert_text = "yes" if alert_raised else "no"
        st.write(f"Very Unhealthy (API > {HIGH_API_THRESHOLD}) in the next 24 h: actual **{actual_text}**, "
                 f"{model} alert **{alert_text}** → {verdict}.")


# =============================================================================== page 4: weather
def pearson(a, b):
    """Pearson correlation r of two columns (same index), ignoring rows where either is missing."""
    both_present = a.notna() & b.notna()
    return float(np.corrcoef(a[both_present], b[both_present])[0, 1])


with tabs[3]:
    page_message("Recent history is highly predictive. Weather acts mainly within the day.")
    st.caption(f"Hourly weather from the {WEATHER_SITE}, matched to the air-quality data hour by hour "
               "(Malaysia time).")
    col1, col2 = st.columns(2)
    weather_var = col1.selectbox("Weather variable", list(WEATHER_VARS), format_func=lambda key: WEATHER_VARS[key][0])
    outcome = col2.selectbox("Compare with", list(OUTCOMES), format_func=lambda key: OUTCOMES[key][0])
    weather_label, weather_unit, _daily_rule = WEATHER_VARS[weather_var]
    outcome_label, outcome_unit = OUTCOMES[outcome]
    weather_values = hourly[weather_var]
    outcome_values = hourly[outcome]

    # split the hours into groups: dry / wet for rain, otherwise five groups of equal size
    if (weather_values == 0).mean() > 0.4:
        groups = (weather_values > 0).astype(int)
        group_names = [f"No {weather_label.lower()}", f"{weather_label} > 0"]
        how = "dry and wet hours"
    else:
        groups = pd.qcut(weather_values, 5, labels=False, duplicates="drop")    # group number 0 ... 4
        if weather_values.max() - weather_values.min() < 30:
            decimals = 1
        else:
            decimals = 0
        lowest = weather_values.groupby(groups).min()
        highest = weather_values.groupby(groups).max()
        group_names = []
        for low, high in zip(lowest, highest):
            if round(low, decimals) == round(high, decimals):      # a group with one value, e.g. 100% cloud
                group_names.append(f"{low:.{decimals}f}")
            else:
                group_names.append(f"{low:.{decimals}f}–{high:.{decimals}f}")
        how = f"five equal-sized groups of hours, from the lowest to the highest {weather_label.lower()}"
    group_means = outcome_values.groupby(groups).mean()
    group_sizes = outcome_values.groupby(groups).size()

    tick_labels = []
    for name, size in zip(group_names, group_sizes.values):
        tick_labels.append(f"{name}\n({size} hours)")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(range(len(group_means)), group_means.values, color=STYLE["primary"], width=0.6)
    for i in range(len(group_means)):
        ax.text(i, group_means.values[i], f"{group_means.values[i]:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(group_means)), tick_labels)
    x_label = weather_label
    if len(group_names) > 2 and weather_unit:
        x_label = f"{weather_label} ({weather_unit})"
    ax.set_xlabel(x_label)
    y_label = f"Average {outcome_label}"
    if outcome_unit:
        y_label = f"Average {outcome_label} ({outcome_unit})"
    ax.set_ylabel(y_label)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Average {outcome_label} by {weather_label.lower()}", loc="left")
    fig.tight_layout()
    show_fig(fig)
    st.caption(f"Hours split into {how}. Correlation over all {int(weather_values.notna().sum()):,} hours: "
               f"r = {pearson(weather_values, outcome_values):+.2f} (Pearson). These are associations only: weather "
               "and pollution both follow the time of day (for example, afternoons are hotter and also have more "
               "ozone), so a pattern here does not prove that the weather causes it.")

    # all weather variables at once: hour by hour (three outcomes) and day by day (daily maximum API)
    st.subheader("Hour by hour vs day by day")
    rows = []
    for key, (label, _unit, rule) in WEATHER_VARS.items():
        row = {"Weather variable": label}
        for outcome_key, (name, _outcome_unit) in OUTCOMES.items():
            row[f"Hourly r with {name}"] = round(pearson(hourly[key], hourly[outcome_key]), 2)
        daily_values = hourly.groupby("date")[key].agg(rule)
        row["Daily r with the daily max API"] = round(pearson(daily_values, daily["api_max"]), 2)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    lag1 = hourly["api"].autocorr(lag=1)
    st.caption("r = Pearson correlation, from −1 to +1 (0 = no straight-line link). Hour by hour, ozone follows "
               "temperature and humidity closely: hot, sunny afternoons make ozone. From one day to the next, the "
               "daily weather is only weakly linked to the daily maximum API. So the weather acts mainly within "
               f"the day, and recent pollution history carries more of the signal: the API one hour apart has "
               f"r = {lag1:.2f}.")


# =============================================================================== page 5: model performance
METRIC_LABELS = {
    "MAE": "MAE (lower is better)",
    "RMSE": "RMSE (lower is better)",
    "R2": "R² (higher is better)",
}

with tabs[4]:
    page_message("Recent pollution and ozone history drive the forecast. High-API detection remains limited.")
    if comparison is None:
        st.info("Model results from the modelling team are not available yet.")
    else:
        if test_pred is not None:
            st.caption(f"Target: the highest API in the next 24 hours, forecast every hour. Test period: "
                       f"{test_pred['time'].min():%d %b %H:%M} – {test_pred['time'].max():%d %b %Y %H:%M} "
                       f"({len(test_pred)} hourly forecasts). Models were trained and tuned on earlier hours only.")

        # how the main model was chosen: cross-validation on the training period
        if selection is not None:
            st.subheader("How the main model was chosen")
            chosen = selection.loc[selection["CV_Rank"].idxmin(), "Model"]
            st.dataframe(pd.DataFrame({
                "Model": selection["Model"],
                "CV RMSE (training period)": selection["CV_RMSE"].round(1),
                "CV rank": selection["CV_Rank"],
                "Test MAE": selection["Test_MAE"].round(1),
                "Test RMSE": selection["Test_RMSE"].round(1),
                "Test R²": selection["Test_R2"].round(3),
            }).sort_values("CV rank"), hide_index=True, use_container_width=True)
            model_rows = comparison[[not is_baseline(name) for name in comparison["Model"]]]
            st.caption(f"The models were compared by 4-fold time-series cross-validation on the training period "
                       f"(each fold is later than the data it learns from, with a 24-hour gap). {chosen} had the "
                       f"lowest CV error, so it is the main model. The test period was kept for the final check "
                       f"only, not for choosing. On the test period the models are close: RMSE "
                       f"{model_rows['RMSE'].min():.1f}–{model_rows['RMSE'].max():.1f}.")

        st.subheader("Model comparison on the test period")
        metrics = [metric for metric in METRIC_LABELS if metric in comparison.columns]
        pick_metric = st.selectbox("Compare models by", metrics, format_func=lambda metric: METRIC_LABELS[metric])
        bar_colours = [colours.get(name, STYLE["primary"]) for name in comparison["Model"]]
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(comparison) + 1.2))
        ax.barh(comparison["Model"], comparison[pick_metric], color=bar_colours, height=0.6)
        for i, value in enumerate(comparison[pick_metric]):
            if pick_metric == "R2":
                ax.text(value, i, f" {value:.3f}", va="center", fontsize=9)
            else:
                ax.text(value, i, f" {value:.1f}", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(METRIC_LABELS[pick_metric])
        fig.tight_layout()
        show_fig(fig)
        st.caption("Grey = persistence baseline (highest API in the past 24 hours). "
                   "A model is useful only if it beats the baseline.")

        if test_pred is not None:
            st.subheader("Forecast vs actual over the test period")
            shown_models = model_columns(test_pred)
            default = []
            if DEFAULT_MODEL in shown_models:
                default.append(DEFAULT_MODEL)
            for name in shown_models:
                if is_baseline(name):
                    default.append(name)
            selected = st.multiselect("Show models", shown_models, default=default)
            fig, ax = plt.subplots(figsize=(11, 4))
            category_bands(ax)
            ax.plot(test_pred["time"], test_pred["actual"], color=STYLE["actual"], lw=2, label="Actual")
            for name in selected:
                if is_baseline(name):
                    line_width, line_style = 1.4, "--"
                else:
                    line_width, line_style = 1.8, "-"
                ax.plot(test_pred["time"], test_pred[name], color=colours.get(name, STYLE["primary"]),
                        lw=line_width, ls=line_style, label=name)
            ax.set_ylabel("Highest API in the next 24 h")
            ax.legend(frameon=False, loc="lower left", ncol=min(len(selected) + 1, 5))
            time_axis(ax, hours=False)
            fig.tight_layout()
            show_fig(fig)

        if high_api is not None:
            n_high = int(high_api["High_cases"].iloc[0])
            st.subheader(f"High-pollution check: forecasts where the next 24 h reached API > {HIGH_API_THRESHOLD}")

            # headline: the model that caught the most high-API hours (the baseline is reported separately)
            is_model = [not is_baseline(name) for name in high_api["Model"]]
            models_only = high_api[is_model]
            best = models_only.loc[models_only["High_cases_caught"].idxmax()]
            note = f"the best of the {len(models_only)} models; it raised {int(best['False_alerts'])} false alerts."
            baseline_rows = high_api[[not flag for flag in is_model]]
            if len(baseline_rows) > 0:
                baseline_row = baseline_rows.iloc[0]
                note += (f" The persistence baseline caught {int(baseline_row['High_cases_caught'])} but raised "
                         f"{int(baseline_row['False_alerts'])} false alerts.")
            card("High-API detection remains limited",
                 f"{best['Model']} caught {int(best['High_cases_caught'])} of {n_high} hours", note, tone="mid")

            # the same columns and names as M4's table
            overall_mae = dict(zip(comparison["Model"], comparison["MAE"]))
            overall_column = []
            for name in high_api["Model"]:
                overall_column.append(overall_mae.get(name))
            st.dataframe(pd.DataFrame({
                "Model": high_api["Model"],
                "Overall MAE": pd.Series(overall_column, dtype=float).round(2),
                "High-API MAE": high_api["MAE_when_actual_over_200"].round(2),
                f"Hits / {n_high}": high_api["High_cases_caught"],
                "False alerts": high_api["False_alerts"],
                "High-API mean error": high_api["Mean_error_when_actual_over_200"].round(1),
            }), hide_index=True, use_container_width=True)
            episode_text = ""
            if test_pred is not None:
                episodes = high_api_episodes(test_pred)
                periods = []
                for start, end in episodes:
                    periods.append(f"{start:%d %b %H:%M} – {end:%d %b %H:%M}")
                if len(episodes) == 1:
                    word = "episode"
                else:
                    word = "episodes"
                episode_text = (f" The {n_high} hours come from only {len(episodes)} pollution {word} "
                                f"({'; '.join(periods)}), so treat the counts as descriptive, not as "
                                "independent events.")
            st.caption(f"Hit = forecast above {HIGH_API_THRESHOLD} when the actual was above {HIGH_API_THRESHOLD}; "
                       f"false alert = forecast above {HIGH_API_THRESHOLD} when it was not. High-API MAE = mean "
                       f"absolute error on the {n_high} high-API hours; a negative high-API mean error means the "
                       f"model under-forecast those hours.{episode_text} A model that warns more often catches more "
                       "bad hours but also raises more false alarms.")

        if coefficients is not None:
            st.subheader("How the linear model (Ridge) reads the data")
            order = coefficients["coefficient"].abs().sort_values(ascending=False).index
            top = coefficients.loc[order].head(12).iloc[::-1]          # largest at the top of the chart
            names = [FEATURE_LABELS.get(feature, feature) for feature in top["feature"]]
            bar_colours = []
            for value in top["coefficient"]:
                if value > 0:
                    bar_colours.append(EFFECT_UP)
                else:
                    bar_colours.append(EFFECT_DOWN)
            fig, ax = plt.subplots(figsize=(9, 0.38 * len(top) + 1.3))
            ax.barh(names, top["coefficient"], color=bar_colours, height=0.6)
            ax.axvline(0, color=STYLE["edge"], lw=1)
            for i, value in enumerate(top["coefficient"]):
                if value > 0:
                    ax.text(value, i, f" {value:+.1f} ", va="center", fontsize=8, ha="left")
                else:
                    ax.text(value, i, f" {value:+.1f} ", va="center", fontsize=8, ha="right")
            limit = top["coefficient"].abs().max() * 1.25
            ax.set_xlim(-limit, limit)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Change in forecast (API points) for a typical (1 SD) rise in the feature")
            fig.tight_layout()
            show_fig(fig)
            top_four = []
            for feature in coefficients.loc[order].head(4)["feature"]:
                top_four.append(FEATURE_LABELS.get(feature, feature))
            st.caption(f"The four largest effects: {join_words(top_four)}. Red bars push the forecast up, blue bars "
                       "push it down (12 largest of 29 features). These are associations inside one linear model, "
                       "not causes. Many features move together (for example API now and API 1 h ago), so the model "
                       "shares their effect between them; read single bars with care.")

        if importance is not None:
            st.subheader("Which inputs the tree models use most")
            importance_columns = {}
            if "rf_importance" in importance.columns:
                importance_columns["Random Forest"] = "rf_importance"
            if "xgb_gain" in importance.columns:
                importance_columns["XGBoost"] = "xgb_gain"
            tree_model = st.selectbox("Tree model", list(importance_columns))
            column = importance_columns[tree_model]
            top = importance.sort_values(column, ascending=False).head(12).iloc[::-1]   # largest at the top
            share = top[column] / importance[column].sum() * 100
            names = [FEATURE_LABELS.get(feature, feature) for feature in top["feature"]]
            fig, ax = plt.subplots(figsize=(9, 0.38 * len(top) + 1.3))
            ax.barh(names, share, color=colours.get(tree_model, STYLE["primary"]), height=0.6)
            for i, value in enumerate(share):
                ax.text(value, i, f" {value:.0f}%", va="center", fontsize=8)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Share of total importance (%)")
            fig.tight_layout()
            show_fig(fig)
            st.caption("Both measures show how much each input reduced the error when the trees split on it "
                       "(Random Forest: impurity importance from ranger; XGBoost: gain). Both models rank the "
                       "current API and the highest ozone of the past 24 hours first; XGBoost leans on its top four "
                       "inputs (about 82% of the total), while the Random Forest spreads its importance over more "
                       "API history inputs. Importance shows what a model relies on, not cause and effect.")


# =============================================================================== page 6: health guide & data
def hits_text(name):
    """'19 of 76 high-API hours caught, 2 false alerts' for one model, or '' if the check file has no row for it."""
    if high_api is None:
        return ""
    rows = high_api[high_api["Model"] == name]
    if len(rows) == 0:
        return ""
    row = rows.iloc[0]
    return (f"{int(row['High_cases_caught'])} of {int(row['High_cases'])} high-API hours caught, "
            f"{int(row['False_alerts'])} false alerts")


with tabs[5]:
    st.subheader("DOE API categories and what to do")
    lower = 0
    for upper, label, colour, advice in CATEGORIES:
        if np.isfinite(upper):
            if lower == 0:
                api_range = f"0–{int(upper)}"
            else:
                api_range = f"{lower + 1}–{int(upper)}"
            status_box(f"{label} ({api_range})", colour, advice)
            lower = int(upper)
        else:
            status_box(f"{label} (> {lower})", colour, advice)

    st.subheader("About the data and the forecast")
    model_line = ""
    if comparison is not None:
        split_text = ""
        if test_pred is not None:
            split_text = (f" Chronological split: forecasts from {test_pred['time'].min():%d %b %Y} onward are held "
                          "out for testing, with a 24-hour gap after the training period.")
        model_line = f"\n- **Models evaluated:** {', '.join(comparison['Model'])}.{split_text}"
    st.markdown(f"""
- **Air quality:** Open-Meteo Air Quality API (CAMS model), grid cell {SITE_NAME}, hourly,
  {first:%d %b} – {last:%d %b %Y} (Malaysia time), {len(daily)} complete days, {len(hourly):,} hours. Licence CC BY 4.0.
- **Weather:** Open-Meteo hourly weather for the {WEATHER_SITE}, joined hour by hour.
- **API:** reconstructed with the DOE APIMS sub-index formulas from PM2.5, PM10, O₃, CO, NO₂ and SO₂.
  It is an *API-like index* from modelled concentrations and can differ from official station readings.
- **Forecast target:** the highest API in the next 24 hours, made every hour.{model_line}
- **Forecast models in the app:** Ridge regression is the main model (lowest cross-validation error).
  XGBoost is shown as the high-pollution alert model because, of the five models, it caught the most of the
  worst hours in the test period. This choice was made after seeing the test results, so it still needs
  checking on new data. Both use the same 29 inputs, computed from the last 25 hours. The
  persistence baseline is simply the highest API of the past 24 hours.
- **Live data:** the first page downloads the last {LIVE_PAST_DAYS} days from the same two Open-Meteo services
  (air quality and weather at {LIVE_LATITUDE:.2f}°N, {LIVE_LONGITUDE:.2f}°E) when the app is opened, at most once an
  hour, and rebuilds the API with the same formulas. The models are **not retrained**: they still use what they
  learned from {first:%b}–{last:%b %Y}, so a season with very different air (for example cleaner monsoon months)
  can make them less accurate. The day-by-day record on the first page shows this openly.
- **Not an official warning.** Always follow DOE / APIMS and Ministry of Health advisories.
""")

    # which model for which use (M4's conclusion), with the test-period numbers when they are available
    st.subheader("Model choice should follow the intended use")
    col1, col2 = st.columns(2)
    main_note = ("Lowest cross-validation error and steady forecasts: use it for the everyday outlook. "
                 "It rarely forecasts above 200, so it under-warns on the worst days.")
    if hits_text(MAIN):
        main_note += f" Test period: {hits_text(MAIN)}."
    alert_note = "Caught the most of the worst hours of the five models: use it as the warning signal."
    if hits_text(ALERT):
        alert_note += f" Test period: {hits_text(ALERT)}."
    card(f"General trend: {MAIN}", "", main_note, where=col1)
    card(f"Alerts: {ALERT}", "", alert_note, tone="mid", where=col2)

    # limitations (M4's three points), with the numbers of this data set
    st.subheader("Limitations")
    points = [f"The evidence covers {len(daily)} days of modelled data (CAMS air quality and weather from "
              "adjacent grid cells), not official DOE station readings."]
    if high_api is not None and test_pred is not None:
        n_high = int(high_api["High_cases"].iloc[0])
        periods = []
        for start, end in high_api_episodes(test_pred):
            periods.append(f"{start:%d %b %H:%M} – {end:%d %b %H:%M}")
        points.append(f"The {n_high} high-API test hours come from only {len(periods)} pollution events "
                      f"({'; '.join(periods)}), so the alert results rest on very few episodes.")
    points.append("The air-quality file was downloaded on 02 Nov 2026, so the values for the last days of the "
                  "study period are Open-Meteo forecasts.")
    points.append("Official readings and more pollution episodes are needed before the forecast could be used "
                  "operationally.")
    numbered = []
    for i, point in enumerate(points, start=1):
        numbered.append(f"{i}. {point}")
    card("", "", "<br>".join(numbered), tone="mid")
