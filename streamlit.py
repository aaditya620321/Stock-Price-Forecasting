import hashlib
import hmac
import secrets
import sqlite3

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import yfinance as yf
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, acf, pacf
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# PAGE SETUP
# ============================================================
st.set_page_config(
    page_title="Astra | Stock Market Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = "astra_users.db"

THEMES = {
    "Midnight": {
        "page": "#0B1020", "panel": "#151D2E", "text": "#F3F6FC",
        "muted": "#A5B1C5", "accent": "#7C9CFF", "green": "#32C99A",
        "red": "#FF7185", "grid": "#2A3850",
    },
    "Graphite": {
        "page": "#191B20", "panel": "#252A32", "text": "#F4F5F7",
        "muted": "#ADB5C2", "accent": "#A5B4FC", "green": "#45D2A2",
        "red": "#FF8292", "grid": "#3A424E",
    },
    "Light": {
        "page": "#F3F6FB", "panel": "#FFFFFF", "text": "#1B2638",
        "muted": "#65748B", "accent": "#496DE8", "green": "#139B75",
        "red": "#D94D66", "grid": "#DCE4EF",
    },
}


def apply_theme(theme):
    """Apply the selected color theme to the Streamlit page."""
    st.markdown(
        f"""
        <style>
        .stApp {{background:{theme['page']}; color:{theme['text']};}}

        /* Merge the app branding/theme picker into Streamlit's native toolbar row. */
        header[data-testid="stHeader"],
        [data-testid="stHeader"],
        .stAppHeader {{
            background:{theme['page']} !important;
            border-bottom:1px solid {theme['grid']} !important;
        }}
        [data-testid="stToolbar"] {{background:transparent !important;}}
        .st-key-astra_topbar {{
            position:fixed !important;
            top:0 !important;
            left:0 !important;
            width:100% !important;
            height:3.75rem !important;
            z-index:100000 !important;
            display:flex !important;
            align-items:center !important;
            padding:0 1.25rem !important;
            box-sizing:border-box !important;
            background:{theme['page']} !important;
            border-bottom:1px solid {theme['grid']} !important;
        }}
        .st-key-astra_topbar [data-testid="stHorizontalBlock"] {{
            align-items:center !important;
            gap:0.7rem !important;
        }}
        [data-testid="stSidebar"] {{background:{theme['panel']};}}
        [data-testid="stMetric"] {{
            background:{theme['panel']}; padding:16px;
            border:1px solid {theme['grid']}; border-radius:14px;
        }}
        [data-testid="stMetricLabel"] p {{color:{theme['muted']} !important;}}
        [data-testid="stMetricValue"] {{color:{theme['text']} !important;}}
        .hero {{
            background:linear-gradient(120deg,{theme['panel']},#263653);
            border:1px solid {theme['grid']}; border-radius:18px;
            padding:22px 26px; margin-bottom:18px;
        }}
        .hero small {{color:{theme['accent']}; letter-spacing:2px; font-weight:700;}}
        .hero h1 {{color:{theme['text']}; margin:6px 0;}}
        .hero p {{color:{theme['muted']}; margin:0;}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_topbar():
    """Render the compact ASTRA brand and theme picker at the top-left."""
    if "astra_theme" not in st.session_state:
        st.session_state.astra_theme = "Midnight"

    st.markdown(
        """
        <style>
        .astra-brand {
            display:flex; align-items:center; gap:9px;
            min-height:42px; padding:2px 0;
            color:#F3F6FC; font-size:20px; font-weight:800;
            letter-spacing:2px;
        }
        .astra-brand-mark {
            display:inline-flex; align-items:center; justify-content:center;
            width:29px; height:29px; border-radius:9px;
            color:#FFFFFF; font-size:17px; letter-spacing:0;
            background:linear-gradient(135deg,#7897FF,#5268D9);
            box-shadow:0 4px 14px rgba(82,104,217,.28);
        }
        div[data-testid="stPopover"] > button {
            min-height:34px; padding:4px 11px; border-radius:10px;
            border:1px solid rgba(145,160,190,.28);
            background:rgba(120,145,190,.10);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="astra_topbar"):
        brand_col, theme_col, spacer_col = st.columns(
            [0.16, 0.16, 0.68], vertical_alignment="center"
        )
        with brand_col:
            st.markdown(
                '<div class="astra-brand"><span class="astra-brand-mark">A</span> ASTRA</div>',
                unsafe_allow_html=True,
            )
        with theme_col:
            with st.popover(f"◐ {st.session_state.astra_theme}", help="Change appearance"):
                st.selectbox(
                    "Appearance",
                    list(THEMES.keys()),
                    key="astra_theme",
                    label_visibility="collapsed",
                )
    return THEMES[st.session_state.astra_theme]


def style_chart(fig, theme, height=360):
    """Give every Plotly graph consistent colors and readable dimensions."""
    fig.update_layout(
        height=height,
        paper_bgcolor=theme["panel"],
        plot_bgcolor=theme["panel"],
        font=dict(color=theme["text"]),
        margin=dict(l=45, r=25, t=45, b=40),
        legend=dict(orientation="h", y=1.12, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=theme["grid"], title=None)
    fig.update_yaxes(gridcolor=theme["grid"])
    return fig


# ============================================================
# USER LOGIN
# This is a local demonstration login. Use a secure identity
# provider before deploying the app for real users.
# ============================================================
def db_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def create_user_table():
    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL
            )
        """)


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)


def register_user(username, password):
    username = username.strip().lower()
    if not username or len(password) < 8:
        return False, "Enter a username and a password of at least 8 characters."
    salt = secrets.token_bytes(16)
    hashed = password_hash(password, salt)
    try:
        with db_connection() as conn:
            conn.execute(
                "INSERT INTO users (username, salt, password_hash) VALUES (?, ?, ?)",
                (username, salt, hashed),
            )
        return True, "Account created. Please sign in."
    except sqlite3.IntegrityError:
        return False, "That username already exists."


def login_user(username, password):
    with db_connection() as conn:
        row = conn.execute(
            "SELECT salt, password_hash FROM users WHERE username=?",
            (username.strip().lower(),),
        ).fetchone()
    if row is None:
        return False
    return hmac.compare_digest(password_hash(password, row[0]), row[1])


create_user_table()


# ============================================================
# STOCK DATA
# ============================================================
@st.cache_data(ttl=300, show_spinner=False)
def find_companies(search_text):
    """Find company ticker symbols using Yahoo Finance search."""
    try:
        search = yf.Search(search_text, max_results=8)
        found = []
        for item in (search.quotes or []):
            ticker = item.get("symbol")
            company = item.get("longname") or item.get("shortname") or ticker
            if ticker:
                found.append((f"{company} ({ticker})", ticker))
        return found
    except Exception:
        return []


@st.cache_data(ttl=300, show_spinner=False)
def get_stock_data(ticker, period):
    """Download historical daily stock data."""
    data = yf.download(
        ticker, period=period, interval="1d",
        auto_adjust=True, progress=False, threads=False
    )
    if data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna(subset=["Close"])


def get_monthly_close(data):
    """Create monthly average closing prices, matching the notebook workflow."""
    return data["Close"].resample("MS").mean().dropna()


# ============================================================
# MODEL ORDER SELECTION
# Candidate lags are identified from significant ACF/PACF
# values in the training data. AIC chooses between candidates.
# ============================================================
def significant_lags(values, plot_type):
    values = pd.Series(values).dropna()
    max_lags = min(18, max(1, len(values) // 2 - 1))
    if len(values) < 12:
        return [1]

    if plot_type == "ACF":
        correlations, intervals = acf(values, nlags=max_lags, alpha=0.05, fft=True)
    else:
        correlations, intervals = pacf(values, nlags=max_lags, alpha=0.05, method="ywm")

    lags = [
        lag for lag in range(1, len(correlations))
        if intervals[lag, 0] > 0 or intervals[lag, 1] < 0
    ]
    return lags[:5] if lags else [1]


def get_d_value(train):
    """Use the ADF test to decide whether one difference is needed."""
    p_value = adfuller(pd.Series(train).dropna())[1]
    return 0 if p_value <= 0.05 else 1


def select_model(train, model_name, exog_train=None):
    """Fit candidate orders and return the converged model with lowest AIC."""
    train = pd.Series(train).dropna()
    d = get_d_value(train)
    stationary = train.diff().dropna() if d else train
    p_values = sorted(set([0] + significant_lags(stationary, "PACF")))
    q_values = sorted(set([0] + significant_lags(stationary, "ACF")))
    fitted = []

    if model_name in ["AR", "MA", "ARMA"]:
        changes = train.diff().dropna()
        p_values = sorted(set([0] + significant_lags(changes, "PACF")))
        q_values = sorted(set([0] + significant_lags(changes, "ACF")))

        if model_name == "AR":
            for p in p_values:
                if p == 0:
                    continue
                try:
                    result = AutoReg(changes, lags=p, old_names=False).fit()
                    fitted.append((result.aic, (p,), result))
                except Exception:
                    pass

        elif model_name == "MA":
            for q in q_values:
                if q == 0:
                    continue
                try:
                    result = ARIMA(changes, order=(0, 0, q)).fit()
                    if result.mle_retvals.get("converged", True):
                        fitted.append((result.aic, (q,), result))
                except Exception:
                    pass

        else:
            for p in p_values:
                for q in q_values:
                    if p == 0 or q == 0:
                        continue
                    try:
                        result = ARIMA(changes, order=(p, 0, q)).fit()
                        if result.mle_retvals.get("converged", True):
                            fitted.append((result.aic, (p, q), result))
                    except Exception:
                        pass

    elif model_name in ["ARIMA", "ARIMAX"]:
        for p in p_values:
            for q in q_values:
                if p == 0 and q == 0:
                    continue
                try:
                    if model_name == "ARIMAX":
                        result = SARIMAX(
                            train, exog=exog_train, order=(p, d, q),
                            enforce_stationarity=False, enforce_invertibility=False
                        ).fit(disp=False)
                    else:
                        result = ARIMA(train, order=(p, d, q)).fit()
                    if result.mle_retvals.get("converged", True):
                        fitted.append((result.aic, (p, d, q), result))
                except Exception:
                    pass

    elif model_name == "SARIMA":
        # Monthly stock series: 12 months represent one seasonal cycle.
        seasonal_d = 1 if len(train) > 24 and adfuller(train.diff(12).dropna())[1] > 0.05 else 0
        seasonal_test = train.diff(12).dropna() if seasonal_d else train
        seasonal_p = 1 if len(significant_lags(seasonal_test, "PACF")) and 12 in significant_lags(seasonal_test, "PACF") else 0
        seasonal_q = 1 if 12 in significant_lags(seasonal_test, "ACF") else 0
        seasonal_options = [(seasonal_p, seasonal_d, seasonal_q, 12), (0, seasonal_d, 0, 12)]

        for p in p_values:
            for q in q_values:
                if p == 0 and q == 0:
                    continue
                for seasonal_order in seasonal_options:
                    try:
                        result = SARIMAX(
                            train, order=(p, d, q), seasonal_order=seasonal_order,
                            enforce_stationarity=False, enforce_invertibility=False
                        ).fit(disp=False)
                        if result.mle_retvals.get("converged", True):
                            fitted.append((result.aic, (p, d, q, *seasonal_order), result))
                    except Exception:
                        pass

    if not fitted:
        raise ValueError(f"No {model_name} candidate model converged for this ticker.")

    fitted.sort(key=lambda item: item[0])
    return fitted[0][2], fitted[0][1], fitted[0][0], len(fitted)


def forecast_model(model_name, order, train, steps, exog_train=None, exog_future=None):
    """Fit selected model on the supplied training series and forecast."""
    if model_name in ["AR", "MA", "ARMA"]:
        changes = train.diff().dropna()
        if model_name == "AR":
            fitted = AutoReg(changes, lags=order[0], old_names=False).fit()
        elif model_name == "MA":
            fitted = ARIMA(changes, order=(0, 0, order[0])).fit()
        else:
            fitted = ARIMA(changes, order=(order[0], 0, order[1])).fit()
        predicted_changes = fitted.forecast(steps=steps)
        return train.iloc[-1] + pd.Series(predicted_changes).cumsum()

    if model_name == "ARIMAX":
        p, d, q = order
        fitted = SARIMAX(
            train, exog=exog_train, order=(p, d, q),
            enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False)
        return fitted.forecast(steps=steps, exog=exog_future)

    if model_name == "ARIMA":
        p, d, q = order
        fitted = ARIMA(train, order=(p, d, q)).fit()
        return fitted.forecast(steps=steps)

    p, d, q, P, D, Q, s = order
    fitted = SARIMAX(
        train, order=(p, d, q), seasonal_order=(P, D, Q, s),
        enforce_stationarity=False, enforce_invertibility=False
    ).fit(disp=False)
    return fitted.forecast(steps=steps)


def calculate_metrics(actual, predicted):
    """Calculate common forecast error metrics."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    nonzero = actual != 0
    mape = np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100
    return mae, rmse, mape


# ============================================================
# LOGIN PAGE
# ============================================================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user" not in st.session_state:
    st.session_state.user = ""

if not st.session_state.logged_in:
    theme = render_topbar()
    apply_theme(theme)

    st.markdown("""
    <div class="hero">
      <small>ASTRA • MARKET INTELLIGENCE</small>
      <h1>Understand the market. Explore what comes next.</h1>
      <p>Search stocks, explore price movements and compare forecasting models.</p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Your stock market workspace")
        st.write("• Search companies by name or ticker")
        st.write("• Explore clean, interactive market charts")
        st.write("• Compare AR, MA, ARMA, ARIMA, SARIMA and ARIMAX")
        st.write("• Download forecasts and historical data")
    with right:
        login_tab, signup_tab = st.tabs(["Sign in", "Create account"])
        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submit = st.form_submit_button("Sign in", use_container_width=True)
            if submit:
                if login_user(username, password):
                    st.session_state.logged_in = True
                    st.session_state.user = username.strip().lower()
                    st.rerun()
                st.error("Incorrect username or password.")
        with signup_tab:
            with st.form("signup_form"):
                new_username = st.text_input("Choose username")
                new_password = st.text_input("Password (at least 8 characters)", type="password")
                confirm = st.text_input("Confirm password", type="password")
                create = st.form_submit_button("Create account", use_container_width=True)
            if create:
                if new_password != confirm:
                    st.error("Passwords do not match.")
                else:
                    ok, message = register_user(new_username, new_password)
                    (st.success if ok else st.error)(message)
    st.stop()


# ============================================================
# MAIN DASHBOARD
# ============================================================
theme = render_topbar()

with st.sidebar:
    st.divider()
    st.write(f"Signed in: **{st.session_state.user}**")
    if st.button("Sign out", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.user = ""
        st.rerun()
    st.caption("Data provider: Yahoo Finance")
    st.caption("Data refresh cache: 5 minutes")

apply_theme(theme)

st.markdown("""
<div class="hero">
  <small>MARKET OVERVIEW • FORECAST STUDIO</small>
  <h1>Market intelligence, made simple.</h1>
  <p>Search a company, understand its performance, and compare forecast models.</p>
</div>
""", unsafe_allow_html=True)

search_col, period_col = st.columns([3, 1])
with search_col:
    search_text = st.text_input(
        "Search company or ticker",
        value=st.session_state.get("last_search", "Apple"),
        placeholder="Search Apple, Microsoft, NVIDIA, Tesla..."
    )
with period_col:
    period = st.selectbox("Price history", ["1y", "2y", "5y", "10y", "max"], index=2)

matches = find_companies(search_text.strip()) if search_text.strip() else []
options = {label: ticker for label, ticker in matches}
if search_text.strip():
    direct_ticker = search_text.strip().upper().replace(" ", "")
    if direct_ticker and direct_ticker not in options.values() and len(direct_ticker) <= 12:
        options[f"Use ticker directly: {direct_ticker}"] = direct_ticker

if not options:
    st.warning("No company found. Try a company name or ticker such as AAPL.")
    st.stop()

selected_label = st.selectbox("Choose company", list(options.keys()))
ticker = options[selected_label]
st.session_state.last_search = search_text

with st.spinner(f"Loading {ticker} market data..."):
    stock = get_stock_data(ticker, period)

if stock.empty or len(stock) < 2:
    st.error("No usable stock data found for this ticker.")
    st.stop()

close = stock["Close"].dropna()
latest = float(close.iloc[-1])
previous = float(close.iloc[-2])
daily_change = latest - previous
daily_change_pct = daily_change / previous * 100 if previous else 0

st.subheader(f"{selected_label}")
st.caption(f"Latest available trading date: {stock.index[-1].date()}")

# KPI cards in one row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Latest close", f"${latest:,.2f}", f"{daily_change_pct:+.2f}%")
k2.metric("Day high", f"${float(stock['High'].iloc[-1]):,.2f}")
k3.metric("Day low", f"${float(stock['Low'].iloc[-1]):,.2f}")
k4.metric("Trading volume", f"{int(stock['Volume'].iloc[-1]):,}")

overview_tab, forecast_tab, data_tab = st.tabs(
    ["◈ Overview", "✦ Model comparison & forecast", "▤ Market data"]
)

# ============================================================
# OVERVIEW: ONE FULL-WIDTH GRAPH PER ROW
# ============================================================
with overview_tab:
    st.subheader("Stock price history")
    graph_style = st.radio(
        "Price chart", ["Line", "Candlestick", "Area"],
        horizontal=True, label_visibility="collapsed"
    )

    price_fig = go.Figure()
    if graph_style == "Candlestick":
        price_fig.add_trace(go.Candlestick(
            x=stock.index, open=stock["Open"], high=stock["High"],
            low=stock["Low"], close=stock["Close"], name="Stock price",
            increasing_line_color=theme["green"],
            decreasing_line_color=theme["red"],
        ))
    elif graph_style == "Area":
        price_fig.add_trace(go.Scatter(
            x=close.index, y=close.values, mode="lines", name="Close price",
            line=dict(color=theme["accent"], width=2),
            fill="tozeroy", fillcolor="rgba(124,156,255,0.16)"
        ))
    else:
        price_fig.add_trace(go.Scatter(
            x=close.index, y=close.values, mode="lines", name="Close price",
            line=dict(color=theme["accent"], width=2.5)
        ))
    price_fig.update_layout(yaxis_title="Price (USD)")
    st.plotly_chart(style_chart(price_fig, theme, 420), use_container_width=True)

    st.subheader("Daily trading volume")
    volume_fig = go.Figure()
    volume_colors = [
        theme["green"] if close.iloc[i] >= close.iloc[i - 1] else theme["red"]
        for i in range(1, len(close))
    ]
    volume_fig.add_trace(go.Bar(
        x=stock.index[1:], y=stock["Volume"].iloc[1:],
        marker_color=volume_colors, name="Volume"
    ))
    volume_fig.update_layout(yaxis_title="Shares traded")
    st.plotly_chart(style_chart(volume_fig, theme, 330), use_container_width=True)

    st.subheader("Daily price returns")
    daily_returns = close.pct_change().dropna() * 100
    returns_fig = go.Figure()
    returns_fig.add_trace(go.Scatter(
        x=daily_returns.index, y=daily_returns.values, mode="lines",
        name="Daily return",
        line=dict(color=theme["accent"], width=1.5),
    ))
    returns_fig.add_hline(y=0, line_dash="dash", line_color=theme["muted"])
    returns_fig.update_layout(yaxis_title="Daily return (%)")
    st.plotly_chart(style_chart(returns_fig, theme, 300), use_container_width=True)

    st.subheader("Daily return distribution")
    hist_fig = px.histogram(
        daily_returns.rename("Daily return (%)"),
        nbins=35,
        labels={"value": "Daily return (%)", "count": "Number of days"},
    )
    hist_fig.update_traces(marker_color=theme["accent"], opacity=0.85)
    hist_fig.update_layout(yaxis_title="Number of days", xaxis_title="Daily return (%)")
    st.plotly_chart(style_chart(hist_fig, theme, 300), use_container_width=True)


# ============================================================
# MODEL COMPARISON AND FORECAST
# ============================================================
with forecast_tab:
    st.subheader("Compare forecasting models")
    st.caption(
        "All models are evaluated on the same chronological holdout period. "
        "Lower MAE and RMSE indicate smaller forecast errors."
    )

    monthly = get_monthly_close(stock)
    if len(monthly) < 36:
        st.warning("Choose at least 5 years of data for a more meaningful monthly model comparison.")
    else:
        control1, control2 = st.columns(2)
        with control1:
            horizon = st.selectbox("Forecast horizon (months)", [3, 6, 12], index=2)
        with control2:
            train_fraction = st.selectbox(
                "Training portion", [0.75, 0.80, 0.85],
                index=1, format_func=lambda value: f"{int(value * 100)}% training"
            )

        run_comparison = st.button(
            "Run all models & compare results", type="primary",
            use_container_width=True
        )

        if run_comparison:
            split = int(len(monthly) * train_fraction)
            train = monthly.iloc[:split]
            test = monthly.iloc[split:]
            if len(test) < 3:
                st.error("The test period is too short. Select a smaller training portion.")
            else:
                # Monthly external variables used by ARIMAX.
                exog = pd.DataFrame({
                    "Volume": stock["Volume"].resample("MS").mean(),
                    "Range": (stock["High"] - stock["Low"]).resample("MS").mean(),
                }).reindex(monthly.index).ffill().bfill()

                model_names = ["AR", "MA", "ARMA", "ARIMA", "SARIMA", "ARIMAX"]
                comparison_rows = []
                forecast_results = {}
                progress = st.progress(0)

                for index, model_name in enumerate(model_names):
                    try:
                        exog_train = exog.iloc[:split] if model_name == "ARIMAX" else None
                        selected_fit, selected_order, selected_aic, candidates = select_model(
                            train, model_name, exog_train
                        )

                        future_exog_test = None
                        if model_name == "ARIMAX":
                            # Hold the last observed exogenous values constant for test prediction.
                            future_exog_test = pd.DataFrame(
                                np.tile(exog_train.iloc[-1].values, (len(test), 1)),
                                columns=exog.columns, index=test.index
                            )

                        test_prediction = forecast_model(
                            model_name, selected_order, train, len(test),
                            exog_train=exog_train, exog_future=future_exog_test
                        )
                        test_prediction = pd.Series(
                            np.asarray(test_prediction), index=test.index
                        )
                        mae, rmse, mape = calculate_metrics(test, test_prediction)

                        comparison_rows.append({
                            "Model": model_name,
                            "Selected order": str(selected_order),
                            "AIC": selected_aic,
                            "MAE": mae,
                            "RMSE": rmse,
                            "MAPE (%)": mape,
                            "Candidates compared": candidates,
                        })
                        forecast_results[model_name] = {
                            "actual": test,
                            "predicted": test_prediction,
                            "order": selected_order,
                            "aic": selected_aic,
                        }
                    except Exception as error:
                        comparison_rows.append({
                            "Model": model_name,
                            "Selected order": "Not available",
                            "AIC": np.nan, "MAE": np.nan,
                            "RMSE": np.nan, "MAPE (%)": np.nan,
                            "Candidates compared": 0,
                        })
                    progress.progress((index + 1) / len(model_names))

                comparison = pd.DataFrame(comparison_rows).dropna(subset=["RMSE"])
                if comparison.empty:
                    st.error("None of the models completed successfully. Try a longer history period.")
                else:
                    comparison = comparison.sort_values("RMSE").reset_index(drop=True)
                    best_model = comparison.iloc[0]["Model"]
                    st.success(f"Best model on this test period: {best_model} (lowest RMSE)")

                    # Store results so the user can switch the displayed model without rerunning.
                    st.session_state["model_comparison"] = comparison
                    st.session_state["forecast_results"] = forecast_results
                    st.session_state["best_model"] = best_model
                    st.session_state["monthly_series"] = monthly
                    st.session_state["forecast_horizon"] = horizon
                    st.session_state["train_fraction"] = train_fraction

        if "model_comparison" in st.session_state:
            comparison = st.session_state["model_comparison"]
            results = st.session_state["forecast_results"]

            st.markdown("#### Model performance")
            display_table = comparison[
                ["Model", "Selected order", "AIC", "MAE", "RMSE", "MAPE (%)", "Candidates compared"]
            ].copy()
            st.dataframe(
                display_table.style.format({
                    "AIC": "{:.2f}", "MAE": "{:.2f}",
                    "RMSE": "{:.2f}", "MAPE (%)": "{:.2f}%"
                }),
                use_container_width=True, hide_index=True
            )

            st.markdown("#### Error comparison")
            metric_choice = st.selectbox("Compare metric", ["RMSE", "MAE", "MAPE (%)"])
            metric_fig = px.bar(
                comparison.sort_values(metric_choice),
                x="Model", y=metric_choice,
                text_auto=".2f",
            )
            metric_fig.update_traces(marker_color=theme["accent"])
            st.plotly_chart(style_chart(metric_fig, theme, 330), use_container_width=True)

            st.markdown("#### Actual vs predicted prices")
            available_models = list(results.keys())
            selected_for_plot = st.selectbox(
                "Choose model to inspect",
                available_models,
                index=available_models.index(st.session_state["best_model"])
                if st.session_state["best_model"] in available_models else 0,
            )
            chosen_result = results[selected_for_plot]
            actual_pred_fig = go.Figure()
            actual_pred_fig.add_trace(go.Scatter(
                x=chosen_result["actual"].index,
                y=chosen_result["actual"].values,
                name="Actual price", mode="lines",
                line=dict(color=theme["text"], width=2)
            ))
            actual_pred_fig.add_trace(go.Scatter(
                x=chosen_result["predicted"].index,
                y=chosen_result["predicted"].values,
                name="Predicted price", mode="lines",
                line=dict(color=theme["accent"], width=2.5, dash="dash")
            ))
            actual_pred_fig.update_layout(yaxis_title="Monthly average close (USD)")
            st.plotly_chart(style_chart(actual_pred_fig, theme, 380), use_container_width=True)

            st.markdown("#### Future forecast")
            st.caption(
                "The future forecast is fitted using the selected model configuration "
                "on the full available monthly history."
            )
            if st.button("Generate future forecast", use_container_width=True):
                with st.spinner("Generating future forecast..."):
                    try:
                        full_series = st.session_state["monthly_series"]
                        best_row = comparison.loc[
                            comparison["Model"] == selected_for_plot
                        ].iloc[0]
                        chosen_order = results[selected_for_plot]["order"]
                        full_exog = pd.DataFrame({
                            "Volume": stock["Volume"].resample("MS").mean(),
                            "Range": (stock["High"] - stock["Low"]).resample("MS").mean(),
                        }).reindex(full_series.index).ffill().bfill()

                        future_dates = pd.date_range(
                            full_series.index[-1] + pd.DateOffset(months=1),
                            periods=st.session_state["forecast_horizon"],
                            freq="MS"
                        )
                        future_exog = None
                        if selected_for_plot == "ARIMAX":
                            future_exog = pd.DataFrame(
                                np.tile(full_exog.iloc[-1].values, (len(future_dates), 1)),
                                columns=full_exog.columns, index=future_dates
                            )

                        future_values = forecast_model(
                            selected_for_plot, chosen_order, full_series,
                            len(future_dates), exog_train=full_exog if selected_for_plot == "ARIMAX" else None,
                            exog_future=future_exog
                        )
                        future_values = pd.Series(np.asarray(future_values), index=future_dates)

                        future_fig = go.Figure()
                        future_fig.add_trace(go.Scatter(
                            x=full_series.index, y=full_series.values,
                            mode="lines", name="Historical monthly close",
                            line=dict(color=theme["muted"], width=2)
                        ))
                        future_fig.add_trace(go.Scatter(
                            x=future_values.index, y=future_values.values,
                            mode="lines+markers", name="Forecast",
                            line=dict(color=theme["accent"], width=3, dash="dash")
                        ))
                        future_fig.add_vline(
                            x=full_series.index[-1], line_dash="dot",
                            line_color=theme["muted"]
                        )
                        future_fig.update_layout(yaxis_title="Monthly average close (USD)")
                        st.plotly_chart(style_chart(future_fig, theme, 400), use_container_width=True)

                        future_table = pd.DataFrame({
                            "Forecast month": future_values.index.strftime("%b %Y"),
                            "Predicted price (USD)": future_values.values,
                        })
                        st.dataframe(
                            future_table.style.format({"Predicted price (USD)": "${:,.2f}"}),
                            use_container_width=True, hide_index=True
                        )
                        st.download_button(
                            "Download forecast CSV",
                            future_table.to_csv(index=False).encode("utf-8"),
                            file_name=f"{ticker}_{selected_for_plot}_forecast.csv",
                            mime="text/csv",
                        )
                    except Exception as error:
                        st.error(f"Future forecast could not be generated: {error}")

# ============================================================
# RAW DATA
# ============================================================
with data_tab:
    st.subheader("Historical stock data")
    st.dataframe(stock.sort_index(ascending=False), use_container_width=True, height=430)
    st.download_button(
        "Download historical data CSV",
        stock.to_csv().encode("utf-8"),
        file_name=f"{ticker}_historical_data.csv",
        mime="text/csv",
    )

st.caption(
    "Educational market analysis only. Data availability and delays depend on Yahoo Finance. "
    "Forecasts are estimates, not guarantees or investment recommendations."
)
