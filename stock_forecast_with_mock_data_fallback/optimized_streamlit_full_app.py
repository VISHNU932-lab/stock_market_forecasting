
# --- Mock data fallback for yfinance ---
import datetime

def get_stock_data_with_fallback(ticker, start, end):
    try:
        import yfinance as yf
        data = yf.download(ticker, start=start, end=end)
        if data is not None and not data.empty:
            return data
        else:
            raise ValueError("Empty data from yfinance")
    except Exception as e:
        import pandas as pd
        import numpy as np
        dates = pd.date_range(start=start, end=end, freq='B')
        mock_prices = np.linspace(100, 200, len(dates)) + np.random.randn(len(dates))*5
        df = pd.DataFrame({'Date': dates, 'Close': mock_prices})
        df.set_index('Date', inplace=True)
        return df


import streamlit as st

# --- Theme Switcher with session memory ---
if "theme" not in st.session_state:
    st.session_state["theme"] = "Light"

theme_choice = st.sidebar.radio("Select Theme", ["Light", "Dark"], index=0 if st.session_state["theme"] == "Light" else 1)

# Update session state when changed
if theme_choice != st.session_state["theme"]:
    st.session_state["theme"] = theme_choice

# CSS injection for light/dark themes
light_css = '''
<style>
body { background-color: white; color: black; }
.sidebar .sidebar-content { background-color: #F0F2F6; }
</style>
'''

dark_css = '''
<style>
body { background-color: #0E1117; color: white; }
.sidebar .sidebar-content { background-color: #262730; }
</style>
'''

# Apply selected theme
st.markdown(light_css if st.session_state["theme"] == "Light" else dark_css, unsafe_allow_html=True)


import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import mean_squared_error
import math

st.set_page_config(page_title="Stock Forecasting (ARIMA/SARIMA/Prophet/LSTM)", layout="wide")
st.title("📈 Stock Market Forecasting Dashboard (ARIMA, SARIMA, Prophet, LSTM)")

# Sidebar inputs
ticker = st.sidebar.text_input("Ticker (e.g. AAPL)", value="AAPL")
start_date = st.sidebar.date_input("Start date", pd.to_datetime("2018-01-01"))
end_date = st.sidebar.date_input("End date", pd.to_datetime("today"))
forecast_days = st.sidebar.slider("Forecast days (for Prophet and LSTM future)", 30, 365, 90)
models = st.sidebar.multiselect("Models to run", ["ARIMA","SARIMA","Prophet","LSTM"], default=["Prophet","LSTM"])

@st.cache_data
def load_data(ticker, start_date, end_date):
    df = get_stock_data_with_fallback(ticker, start=start_date, end=end_date)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df[['Open','High','Low','Close','Volume']]
    df.index = pd.to_datetime(df.index)
    df.dropna(inplace=True)
    return df

data = load_data(ticker, start_date, end_date)
if data.empty:
    st.error("No data found for this ticker and date range. Try another ticker or dates.")
    st.stop()

st.subheader(f"{ticker} - Closing Price (last 5 rows)")
st.write(data['Close'].tail())

# Plot historical close
fig = go.Figure()
fig.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Close'))
fig.update_layout(title=f"{ticker} Closing Price", xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig, use_container_width=True)

# Train/test split
series = data['Close']
train_size = int(len(series)*0.8)
train, test = series.iloc[:train_size], series.iloc[train_size:]

results = {}
predictions = {}

# ARIMA
if "ARIMA" in models:
    st.info("Running ARIMA...")
    try:
        arima_model = ARIMA(train, order=(5,1,0))
        arima_fit = arima_model.fit()
        pred_arima = arima_fit.forecast(steps=len(test))
        predictions['ARIMA'] = pd.Series(pred_arima.values, index=test.index)
        results['ARIMA'] = math.sqrt(mean_squared_error(test, pred_arima))
    except Exception as e:
        st.error(f"ARIMA error: {e}")

# SARIMA
if "SARIMA" in models:
    st.info("Running SARIMA...")
    try:
        sarima_model = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12))
        sarima_fit = sarima_model.fit(disp=False)
        pred_sarima = sarima_fit.forecast(steps=len(test))
        predictions['SARIMA'] = pd.Series(pred_sarima.values, index=test.index)
        results['SARIMA'] = math.sqrt(mean_squared_error(test, pred_sarima))
    except Exception as e:
        st.error(f"SARIMA error: {e}")

# Prophet
@st.cache_resource
def run_prophet(df, periods):
    dfp = df.reset_index()[['Date','Close']].rename(columns={'Date':'ds','Close':'y'})
    m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
    m.fit(dfp)
    future = m.make_future_dataframe(periods=periods)
    forecast = m.predict(future)
    return m, forecast

if "Prophet" in models:
    st.info("Running Prophet...")
    try:
        prophet_model, forecast = run_prophet(data, len(test)+forecast_days)
        # get test period predictions
        pred_prophet_test = forecast.set_index('ds').loc[test.index]['yhat']
        predictions['Prophet'] = pd.Series(pred_prophet_test.values, index=test.index)
        results['Prophet'] = math.sqrt(mean_squared_error(test, pred_prophet_test))
    except Exception as e:
        st.error(f"Prophet error: {e}")

# LSTM
@st.cache_resource
def run_lstm(series, seq_len=60, epochs=3):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.values.reshape(-1,1))
    X, y = [], []
    for i in range(seq_len, len(scaled)):
        X.append(scaled[i-seq_len:i,0])
        y.append(scaled[i,0])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X_train.shape[1],1)),
        LSTM(50),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=0)
    pred_scaled = model.predict(X_test)
    pred = scaler.inverse_transform(pred_scaled)
    # align to test index (last len(pred) points)
    test_index = series.index[-len(pred):]
    return pd.Series(pred.flatten(), index=test_index), model

if "LSTM" in models:
    st.info("Running LSTM... (this may take a little while)")
    try:
        pred_lstm_series, lstm_model = run_lstm(series, seq_len=60, epochs=3)
        # align with test: create series of same length as test, filled NaN except last part
        aligned = pd.Series(index=test.index, dtype=float)
        aligned.loc[pred_lstm_series.index] = pred_lstm_series.values
        predictions['LSTM'] = aligned
        # compute RMSE only on overlapping period
        common_idx = predictions['LSTM'].dropna().index
        if len(common_idx)>0:
            results['LSTM'] = math.sqrt(mean_squared_error(series.loc[common_idx], predictions['LSTM'].loc[common_idx]))
        else:
            results['LSTM'] = None
    except Exception as e:
        st.error(f"LSTM error: {e}")

# Show RMSEs
if results:
    st.subheader("Model Performance (RMSE)")
    for k,v in results.items():
        st.write(f"{k}: {v:.4f}" if v is not None else f"{k}: N/A")

# Plot predictions vs actual
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=test.index, y=test, name='Actual', line=dict(color='black', width=2)))
for name, series_pred in predictions.items():
    fig2.add_trace(go.Scatter(x=series_pred.index, y=series_pred.values, name=name))
fig2.update_layout(title="Actual vs Predictions (Test Period)", xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig2, use_container_width=True)

# Combine into dataframe for download
download_df = pd.DataFrame({'Date': np.array(test.index).ravel(), 'Actual': np.array(test.values).ravel()})
for name, series_pred in predictions.items():
    # reindex to test index and fill NaN where missing
    download_df[name] = pd.Series(series_pred.values, index=series_pred.index).reindex(test.index).values

csv = download_df.to_csv(index=False).encode('utf-8')
st.download_button("📥 Download Test-period Forecasts CSV", csv, file_name=f"{ticker}_test_forecasts.csv", mime='text/csv')

# Prophet full forecast download (if available)
if 'Prophet' in models and 'forecast' in locals():
    full_prophet = forecast[['ds','yhat','yhat_lower','yhat_upper']]
    csv2 = full_prophet.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Full Prophet Forecast (future)", csv2, file_name=f"{ticker}_prophet_full_forecast.csv", mime='text/csv')

st.info("Done. You can adjust models or date range and re-run.")