import streamlit as st
import yfinance as yf
import pandas as pd
import ta
import joblib
from transformers import pipeline
import plotly.graph_objects as go



st.set_page_config(
    page_title="Stock Prediction Dashboard",
    page_icon="📈",
    layout="wide"
)
classifier = pipeline(
    "text-classification",
    model="ProsusAI/finbert"
)

st.markdown(
    "<h1 style='font-size:42px;'>📈 Stock Prediction Dashboard</h1>",
    unsafe_allow_html=True
)




# Load model and features
model = joblib.load("stock_model.pkl")
features = [
    "MA_10",
    "MA_50",
    "Return",
    "Volatility",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "Upper_Band",
    "Lower_Band"
]

# Download latest stock data
st.sidebar.header("Settings")

ticker = st.sidebar.selectbox(
    "Select Stock",
    ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA"]
)
stocks = st.sidebar.multiselect(
    "Compare Stocks",
    ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA"],
    default=[ticker]
)

df = yf.download(
    ticker,
    start="2024-01-01",
    auto_adjust=True
)

# Fix MultiIndex if present
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Feature Engineering
df["MA_10"] = df["Close"].rolling(10).mean()
df["MA_50"] = df["Close"].rolling(50).mean()
df["MA_200"] = df["Close"].rolling(200).mean()

df["Return"] = df["Close"].pct_change()
df["Volatility"] = df["Return"].rolling(10).std()

close = df["Close"].squeeze()

df["RSI_14"] = ta.momentum.RSIIndicator(
    close=close,
    window=14
).rsi()

macd = ta.trend.MACD(close=close)

df["MACD"] = macd.macd()
df["MACD_Signal"] = macd.macd_signal()

bb = ta.volatility.BollingerBands(
    close=close,
    window=20
)

df["Upper_Band"] = bb.bollinger_hband()
df["Lower_Band"] = bb.bollinger_lband()

df["Volume_Change"] = df["Volume"].pct_change()

df["High_Low_Spread"] = (
    df["High"] - df["Low"]
) / df["Close"]

df.dropna(inplace=True)

# Latest features
latest = df[features].tail(1)

if st.sidebar.button("🔄 Refresh Data"):
    st.rerun()

# Prediction
prediction = model.predict(latest)[0]
confidence = model.predict_proba(latest).max()

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

st.subheader("📰 Market Sentiment")

result = classifier(
    f"{ticker} stock market outlook"
)

st.write(result)

investment = st.number_input(
    "Investment Amount ($)",
    value=10000
)

# Confidence
if hasattr(model, "predict_proba"):
    confidence = model.predict_proba(latest).max()
else:
    confidence = None

# Display
current_price = float(df["Close"].iloc[-1])

tab1, tab2, tab3, tab4 = st.tabs(
    ["Dashboard", "Prediction", "Backtest", "Portfolio"]
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Accuracy", "53.4%")

with col2:
    st.metric("Price", f"${current_price:.2f}")

with col3:
    st.metric("Confidence", f"{confidence:.2%}")

with col4:
    st.metric("Investment", f"${investment:,.0f}")


st.metric(
    "Current Price",
    f"${current_price:.2f}"
)
left, right = st.columns([2, 1])
with left:
    st.subheader(f"{ticker} Price Chart")
    st.line_chart(df["Close"])
with right:

    if prediction == 1:
        st.success("📈 UP Tomorrow")
    else:
        st.error("📉 DOWN Tomorrow")

    if prediction == 1 and confidence > 0.60:
        st.success("🟢 BUY")
    elif prediction == 0 and confidence > 0.60:
        st.error("🔴 SELL")
    else:
        st.warning("🟡 HOLD")
if prediction == 1:
    st.success("📈 Prediction: UP Tomorrow")
else:
    st.error("📉 Prediction: DOWN Tomorrow")

if confidence is not None:
    st.metric(
        "Confidence",
        f"{confidence:.2%}"
    )


shares = investment / current_price

portfolio_value = shares * current_price

st.metric(
    "Portfolio Value",
    f"${portfolio_value:,.2f}"
)





confidence_gauge = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        title={"text": "Model Confidence"},
        gauge={
            "axis": {"range": [0, 100]}
        }
    )
)

st.plotly_chart(
    confidence_gauge,
    use_container_width=True,
    key="confidence_gauge"
)

candlestick_fig = go.Figure(
    data=[
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"]
        )
    ]
)

st.plotly_chart(
    candlestick_fig,
    use_container_width=True,
    key="candlestick_chart"
)

candlestick_fig.update_layout(
    title=f"{ticker} Candlestick Chart",
    height=600,
    xaxis_rangeslider_visible=False
)

with tab1:

    st.subheader(f"{ticker} Price")

    st.plotly_chart(
        candlestick_fig,
        use_container_width=True
    )
with tab2:

    if prediction == 1:
        st.success("📈 UP Tomorrow")
    else:
        st.error("📉 DOWN Tomorrow")

    if prediction == 1 and confidence > 0.60:
        st.success("🟢 BUY Signal")
    elif prediction == 0 and confidence > 0.60:
        st.error("🔴 SELL Signal")
    else:
        st.warning("🟡 HOLD Signal")

    st.plotly_chart(
        confidence_gauge,
        use_container_width=True
    )

    st.bar_chart(
        importance.set_index("Feature")
    )

with tab3:

    st.subheader("Backtest Performance")

    test_df = df.copy()

    test_df["Market_Return"] = (
        test_df["Close"].pct_change()
    )

    test_df["Strategy_Return"] = (
        prediction *
        test_df["Market_Return"]
    )

    test_df["Market_Cumulative"] = (
        1 + test_df["Market_Return"]
    ).cumprod()

    test_df["Strategy_Cumulative"] = (
        1 + test_df["Strategy_Return"]
    ).cumprod()

    

fig = go.Figure()

fig.add_scatter(
    x=test_df.index,
    y=test_df["Market_Cumulative"],
    name="Buy & Hold"
)

fig.add_scatter(
    x=test_df.index,
    y=test_df["Strategy_Cumulative"],
    name="ML Strategy"
)

fig.update_layout(
    title="Strategy vs Market",
    height=600
)

st.plotly_chart(
    fig,
    use_container_width=True
)
st.subheader("📊 Stock Comparison")
for stock in stocks:

    temp = yf.download(
        stock,
        start="2024-01-01",
        auto_adjust=True
    )

    st.line_chart(temp["Close"])