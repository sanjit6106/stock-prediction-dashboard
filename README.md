# 📈 Stock Prediction Dashboard

An AI-powered stock prediction dashboard built using Machine Learning, Technical Indicators, and Streamlit.

## Overview

This project predicts short-term stock price movement using technical indicators such as:

* Moving Averages (MA10, MA50)
* RSI (Relative Strength Index)
* MACD
* Bollinger Bands
* Volatility
* Daily Returns

The model is trained using XGBoost and deployed through an interactive Streamlit dashboard.

## Features

* 📊 Interactive Stock Dashboard
* 📈 Candlestick Charts
* 🤖 Stock Movement Prediction
* 🎯 Confidence Score Visualization
* 🟢 Buy / Sell / Hold Signals
* 📉 Backtesting Performance
* 💼 Portfolio Simulator
* 🔍 Multi-Stock Comparison
* 📰 FinBERT Sentiment Analysis

## Tech Stack

### Machine Learning

* Python
* XGBoost
* Scikit-learn

### Data Processing

* Pandas
* NumPy
* TA (Technical Analysis Library)

### Visualization

* Plotly
* Streamlit

### Data Source

* Yahoo Finance (yfinance)

## Project Structure

stock-prediction-dashboard/

├── app.py

├── stock_model.pkl

├── features.pkl

├── requirements.txt

├── README.md

└── screenshots/

## Installation

Clone the repository:

git clone https://github.com/sanjit6106/stock-prediction-dashboard.git

Move into the project directory:

cd stock-prediction-dashboard

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

## Model Features

* MA_10
* MA_50
* Return
* Volatility
* RSI_14
* MACD
* MACD_Signal
* Upper_Band
* Lower_Band

## Future Improvements

* Real-time market data
* Advanced backtesting engine
* Portfolio optimization
* News-based sentiment integration
* Docker deployment
* Cloud deployment

## Author

Sanjit BJ

Aspiring AI Engineer | Machine Learning | Generative AI | Backend Systems
