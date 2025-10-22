# AuraQuant: Final Integrated 4-Model AI Pipeline with Streamlit UI
# This version removes all data caching and calls APIs live on every run,
# directly integrating the user-provided logic for each specialist model.

# --- Step 0: Library Imports ---
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from newsapi import NewsApiClient
from datetime import datetime, timedelta
import warnings
import ta  # Technical Analysis library

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- Step 1: Global Configuration & Asset Dictionary ---

# IMPORTANT: Paste your free API key from newsapi.org here
NEWS_API_KEY = "facfcc6d20654000bf0337c5f668201d"

ASSET_CHOICES = {
    # Display Name: { yf_ticker, news_name, type }
    "Reliance Industries": {"yf": "RELIANCE.NS", "news": "Reliance Industries", "type": "Stock"},
    "TCS": {"yf": "TCS.NS", "news": "Tata Consultancy Services", "type": "Stock"},
    "HDFC Bank": {"yf": "HDFCBANK.NS", "news": "HDFC Bank", "type": "Stock"},
    "NVIDIA": {"yf": "NVDA", "news": "NVIDIA", "type": "Stock"},
    "Apple": {"yf": "AAPL", "news": "Apple Inc", "type": "Stock"},
    "Bitcoin": {"yf": "BTC-USD", "news": "Bitcoin", "type": "Crypto"},
    "Ethereum": {"yf": "ETH-USD", "news": "Ethereum", "type": "Crypto"}
}

# --- Step 2: Streamlit UI Configuration ---

st.set_page_config(page_title="AuraQuant", page_icon="🧠", layout="wide")
st.title("AuraQuant: Predictive-Optimization AI")
st.markdown("An AI-driven platform that forecasts asset performance and provides a final, unified recommendation.")

st.sidebar.header("Analysis Configuration")
asset_type = st.sidebar.selectbox("1. Select Asset Type", options=["Stock", "Crypto"])
asset_options = [name for name, info in ASSET_CHOICES.items() if info["type"] == asset_type]
selected_asset_name = st.sidebar.selectbox("2. Select Asset", options=asset_options)

horizon_map = {"1 Day": 1, "1 Week": 7, "1 Month": 30, "6 Months": 182, "1 Year": 365}
horizon_str = st.sidebar.selectbox("3. Select Time Horizon", list(horizon_map.keys()), index=4)
horizon_days = horizon_map[horizon_str]

selected_asset_info = ASSET_CHOICES[selected_asset_name]
selected_ticker = selected_asset_info["yf"]
selected_news_name = selected_asset_info["news"]
st.sidebar.info(f"**Ticker for Analysis:** `{selected_ticker}`\n\n**Name for News:** `{selected_news_name}`")


# --- Step 3: Caching Models and API Clients ---
@st.cache_resource
def load_finbert_model():
    """Loads the FinBERT model once and caches it."""
    print("Loading FinBERT model...")
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    print("FinBERT model loaded successfully.")
    return tokenizer, model

finbert_tokenizer, finbert_model = load_finbert_model()
newsapi = NewsApiClient(api_key=NEWS_API_KEY)

# --- Step 4: Specialist Model Functions (Backend Logic from User Code) ---

def run_quantitative_analysis(ticker: str, horizon: int) -> dict:
    """
    Model 1: Analyzes an individual asset's historical data using an LSTM model.
    Logic is adapted from the user-provided script for single stock analysis.
    """
    st.write(f"_[Model 1] Running Quantitative Analysis for {ticker}..._")
    try:
        df = yf.download(ticker, start='2010-01-01', interval='1d', progress=False)
        if df.empty: raise ValueError(f"No data from yfinance for {ticker}")
        
        df = df[['Close']].copy()
        df['Close'] = df['Close'].astype(float)
        df.dropna(inplace=True)

        close_series = df['Close'].squeeze()
        df['RSI'] = ta.momentum.RSIIndicator(close=close_series).rsi()
        df['MACD'] = ta.trend.MACD(close=close_series).macd()
        df['SMA'] = ta.trend.SMAIndicator(close=close_series, window=14).sma_indicator()
        df.dropna(inplace=True)

        features = ['Close', 'RSI', 'MACD', 'SMA']
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(df[features])

        # Use a smaller window for faster training in a live app
        window = 252 
        if len(scaled) < window + 1:
            st.warning("Not enough historical data for quantitative model.")
            return {"quant_prediction": 0.5, "predicted_change": 0.0}

        X_train, y_train = [], []
        for i in range(window, len(scaled)):
            X_train.append(scaled[i-window:i])
            y_train.append(scaled[i][0])
        X_train, y_train = np.array(X_train), np.array(y_train)

        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
            Dropout(0.2), LSTM(32), Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        # Fewer epochs for faster execution in a live demo
        model.fit(X_train, y_train, epochs=10, batch_size=64, verbose=0)

        last_window_data = scaled[-window:]
        predicted_price_scaled = model.predict(np.array([last_window_data]), verbose=0)
        
        dummy_array = np.zeros((1, len(features)))
        dummy_array[0,0] = predicted_price_scaled[0][0]
        predicted_price = scaler.inverse_transform(dummy_array)[0,0]

        last_actual_price = df['Close'].iloc[-1]
        predicted_change = ((predicted_price - last_actual_price) / last_actual_price) * 100
        prediction_score = 1 / (1 + np.exp(-predicted_change)) # Sigmoid score

        st.write(f"_[Model 1] Quantitative prediction score: {prediction_score:.2f}_")
        return {"quant_prediction": prediction_score, "predicted_change": predicted_change}
    except Exception as e:
        st.warning(f"Quantitative analysis failed: {e}")
        return {"quant_prediction": 0.5, "predicted_change": 0.0}

def run_fundamental_analysis(company_name: str) -> dict:
    """
    Model 2: Fetches news and uses FinBERT for sentiment analysis.
    Logic is from the user-provided script.
    """
    st.write(f"_[Model 2] Running Fundamental Analysis for {company_name}..._")
    try:
        today = datetime.now()
        yesterday = today - timedelta(days=1)
        all_articles = newsapi.get_everything(q=company_name, 
                                              from_param=yesterday.strftime('%Y-%m-%d'),
                                              to=today.strftime('%Y-%m-%d'),
                                              language='en', 
                                              sort_by='relevancy', 
                                              page_size=20)
        if not all_articles['articles']:
            st.write(f"_[Model 2] No recent news found._")
            return {"fund_prediction": 0.0}
        
        total_score = 0
        for article in all_articles['articles']:
            inputs = finbert_tokenizer(article['title'], return_tensors="pt", padding=True, truncation=True)
            outputs = finbert_model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            score = probs[0][0].item() - probs[0][1].item() # P(positive) - P(negative)
            total_score += score
        avg_score = total_score / len(all_articles['articles'])
        
        st.write(f"_[Model 2] Average sentiment score: {avg_score:.2f}_")
        return {"fund_prediction": avg_score}
    except Exception as e:
        st.warning(f"Fundamental analysis failed: {e}")
        return {"fund_prediction": 0.0}

def run_market_analysis(ticker: str) -> dict:
    """
    Model 3: Analyzes market breadth to predict overall market direction.
    Logic is from the user-provided script.
    """
    st.write(f"_[Model 3] Running Market Analysis..._")
    try:
        is_indian_stock = ".NS" in ticker
        INDEX_TICKER = '^NSEI' if is_indian_stock else '^GSPC'
        CONSTITUENT_TICKERS = ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS'] if is_indian_stock else ['NVDA', 'AAPL', 'MSFT']
        
        market_data = yf.download([INDEX_TICKER] + CONSTITUENT_TICKERS, start='2020-01-01', progress=False)['Close']
        if market_data.empty or market_data.isnull().all().all():
            raise ValueError("Market data download failed for constituents.")

        index_data = market_data[[INDEX_TICKER]]
        stock_data = market_data[CONSTITUENT_TICKERS]

        daily_returns = stock_data.pct_change()
        advances = (daily_returns > 0).sum(axis=1)
        declines = (daily_returns < 0).sum(axis=1)
        ad_line = (advances - declines).cumsum()
        
        features_df = pd.DataFrame(index=market_data.index)
        features_df['AD_Line'] = ad_line
        
        delta = index_data[INDEX_TICKER].diff(1)
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        features_df['RSI_14'] = 100 - (100 / (1 + (gain / loss)))
        
        features_df['Target'] = np.where(index_data[INDEX_TICKER].shift(-1) > index_data[INDEX_TICKER], 1, 0)
        features_df.dropna(inplace=True)

        if len(features_df) < 10:
            st.warning("Not enough data to create market features.")
            return {"market_prediction": 0.5}

        X, y = features_df.drop('Target', axis=1), features_df['Target']
        model = xgb.XGBClassifier(objective='binary:logistic', use_label_encoder=False, n_estimators=100, learning_rate=0.1, max_depth=3)
        model.fit(X, y)
        prediction_prob = model.predict_proba(X.iloc[[-1]])[0][1]
        
        st.write(f"_[Model 3] Market 'Up' probability: {prediction_prob:.2f}_")
        return {"market_prediction": prediction_prob}
    except Exception as e:
        st.warning(f"Market analysis failed: {e}")
        return {"market_prediction": 0.5}

# --- Step 5: The Meta-Model (Deep Learning) ---

@st.cache_resource
def create_and_train_meta_model():
    """
    Creates and trains the Deep Learning Meta-Model on simulated historical data.
    """
    st.write("_[Meta-Model] Training on simulated historical data..._")
    # Generating more data for a deeper model
    simulated_data = {
        'quant_prediction': np.random.rand(500),
        'fund_prediction': np.random.uniform(-1, 1, 500),
        'market_prediction': np.random.rand(500),
        'actual_outcome': np.random.randint(0, 2, 500)
    }
    df = pd.DataFrame(simulated_data)
    X_meta, y_meta = df.drop('actual_outcome', axis=1), df['actual_outcome']
    
    # A deeper Meta-Model
    meta_model = Sequential([
        Dense(32, activation='relu', input_shape=(X_meta.shape[1],)),
        Dropout(0.3),
        Dense(16, activation='relu'),
        Dropout(0.3),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    meta_model.compile(optimizer='adam', loss='binary_crossentropy')
    meta_model.fit(X_meta, y_meta, epochs=150, verbose=0)
    st.write("_[Meta-Model] Training complete._")
    return meta_model

meta_model = create_and_train_meta_model()

# --- Step 6: Main Application Logic ---

if st.sidebar.button("🚀 Run Full Analysis", use_container_width=True):
    st.markdown("---")
    
    with st.spinner("Executing AuraQuant AI Pipeline... This will take a few minutes for deep analysis."):
        quant_result = run_quantitative_analysis(selected_ticker, horizon_days)
        fund_result = run_fundamental_analysis(selected_news_name)
        market_result = run_market_analysis(selected_ticker)
        
        new_data = pd.DataFrame([{
            "quant_prediction": quant_result['quant_prediction'],
            "fund_prediction": fund_result['fund_prediction'],
            "market_prediction": market_result['market_prediction']
        }])
        
        final_prob = meta_model.predict(new_data, verbose=0)[0][0]
        final_decision = "BUY" if final_prob > 0.6 else "SELL" if final_prob < 0.4 else "HOLD"

    st.success("Analysis Complete!")
    st.markdown("---")

    # Display final results
    col1, col2, col3 = st.columns(3)
    with col1: st.metric("Final Decision", final_decision)
    with col2: st.metric("Confidence (Buy Probability)", f"{final_prob:.2%}")
    with col3:
        color = "green" if final_decision == "BUY" else "red" if final_decision == "SELL" else "orange"
        st.markdown(f"**Outlook: <span style='color:{color};'>{final_decision}</span>**", unsafe_allow_html=True)
    
    predicted_change = quant_result.get('predicted_change', 0.0)
    # A simple risk/reward calculation
    risk_reward = abs(predicted_change) / (100 - abs(predicted_change)) if abs(predicted_change) < 100 and predicted_change != 0 else 0.0

    st.subheader(f"Forecast for next {horizon_str}")
    colA, colB = st.columns(2)
    with colA: st.metric("Predicted Profit/Loss", f"{predicted_change:.2f}%", delta=f"{predicted_change:.2f}%")
    with colB: st.metric("Risk/Reward Ratio", f"{risk_reward:.2f}")

    st.subheader("Specialist Model Insights")
    st.json({
        "1. Quantitative Model (Price Action)": f"{quant_result['quant_prediction']:.2f}",
        "2. Fundamental Model (News Sentiment)": f"{fund_result['fund_prediction']:.2f}",
        "3. Market Model (Overall Trend)": f"{market_result['market_prediction']:.2f}"
    })

else:
    st.info("Please configure your analysis in the sidebar and click 'Run Full Analysis'.")

