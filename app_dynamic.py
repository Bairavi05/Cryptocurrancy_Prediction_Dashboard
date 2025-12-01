import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from src.data_loader import fetch_crypto_data, fetch_news

from src.preprocessing import clean_data, add_technical_indicators, prepare_lstm_data
from src.forecast_models import train_arima, train_prophet, train_lstm
from src.metrics import evaluate_arima, evaluate_prophet, evaluate_lstm

st.set_page_config(page_title="Crypto Time Series Analysis", layout="wide")

st.title("📈 Cryptocurrency Time Series Analysis & Forecasting")
st.markdown("Analyze historical trends, sentiment, and predict future prices using ARIMA, Prophet, and LSTM.")

# Sidebar
st.sidebar.header("Configuration")
ticker = st.sidebar.text_input("Ticker Symbol", value="BTC-USD")
period = st.sidebar.selectbox("Data Period", options=["1y", "2y", "5y", "max"], index=1)
model_choice = st.sidebar.multiselect("Select Forecasting Models", ["ARIMA", "Prophet", "LSTM"], default=["Prophet"])

# Load Data
@st.cache_data
def load_data(ticker, period):
    df = fetch_crypto_data(ticker, period)
    if df is not None:
        df = clean_data(df)
        df = add_technical_indicators(df)
        # Export data for Power BI automatically
        try:
            df.to_csv('powerbi_data.csv', index=False)
        except Exception as e:
            st.error(f"Error exporting data for Power BI: {e}")
    return df

data_load_state = st.text('Loading data...')
df = load_data(ticker, period)
data_load_state.text('Loading data... done!')

if df is None:
    st.error(f"Could not load data for {ticker}. Please check the ticker symbol.")
else:
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Sentiment Analysis", "Forecasting", "Model Evaluation"])

    with tab1:
        st.subheader(f"{ticker} Price & Volume")
        
        # Candlestick Chart with Volume
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                            vertical_spacing=0.03, subplot_titles=('Price', 'Volume'), 
                            row_width=[0.2, 0.7])

        fig.add_trace(go.Candlestick(x=df['Date'],
                        open=df['Open'], high=df['High'],
                        low=df['Low'], close=df['Close'], name="OHLC"), 
                        row=1, col=1)
        
        # Add Moving Averages
        fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_20'], line=dict(color='orange', width=1), name="SMA 20"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_50'], line=dict(color='green', width=1), name="SMA 50"), row=1, col=1)

        # Volume
        fig.add_trace(go.Bar(x=df['Date'], y=df['Volume'], showlegend=False), row=2, col=1)

        fig.update_layout(xaxis_rangeslider_visible=False, height=600)
        st.plotly_chart(fig, use_container_width=True)
        
        st.write("### Recent Data")
        st.dataframe(df.tail())

    with tab2:
        st.subheader("News & Sentiment Analysis")
        news_items = fetch_news(ticker)
        
        if news_items:
            avg_sentiment = np.mean([item['sentiment_score'] for item in news_items])
            st.metric("Average Sentiment Score", f"{avg_sentiment:.2f}", delta="Bullish" if avg_sentiment > 0 else "Bearish")
            
            for item in news_items:
                with st.expander(f"{item['title']} ({item['sentiment']})"):
                    st.write(f"**Publisher:** {item['publisher']}")
                    st.write(f"**Link:** [Read More]({item['link']})")
                    st.write(f"**Score:** {item['sentiment_score']:.2f}")
        else:
            st.info("No recent news found or API limit reached.")

    with tab3:
        st.subheader("Price Forecasting")
        
        forecast_steps = st.slider("Forecast Days", min_value=7, max_value=90, value=30)
        
        if st.button("Run Forecast"):
            
            if "ARIMA" in model_choice:
                st.write("#### ARIMA Forecast")
                with st.spinner("Training ARIMA..."):
                    try:
                        forecast, model_fit = train_arima(df, steps=forecast_steps)
                        
                        # Create forecast dates
                        last_date = df['Date'].iloc[-1]
                        forecast_dates = pd.date_range(start=last_date, periods=forecast_steps+1)[1:]
                        
                        fig_arima = go.Figure()
                        fig_arima.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name="Historical"))
                        fig_arima.add_trace(go.Scatter(x=forecast_dates, y=forecast, name="Forecast", line=dict(color='red')))
                        # Add separation line
                        fig_arima.add_vline(x=last_date, line_width=1, line_dash="dash", line_color="gray")
                        
                        # Add shaded region for future
                        fig_arima.add_vrect(x0=last_date, x1=forecast_dates[-1], 
                                            annotation_text="Future Forecast", annotation_position="top left",
                                            fillcolor="green", opacity=0.1, layer="below", line_width=0)

                        st.plotly_chart(fig_arima, use_container_width=True)
                        
                        st.write("### Predicted Values")
                        forecast_df = pd.DataFrame({"Date": forecast_dates, "Predicted Price": forecast})
                        st.dataframe(forecast_df)
                    except Exception as e:
                        st.error(f"ARIMA Error: {e}")

            if "Prophet" in model_choice:
                st.write("#### Prophet Forecast")
                with st.spinner("Training Prophet..."):
                    try:
                        forecast, m = train_prophet(df, periods=forecast_steps)
                        
                        fig_prophet = go.Figure()
                        fig_prophet.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name="Historical"))
                        fig_prophet.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name="Forecast/Trend", line=dict(color='purple')))
                        fig_prophet.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_lower'], name="Lower Bound", line=dict(width=0), showlegend=False))
                        fig_prophet.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_upper'], name="Upper Bound", line=dict(width=0), fill='tonexty', fillcolor='rgba(128,0,128,0.2)', showlegend=False))
                        # Add separation line
                        last_date = df['Date'].iloc[-1]
                        fig_prophet.add_vline(x=last_date, line_width=1, line_dash="dash", line_color="gray")
                        
                        # Add shaded region for future
                        fig_prophet.add_vrect(x0=last_date, x1=forecast['ds'].iloc[-1], 
                                              annotation_text="Future Forecast", annotation_position="top left",
                                              fillcolor="green", opacity=0.1, layer="below", line_width=0)

                        st.plotly_chart(fig_prophet, use_container_width=True)
                        
                        st.write("### Predicted Values")
                        forecast_df = forecast[forecast['ds'] > last_date][['ds', 'yhat', 'yhat_lower', 'yhat_upper']].rename(columns={'ds': 'Date', 'yhat': 'Predicted Price', 'yhat_lower': 'Lower Bound', 'yhat_upper': 'Upper Bound'})
                        st.dataframe(forecast_df)
                    except Exception as e:
                        st.error(f"Prophet Error: {e}")

            if "LSTM" in model_choice:
                st.write("#### LSTM Forecast")
                st.warning("LSTM training can be slow on CPU.")
                with st.spinner("Training LSTM..."):
                    try:
                        look_back = 60
                        model, scaler = train_lstm(df, look_back=look_back, epochs=5) # Low epochs for demo
                        
                        # Predict future
                        # This is a recursive prediction for 'forecast_steps'
                        # For simplicity in demo, we might just predict the test set or one step ahead repeatedly
                        # Here we will do a simple recursive prediction
                        
                        last_60_days = df['Close'].values[-look_back:]
                        last_60_days_scaled = scaler.transform(last_60_days.reshape(-1, 1))
                        
                        curr_seq = last_60_days_scaled.reshape(1, look_back, 1)
                        predicted_prices = []
                        
                        for _ in range(forecast_steps):
                            pred = model.predict(curr_seq, verbose=0)
                            predicted_prices.append(pred[0, 0])
                            curr_seq = np.append(curr_seq[:, 1:, :], [pred], axis=1)
                            
                        predicted_prices = scaler.inverse_transform(np.array(predicted_prices).reshape(-1, 1))
                        
                        last_date = df['Date'].iloc[-1]
                        forecast_dates = pd.date_range(start=last_date, periods=forecast_steps+1)[1:]
                        
                        fig_lstm = go.Figure()
                        fig_lstm.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name="Historical"))
                        fig_lstm.add_trace(go.Scatter(x=forecast_dates, y=predicted_prices.flatten(), name="LSTM Forecast", line=dict(color='green')))
                        # Add separation line
                        fig_lstm.add_vline(x=last_date, line_width=1, line_dash="dash", line_color="gray")
                        
                        # Add shaded region for future
                        fig_lstm.add_vrect(x0=last_date, x1=forecast_dates[-1], 
                                           annotation_text="Future Forecast", annotation_position="top left",
                                           fillcolor="green", opacity=0.1, layer="below", line_width=0)

                        st.plotly_chart(fig_lstm, use_container_width=True)
                        
                        st.write("### Predicted Values")
                        forecast_df = pd.DataFrame({"Date": forecast_dates, "Predicted Price": predicted_prices.flatten()})
                        st.dataframe(forecast_df)
                        
                    except Exception as e:
                        st.error(f"LSTM Error: {e}")

    with tab4:
        st.subheader("Model Evaluation Metrics")
        st.markdown("Evaluate the accuracy of forecasting models using the last 30 days of data as a test set.")
        
        if st.button("Calculate Metrics"):
            metrics_data = []
            
            # ARIMA Evaluation
            if "ARIMA" in model_choice:
                with st.spinner("Evaluating ARIMA..."):
                    arima_metrics = evaluate_arima(df)
                    metrics_data.append({"Model": "ARIMA", **arima_metrics})
            
            # Prophet Evaluation
            if "Prophet" in model_choice:
                with st.spinner("Evaluating Prophet..."):
                    prophet_metrics = evaluate_prophet(df)
                    metrics_data.append({"Model": "Prophet", **prophet_metrics})
            
            # LSTM Evaluation
            if "LSTM" in model_choice:
                with st.spinner("Evaluating LSTM..."):
                    lstm_metrics = evaluate_lstm(df)
                    metrics_data.append({"Model": "LSTM", **lstm_metrics})
            
            if metrics_data:
                metrics_df = pd.DataFrame(metrics_data)
                st.table(metrics_df)
            else:
                st.warning("Please select at least one model from the sidebar to evaluate.")
