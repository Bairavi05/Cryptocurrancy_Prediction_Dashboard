import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from src.preprocessing import prepare_lstm_data

def train_arima(df, order=(5,1,0), steps=30):
    """
    Trains an ARIMA model and forecasts future steps.
    """
    # Fit model
    model = ARIMA(df['Close'], order=order)
    model_fit = model.fit()
    
    # Forecast
    forecast = model_fit.forecast(steps=steps)
    return forecast, model_fit

def train_prophet(df, periods=30):
    """
    Trains a Prophet model and forecasts future periods.
    """
    # Prepare data for Prophet (requires 'ds' and 'y' columns)
    prophet_df = df[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'})
    
    m = Prophet()
    m.fit(prophet_df)
    
    future = m.make_future_dataframe(periods=periods)
    forecast = m.predict(future)
    
    return forecast, m

def train_lstm(df, look_back=60, epochs=5, batch_size=32):
    """
    Trains an LSTM model.
    """
    X, y, scaler = prepare_lstm_data(df, look_back)
    
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
    model.add(LSTM(units=50))
    model.add(Dense(1))
    
    model.compile(loss='mean_squared_error', optimizer='adam')
    model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)
    
    return model, scaler
