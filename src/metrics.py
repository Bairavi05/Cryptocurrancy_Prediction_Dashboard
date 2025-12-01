import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.forecast_models import train_arima, train_prophet, train_lstm

def calculate_metrics(y_true, y_pred):
    """
    Calculates MAE, RMSE, and MAPE.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # Avoid division by zero for MAPE
    y_true_safe = np.where(y_true == 0, 1e-6, y_true)
    mape = np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100
    
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}

def evaluate_arima(df, test_days=30):
    """
    Evaluates ARIMA model using a train/test split.
    """
    if len(df) <= test_days:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}
        
    train_df = df.iloc[:-test_days]
    test_df = df.iloc[-test_days:]
    
    try:
        # Train on training set
        forecast, _ = train_arima(train_df, steps=test_days)
        
        # Calculate metrics
        metrics = calculate_metrics(test_df['Close'], forecast)
        return metrics
    except Exception as e:
        print(f"ARIMA Evaluation Error: {e}")
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}

def evaluate_prophet(df, test_days=30):
    """
    Evaluates Prophet model using a train/test split.
    """
    if len(df) <= test_days:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}
        
    train_df = df.iloc[:-test_days]
    test_df = df.iloc[-test_days:]
    
    try:
        # Train on training set
        forecast, _ = train_prophet(train_df, periods=test_days)
        
        # Extract predictions for the test period
        # Prophet forecast includes history + future. The last 'test_days' rows correspond to the future.
        pred_values = forecast['yhat'].iloc[-test_days:].values
        
        metrics = calculate_metrics(test_df['Close'], pred_values)
        return metrics
    except Exception as e:
        print(f"Prophet Evaluation Error: {e}")
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}

def evaluate_lstm(df, test_days=30):
    """
    Evaluates LSTM model using a train/test split.
    """
    look_back = 60
    if len(df) <= test_days + look_back:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}
        
    train_df = df.iloc[:-test_days]
    test_df = df.iloc[-test_days:]
    
    try:
        # Train on training set
        model, scaler = train_lstm(train_df, look_back=look_back, epochs=5)
        
        # Predict for test period
        last_60_days = train_df['Close'].values[-look_back:]
        last_60_days_scaled = scaler.transform(last_60_days.reshape(-1, 1))
        
        curr_seq = last_60_days_scaled.reshape(1, look_back, 1)
        predicted_prices = []
        
        for _ in range(test_days):
            pred = model.predict(curr_seq, verbose=0)
            predicted_prices.append(pred[0, 0])
            curr_seq = np.append(curr_seq[:, 1:, :], [pred], axis=1)
            
        predicted_prices = scaler.inverse_transform(np.array(predicted_prices).reshape(-1, 1))
        
        metrics = calculate_metrics(test_df['Close'], predicted_prices.flatten())
        return metrics
    except Exception as e:
        print(f"LSTM Evaluation Error: {e}")
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan}
