import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def clean_data(df):
    """
    Cleans the dataframe by handling missing values and ensuring correct dtypes.
    """
    if df is None:
        return None
    
    # Ensure Date is datetime
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df.sort_values('Date', inplace=True)
    
    # Forward fill missing values
    df.ffill(inplace=True)
    df.dropna(inplace=True)
    
    return df

def add_technical_indicators(df):
    """
    Adds SMA and EMA technical indicators.
    """
    if df is None:
        return None
        
    # Simple Moving Averages
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    # Exponential Moving Average
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    
    # Daily Return
    df['Daily_Return'] = df['Close'].pct_change()
    
    df.dropna(inplace=True)
    return df

def prepare_lstm_data(df, look_back=60):
    """
    Prepares data for LSTM model.
    
    Args:
        df (pd.DataFrame): The dataframe with 'Close' prices.
        look_back (int): Number of previous days to use for prediction.
        
    Returns:
        X, y, scaler: Features, Target, and the Scaler object.
    """
    data = df['Close'].values.reshape(-1, 1)
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i, 0])
        y.append(scaled_data[i, 0])
        
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    return X, y, scaler
