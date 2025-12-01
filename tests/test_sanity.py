import sys
import os

# Add the parent directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    print("Testing imports...")
    from src.data_loader import fetch_crypto_data
    from src.preprocessing import clean_data, add_technical_indicators, prepare_lstm_data
    from src.forecast_models import train_arima, train_prophet, train_lstm
    from src.sentiment import analyze_sentiment
    print("Imports successful.")

    print("Testing Data Loader...")
    # Fetch a tiny amount of data
    df = fetch_crypto_data("BTC-USD", period="5d", interval="1d")
    if df is not None and not df.empty:
        print(f"Data fetched: {len(df)} rows.")
    else:
        print("Data fetch failed or returned empty.")

    print("Testing Preprocessing...")
    if df is not None:
        df = clean_data(df)
        df = add_technical_indicators(df)
        print("Preprocessing successful.")

    print("Testing Sentiment...")
    score = analyze_sentiment("Bitcoin is going to the moon!")
    print(f"Sentiment Score: {score}")

    print("Sanity check passed!")

except Exception as e:
    print(f"Sanity check failed: {e}")
    sys.exit(1)
