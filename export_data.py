import pandas as pd
from src.data_loader import fetch_crypto_data
from src.preprocessing import clean_data, add_technical_indicators

def export_data(ticker="BTC-USD", period="2y"):
    """
    Fetches, processes, and exports crypto data to a CSV file.
    This CSV file can be used as a data source for Power BI.
    """
    print(f"Fetching data for {ticker}...")
    df = fetch_crypto_data(ticker, period)
    
    if df is not None:
        print("Processing data...")
        df = clean_data(df)
        df = add_technical_indicators(df)
        
        # Save to CSV
        filename = f"{ticker}_data.csv"
        df.to_csv(filename, index=False)
        print(f"Success! Data exported to {filename}")
        print("You can now open Power BI and import this CSV file.")
    else:
        print("Failed to fetch data.")

if __name__ == "__main__":
    # You can change the ticker here or add argument parsing
    export_data("BTC-USD", "2y")
