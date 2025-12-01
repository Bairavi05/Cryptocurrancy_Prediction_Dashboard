# Cryptocurrency Time Series Analysis Dashboard

This project is a comprehensive tool for analyzing cryptocurrency price trends, sentiment, and forecasting future prices using advanced models.

## Features

*   **Real-time Data**: Fetches historical and real-time data using `yfinance`.
*   **Interactive Dashboard**: Built with Streamlit for easy navigation and visualization.
*   **Technical Analysis**: Displays Candlestick charts, Volume, SMA (20, 50), and EMA.
*   **Sentiment Analysis**: Analyzes news headlines to gauge market sentiment (Bullish/Bearish).
*   **Model Evaluation**: Calculates and displays accuracy metrics (MAE, RMSE, MAPE) for all forecasting models.
*   **Forecasting Models**:
    *   **ARIMA**: Auto-Regressive Integrated Moving Average for statistical forecasting.
    *   **Prophet**: Facebook's Prophet model for capturing seasonality and trends.
    *   **LSTM**: Long Short-Term Memory (Deep Learning) for complex pattern recognition.

## Installation

1.  Ensure you have Python installed.
2.  Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser.

## Project Structure

*   `app.py`: Main application file.
*   `src/`: Source code for data loading, preprocessing, and models.
    *   `data_loader.py`: Handles data fetching.
    *   `preprocessing.py`: Cleans and prepares data.
    *   `forecast_models.py`: Contains ARIMA, Prophet, and LSTM implementations.
    *   `metrics.py`: Contains model evaluation logic (MAE, RMSE, MAPE).
    *   `sentiment.py`: Sentiment analysis logic.
*   `models/`: Directory for saving trained models (optional).
*   `data/`: Directory for data storage (optional).

