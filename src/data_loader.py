import yfinance as yf
import pandas as pd
import requests
from textblob import TextBlob
import datetime

def fetch_crypto_data(ticker, period="2y", interval="1d"):
    """
    Fetches historical data for a given ticker from Yahoo Finance.
    
    Args:
        ticker (str): The symbol of the cryptocurrency (e.g., 'BTC-USD').
        period (str): The period of data to fetch (e.g., '1y', '2y', 'max').
        interval (str): The data interval (e.g., '1d', '1h').
        
    Returns:
        pd.DataFrame: DataFrame containing the historical data.
    """
    try:
        data = yf.download(ticker, period=period, interval=interval, progress=False)
        if data.empty:
            return None
            
        # Flatten MultiIndex columns if present (fix for recent yfinance versions)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
            
        data.reset_index(inplace=True)
        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None

def fetch_news(ticker_symbol):
    """
    Fetches news for a given ticker using Yahoo Finance Ticker object.
    
    Args:
        ticker_symbol (str): The symbol (e.g., 'BTC-USD').
        
    Returns:
        list: A list of dictionaries containing news title, link, and sentiment.
    """
    try:
        ticker = yf.Ticker(ticker_symbol)
        news = ticker.news
        
        processed_news = []
        for item in news:
            title = item.get('title', '')
            link = item.get('link', '')

            if not link:
                content = item.get('content')
                if content:
                    clickThroughUrl = content.get('clickThroughUrl')
                    if clickThroughUrl:
                        link = clickThroughUrl.get('url', '')
                    
                    if not link:
                        canonicalUrl = content.get('canonicalUrl')
                        if canonicalUrl:
                            link = canonicalUrl.get('url', '')
            publisher = item.get('publisher', '')
            
            # Simple Sentiment Analysis on Title
            blob = TextBlob(title)
            sentiment_score = blob.sentiment.polarity
            sentiment = "Neutral"
            if sentiment_score > 0.1:
                sentiment = "Positive"
            elif sentiment_score < -0.1:
                sentiment = "Negative"
                
            processed_news.append({
                'title': title,
                'link': link,
                'publisher': publisher,
                'sentiment_score': sentiment_score,
                'sentiment': sentiment,
                'published': item.get('providerPublishTime', datetime.datetime.now().timestamp())
            })
            
        return processed_news
    except Exception as e:
        print(f"Error fetching news: {e}")
        return []

if __name__ == "__main__":
    # Test
    df = fetch_crypto_data("BTC-USD")
    print(df.head())
    news = fetch_news("BTC-USD")
    print(news[:2])
