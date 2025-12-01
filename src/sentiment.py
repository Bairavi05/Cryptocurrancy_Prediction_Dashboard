from textblob import TextBlob

def analyze_sentiment(text):
    """
    Analyzes the sentiment of a given text.
    Returns a score between -1 (Negative) and 1 (Positive).
    """
    blob = TextBlob(text)
    return blob.sentiment.polarity

def get_sentiment_label(score):
    """
    Returns a label based on the sentiment score.
    """
    if score > 0.1:
        return "Positive"
    elif score < -0.1:
        return "Negative"
    else:
        return "Neutral"
