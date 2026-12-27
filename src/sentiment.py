import pandas as pd
import numpy as np

def predict_sentiment_from_satisfaction(s):
    if s >= 0.66:
        return 'positive'
    elif s <= 0.33:
        return 'negative'
    else:
        return 'neutral'

def sentiment_accuracy(user_info_df):
    df = user_info_df.copy()
    df['Pred_Sent'] = df['Satisfaction_0_1'].apply(predict_sentiment_from_satisfaction)
    df['Sentiment_Correct'] = (df['Pred_Sent'].str.lower() == df['Sentiment_Label'].astype(str).str.lower())
    overall = df['Sentiment_Correct'].mean()
    by_source = df.groupby('Booking_Source').Sentiment_Correct.mean().reset_index().rename(columns={'Sentiment_Correct':'sentiment_accuracy'})
    return overall, by_source


def true_sentiment_label(true_satisfaction: float) -> str:
    if true_satisfaction >= 0.66:
        return 'positive'
    elif true_satisfaction <= 0.33:
        return 'negative'
    return 'neutral'


def simulate_sentiment_pipeline(interactions: pd.DataFrame, seed: int = 0, model_accuracy: float = 0.85) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 5000)
    labels = ['positive', 'neutral', 'negative']
    df = interactions.copy()
    df['True_Sentiment'] = df['true_satisfaction'].apply(true_sentiment_label)

    preds = []
    for true_label in df['True_Sentiment']:
        if rng.random() < model_accuracy:
            preds.append(true_label)
        else:
            wrong_options = [l for l in labels if l != true_label]
            preds.append(rng.choice(wrong_options))
    df['Pred_Sentiment'] = preds
    df['Sentiment_Correct'] = df['True_Sentiment'] == df['Pred_Sentiment']
    return df


if __name__ == '__main__':
    print('Sentiment utilities loaded')
