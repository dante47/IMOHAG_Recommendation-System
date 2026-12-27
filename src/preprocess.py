import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def prepare_recall_dataset(df):

    df = df.copy()

    if 'Predicted_Score' in df.columns:
        df['Predicted_Score'] = df['Predicted_Score'].astype(float)
    else:
        df['Predicted_Score'] = np.random.rand(len(df))

    if 'True_Relevance' in df.columns:
        df['True_Relevance'] = df['True_Relevance'].astype(int)
    else:
        raise KeyError("Column 'True_Relevance' missing from dataset.")

    df = df.sort_values(['User_ID', 'Predicted_Score'], ascending=[True, False])

    return df



def normalize_series(s):
    scaler = MinMaxScaler()
    vals = s.values.reshape(-1, 1)
    scaled = scaler.fit_transform(vals).flatten()
    return pd.Series(scaled, index=s.index)



def prepare_ultimate_for_userinfo(df):

    required = [
        'User_ID',
        'Satisfaction_0_1',
        'SUS',
        'NPS',
        'Resolution_Time_Min',
        'Booking_Source',
        'Price_USD',
        'Sentiment_Score_-1_1',
        'Sentiment_Label'
    ]

    for col in required:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' missing from dataset.")

    user_info = df.groupby('User_ID').first().reset_index()

    return user_info



def prepare_dataset_for_recall(df):
    return prepare_recall_dataset(df)


def prepare_userinfo(df):
    return prepare_ultimate_for_userinfo(df)



if __name__ == '__main__':
    from src.data_loader import load_dataset

    df = load_dataset()

    recall_df = prepare_recall_dataset(df)
    userinfo_df = prepare_ultimate_for_userinfo(df)

    print("Recall-ready shape:", recall_df.shape)
    print("User-info shape:", userinfo_df.shape)
