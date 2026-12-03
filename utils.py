import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split


@st.cache_data
def load_data():
    return pd.read_csv('data/listings_clean.csv')


@st.cache_resource
def load_model():
    return joblib.load('models/best_model.joblib')


def split_data(df):
    X = df.drop(columns=['price', 'log_price'])
    y = df['log_price']
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test
