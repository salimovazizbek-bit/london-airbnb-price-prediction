import pandas as pd
import streamlit as st
from utils import load_data

df = load_data()
val_results = pd.read_csv('models/val_results.csv', index_col=0)
test_results = pd.read_csv('models/test_results.csv', index_col=0)
best = val_results['MAE'].idxmin()

st.title('What does a night in London cost?')
st.write('This app predicts the nightly price of an Airbnb listing in London from its size, location, amenities and reviews. '
         'It is built on Inside Airbnb data for London, collected in September 2026.')

c1, c2, c3, c4 = st.columns(4)
c1.metric('Listings after cleaning', f"{len(df):,}")
c2.metric('Median price per night', f"£{df['price'].median():,.0f}")
c3.metric('Best model', best)
c4.metric('Average error of the best model', f"£{test_results.loc[best, 'MAE']:,.2f}")

st.subheader('How the model was built')
st.page_link('app_pages/1_Data_Exploration.py', label='1. Explore the data: statistics, distributions and correlations', icon=':material/query_stats:')
st.page_link('app_pages/2_Preprocessing.py', label='2. Prepare the data: missing values, outliers and scaling', icon=':material/tune:')
st.page_link('app_pages/3_Model_Training.py', label='3. Train a model with your own settings', icon=':material/model_training:')
st.page_link('app_pages/4_Evaluation.py', label='4. Compare the five models on the test set', icon=':material/fact_check:')

st.subheader('Use the results')
st.page_link('app_pages/5_Dashboard.py', label='See the London market on a map', icon=':material/map:')
st.page_link('app_pages/6_Price_Prediction.py', label='Estimate the price of a new listing', icon=':material/payments:')

st.subheader('Sample of the data')
columns = ['neighbourhood_cleansed', 'room_type', 'accommodates', 'bedrooms', 'bathrooms', 'distance_centre', 'review_scores_rating', 'price']
st.dataframe(df[columns].head(10), hide_index=True, column_config={
    'neighbourhood_cleansed': 'Borough',
    'room_type': 'Room type',
    'accommodates': 'Guests',
    'bedrooms': 'Bedrooms',
    'bathrooms': 'Bathrooms',
    'distance_centre': st.column_config.NumberColumn('Km from centre', format='%.1f'),
    'review_scores_rating': st.column_config.NumberColumn('Rating', format='%.2f'),
    'price': st.column_config.NumberColumn('Price per night', format='£%.0f'),
})
st.caption('Data: Inside Airbnb, London detailed listings (https://insideairbnb.com/get-the-data/), CC BY 4.0.')
