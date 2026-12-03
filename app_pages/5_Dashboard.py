import pandas as pd
import plotly.express as px
import streamlit as st
from utils import load_data

st.title('London market dashboard')

df = load_data()

room_types = st.sidebar.multiselect('Room type', df['room_type'].unique().tolist(), default=df['room_type'].unique().tolist())
boroughs = st.sidebar.multiselect('Borough', sorted(df['neighbourhood_cleansed'].unique()))
price_range = st.sidebar.slider('Price range', 20, 1350, (20, 1350))

data = df[df['room_type'].isin(room_types)]
if len(boroughs) > 0:
    data = data[data['neighbourhood_cleansed'].isin(boroughs)]
data = data[(data['price'] >= price_range[0]) & (data['price'] <= price_range[1])]

if len(data) == 0:
    st.warning('No listings for the selected filters')
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric('Listings', f"{len(data):,}")
c2.metric('Median price per night', f"£{data['price'].median():,.0f}")
rating = data['review_scores_rating'].mean()
if pd.isna(rating):
    c3.metric('Average rating', 'No ratings')
else:
    c3.metric('Average rating', f"{rating:.2f}")
c4.metric('Superhosts', f"{data['host_is_superhost'].mean() * 100:.0f}%")

st.subheader('London at night')
st.caption('Each point is a listing. Brighter points cost more per night.')
map_data = data.sample(min(5000, len(data)), random_state=42).sort_values('price')
centre = {'lat': map_data['latitude'].mean(), 'lon': map_data['longitude'].mean()}
fig = px.scatter_map(map_data, lat='latitude', lon='longitude', color='price', center=centre, zoom=9.5, height=560,
                     range_color=[30, 500], map_style='carto-darkmatter', opacity=0.8,
                     hover_data={'neighbourhood_cleansed': True, 'room_type': True, 'price': ':.0f', 'latitude': False, 'longitude': False})
fig.update_traces(marker=dict(size=5))
st.plotly_chart(fig)

left, right = st.columns(2)

borough_price = data.groupby('neighbourhood_cleansed')['price'].median().sort_values().reset_index()
fig = px.bar(borough_price, x='price', y='neighbourhood_cleansed', orientation='h', height=700, title='Median price by borough',
             labels={'price': 'Median price per night (£)', 'neighbourhood_cleansed': ''})
left.plotly_chart(fig)

room_count = data['room_type'].value_counts().sort_values().reset_index()
fig = px.bar(room_count, x='count', y='room_type', orientation='h', title='Listings by room type', labels={'count': 'Listings', 'room_type': ''})
right.plotly_chart(fig)

guest_price = data.groupby('accommodates')['price'].median().reset_index()
fig = px.line(guest_price, x='accommodates', y='price', markers=True, title='Median price by number of guests',
              labels={'accommodates': 'Guests', 'price': 'Median price per night (£)'})
right.plotly_chart(fig)
