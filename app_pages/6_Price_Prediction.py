import numpy as np
import pandas as pd
import streamlit as st
from utils import load_data, load_model

st.title('Price prediction')

df = load_data()
model = load_model()
X = df.drop(columns=['price', 'log_price'])

c1, c2, c3 = st.columns(3)
borough = c1.selectbox('Borough', sorted(df['neighbourhood_cleansed'].unique()))
room_type = c1.selectbox('Room type', df['room_type'].unique())
types = df[df['room_type'] == room_type]['property_type'].value_counts()
property_type = c1.selectbox('Property type', types[types >= 10].index)
accommodates = c2.number_input('Guests', 1, 16, 2)
bedrooms = c2.number_input('Bedrooms', 0, 10, 1)
beds = c2.number_input('Beds', 0, 20, 1)
bathrooms = c3.number_input('Bathrooms', 0.0, 10.0, 1.0, 0.5)
shared_bath = c3.checkbox('Shared bathroom')
superhost = c3.checkbox('Superhost')
minimum_nights = c3.number_input('Minimum nights', 1, 365, 2)

area = df[df['neighbourhood_cleansed'] == borough]
st.map({'lat': [area['latitude'].median()], 'lon': [area['longitude'].median()]}, zoom=11, size=500, color='#F2A93B')

amenities = ['air_conditioning', 'dishwasher', 'elevator', 'gym', 'pool', 'free_parking', 'dedicated_workspace', 'bathtub']
selected = st.multiselect('Amenities', amenities)

if st.button('Predict price'):
    row = X.median(numeric_only=True)
    row['latitude'] = area['latitude'].median()
    row['longitude'] = area['longitude'].median()
    row['distance_centre'] = area['distance_centre'].median()
    row['accommodates'] = accommodates
    row['bedrooms'] = bedrooms
    row['beds'] = beds
    row['bathrooms'] = bathrooms
    row['shared_bath'] = int(shared_bath)
    row['host_is_superhost'] = int(superhost)
    row['minimum_nights'] = minimum_nights
    for a in amenities:
        row['has_' + a] = int(a in selected)

    new_listing = pd.DataFrame([row])
    new_listing['neighbourhood_cleansed'] = borough
    new_listing['room_type'] = room_type
    new_listing['property_type'] = property_type
    new_listing = new_listing[X.columns]

    price = np.exp(model.predict(new_listing)[0])
    st.success(f"Predicted price: £{price:,.0f} per night")

    notes = []
    n_type = (df['room_type'] == room_type).sum()
    if n_type < 1000:
        notes.append(f"only {n_type} {room_type.lower()} listings are in the data")
    if bedrooms > accommodates:
        notes.append('very few listings have more bedrooms than guests')
    if beds == 0:
        notes.append('almost no listings have no beds')
    if beds > 2 * accommodates:
        notes.append('very few listings have more than two beds per guest')
    if bathrooms == 0:
        notes.append('very few listings have no bathroom')
    if len(notes) > 0:
        st.warning('This estimate is less reliable: ' + '; '.join(notes) + '.')

    similar = area[area['room_type'] == room_type]['price']
    if len(similar) > 0:
        st.write(f"Median price of {room_type} listings in {borough}: £{similar.median():,.0f} ({len(similar)} listings)")
    st.write('Values that are not in the form (reviews, availability, host listings) are filled with the median of the dataset.')
    st.caption('The model is built from decision trees, so the price changes in steps. One more guest or bathroom does not always raise it.')
