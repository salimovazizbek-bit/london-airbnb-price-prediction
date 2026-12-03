import streamlit as st

st.set_page_config(page_title='London Airbnb Price Prediction', page_icon=':material/nights_stay:', layout='wide')

pages = {
    '': [
        st.Page('home.py', title='Home', icon=':material/home:', default=True),
    ],
    'Build the model': [
        st.Page('app_pages/1_Data_Exploration.py', title='Data exploration', icon=':material/query_stats:'),
        st.Page('app_pages/2_Preprocessing.py', title='Preprocessing', icon=':material/tune:'),
        st.Page('app_pages/3_Model_Training.py', title='Model training', icon=':material/model_training:'),
        st.Page('app_pages/4_Evaluation.py', title='Evaluation', icon=':material/fact_check:'),
    ],
    'Use the results': [
        st.Page('app_pages/5_Dashboard.py', title='Dashboard', icon=':material/map:'),
        st.Page('app_pages/6_Price_Prediction.py', title='Price prediction', icon=':material/payments:'),
    ],
}

st.navigation(pages).run()
