import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from utils import load_data, load_model, split_data

st.title('Model evaluation')

val_results = pd.read_csv('models/val_results.csv', index_col=0)
test_results = pd.read_csv('models/test_results.csv', index_col=0)
importance = pd.read_csv('models/feature_importance.csv', index_col=0)
best = val_results['MAE'].idxmin()

st.subheader('Validation set')
st.dataframe(val_results)

st.subheader('Test set')
st.dataframe(test_results)

metric = st.selectbox('Metric', ['MAE', 'RMSE', 'R2', 'MAPE'])
fig = px.bar(test_results, x=test_results.index, y=metric, title=metric + ' on test set')
st.plotly_chart(fig)
st.caption('MAE and RMSE are in £ and MAPE is in %, so lower is better. For R2, higher is better.')

st.subheader('Final model: ' + best)
st.write(best + ' had the lowest MAE on the validation set, so it was chosen as the final model. '
         'The charts below show how it does on the test set.')
df = load_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

model = load_model()
result = pd.DataFrame({'Actual': np.exp(y_test), 'Predicted': np.exp(model.predict(X_test))})
result['Error'] = result['Actual'] - result['Predicted']

fig = px.scatter(result.sample(3000, random_state=42), x='Actual', y='Predicted', opacity=0.4, title='Actual vs Predicted (test set)')
fig.add_shape(type='line', x0=0, y0=0, x1=1300, y1=1300, line=dict(color='#8a99a8', dash='dash'))
st.plotly_chart(fig)

fig = px.histogram(result, x='Error', nbins=100, title='Residuals (actual - predicted)')
st.plotly_chart(fig)

st.subheader('Where the model makes bigger errors')
result['Price band'] = pd.cut(result['Actual'], [0, 75, 150, 300, 600, np.inf],
                              labels=['Under £75', '£75 to £150', '£150 to £300', '£300 to £600', 'Over £600'])
result['Room type'] = X_test['room_type'].values
result['Absolute error'] = result['Error'].abs()
result['Percent error'] = result['Absolute error'] / result['Actual'] * 100

left, right = st.columns(2)
for col, group in [(left, 'Price band'), (right, 'Room type')]:
    table = result.groupby(group, observed=True).agg(listings=('Error', 'size'), mae=('Absolute error', 'mean'),
                                                     average=('Error', 'mean'), mape=('Percent error', 'mean')).round(1)
    table.columns = ['Listings', 'MAE (£)', 'Average error (£)', 'MAPE (%)']
    col.dataframe(table)

st.write('Average error = actual - predicted, so a positive value means the model predicts too low and a negative value too high. '
         'Cheap listings are predicted too high and expensive listings too low, because the model pulls its predictions towards the typical price. '
         'Shared rooms and hotel rooms have very few listings, so their numbers are less reliable.')

st.subheader('Check: hosts the models have never seen')
host_results = pd.read_csv('models/host_split_results.csv', index_col=0)
st.dataframe(pd.DataFrame({'Test MAE, random split (£)': test_results['MAE'], 'Test MAE, split by host (£)': host_results['MAE']}))
st.write("Many hosts own several similar flats, so a random split can put the same host's flats in both the training and the test set. "
         'In the notebook the models were also trained and tested on a split where each host is in only one set. '
         'The flexible models (KNN, Random Forest and XGBoost) lose a few pounds of accuracy, because they can no longer match near copies of the same flat, '
         'while Linear Regression does not. XGBoost is still the best model.')

st.subheader('Feature importance')
source = st.radio('Model', ['XGBoost (final model)', 'Random Forest'], horizontal=True)
if source == 'Random Forest':
    imp = importance['importance']
else:
    final = model.best_estimator_
    imp = pd.Series(final.named_steps['model'].feature_importances_, index=final.named_steps['prep'].get_feature_names_out())
    imp = imp.sort_values(ascending=False).head(15)
imp.index = imp.index.str.replace('num__', '').str.replace('cat__', '')

fig = px.bar(x=imp.values, y=imp.index, orientation='h', labels={'x': 'Importance', 'y': ''}, title='15 most important features')
fig.update_yaxes(categoryorder='total ascending')
st.plotly_chart(fig)
st.write('XGBoost gives most of its importance to one feature, whether the listing is an entire home, because splitting on it reduces the error the most. '
         'The Random Forest spreads the importance more evenly, so it also shows the effect of bathrooms, location and size.')
