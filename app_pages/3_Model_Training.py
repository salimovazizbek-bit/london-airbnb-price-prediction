import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from utils import load_data, split_data

st.title('Model training')

df = load_data()
X = df.drop(columns=['price', 'log_price'])
X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

num_features = X.select_dtypes(include='number').columns.tolist()
cat_features = X.select_dtypes(exclude='number').columns.tolist()

numeric_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale', StandardScaler())
])

categorical_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocess = ColumnTransformer([
    ('num', numeric_pipe, num_features),
    ('cat', categorical_pipe, cat_features)
])

st.write('The settings start at the best values that GridSearchCV found in the notebook. '
         f"With all {len(X_train):,} training rows (the last value of the slider), Linear Regression, KNN, Decision Tree and XGBoost "
         'give the same validation results as the notebook. Random Forest is limited to 100 trees and depth 20 here '
         '(the best forest in the notebook had no depth limit), because bigger forests need more memory than the free server has.')

model_name = st.selectbox('Model', ['Linear Regression', 'KNN', 'Decision Tree', 'Random Forest', 'XGBoost'])
n_rows = st.select_slider('Number of training rows', [2000, 5000, 10000, 20000, 30000, len(X_train)], value=10000)

if model_name == 'Linear Regression':
    model = LinearRegression()
elif model_name == 'KNN':
    k = st.slider('n_neighbors', 1, 50, 11)
    weights = st.selectbox('weights', ['uniform', 'distance'], index=1)
    p = st.selectbox('p (1 = Manhattan distance, 2 = Euclidean distance)', [1, 2])
    example = st.number_input('Example listing (row of the validation set)', 0, len(X_val) - 1, 0)
    model = KNeighborsRegressor(n_neighbors=k, weights=weights, p=p)
elif model_name == 'Decision Tree':
    depth = st.slider('max_depth', 2, 30, 15)
    leaf = st.slider('min_samples_leaf', 1, 50, 30)
    model = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=42)
elif model_name == 'Random Forest':
    trees = st.slider('n_estimators', 20, 100, 100, 10)
    depth = st.slider('max_depth', 2, 20, 20)
    example = st.number_input('Example listing (row of the validation set)', 0, len(X_val) - 1, 0)
    model = RandomForestRegressor(n_estimators=trees, max_depth=depth, random_state=42, n_jobs=-1)
else:
    trees = st.slider('n_estimators', 100, 800, 600, 100)
    depth = st.slider('max_depth', 2, 10, 8)
    rate = st.selectbox('learning_rate', [0.01, 0.05, 0.1, 0.3], index=1)
    model = XGBRegressor(n_estimators=trees, max_depth=depth, learning_rate=rate, random_state=42)

settings = model_name + str(n_rows) + str(model.get_params())

if st.button('Train model'):
    with st.spinner(f"Training {model_name} on {n_rows:,} rows..."):
        pipe = Pipeline([
            ('prep', preprocess),
            ('model', model)
        ])
        pipe.fit(X_train.head(n_rows), y_train.head(n_rows))
    st.session_state['pipe'] = pipe
    st.session_state['settings'] = settings

if 'pipe' in st.session_state and st.session_state['settings'] != settings:
    st.info('The settings have changed. Click Train model to see the new results.')

if 'pipe' in st.session_state and st.session_state['settings'] == settings:
    pipe = st.session_state['pipe']
    actual = np.exp(y_val)
    pred = np.exp(pipe.predict(X_val))

    c1, c2, c3 = st.columns(3)
    c1.metric('R2', round(r2_score(actual, pred), 3))
    c2.metric('MAE', f"£{mean_absolute_error(actual, pred):,.2f}")
    c3.metric('RMSE', f"£{np.sqrt(mean_squared_error(actual, pred)):,.2f}")

    result = pd.DataFrame({'Actual': actual, 'Predicted': pred})
    fig = px.scatter(result.sample(2000, random_state=42), x='Actual', y='Predicted', opacity=0.4, title='Actual vs Predicted (validation set)')
    fig.add_shape(type='line', x0=0, y0=0, x1=1300, y1=1300, line=dict(color='#8a99a8', dash='dash'))
    st.plotly_chart(fig)

    st.subheader('How ' + model_name + ' makes its prediction')
    prep = pipe.named_steps['prep']
    fitted = pipe.named_steps['model']
    names = pd.Series(prep.get_feature_names_out()).str.replace('num__', '').str.replace('cat__', '')

    if model_name == 'Linear Regression':
        coef = pd.Series(fitted.coef_, index=names)
        top = coef[coef.abs().sort_values(ascending=False).index[:15]].sort_values()
        fig = px.bar(x=top.values, y=top.index, orientation='h', color=np.where(top.values > 0, 'Raises price', 'Lowers price'),
                     color_discrete_map={'Raises price': '#c98500', 'Lowers price': '#3987e5'},
                     labels={'x': 'Coefficient (effect on log price)', 'y': '', 'color': ''},
                     title='15 largest coefficients')
        st.plotly_chart(fig)
        st.write('The model adds up feature × coefficient. Positive bars raise the price, negative bars lower it. '
                 'Numeric features are scaled, so their bars can be compared. A category bar (room type, borough, property type) '
                 'only makes sense compared with the other categories of the same feature.')

    elif model_name == 'KNN':
        row = X_val.iloc[[example]]
        dist, idx = fitted.kneighbors(prep.transform(row))
        neighbours = X_train.head(n_rows).iloc[idx[0]].copy()
        neighbours['price'] = np.exp(y_train.head(n_rows).iloc[idx[0]]).round(0)
        neighbours['distance'] = dist[0].round(2)
        neighbours['neighbour'] = ['Neighbour ' + str(i + 1) for i in range(len(neighbours))]
        predicted = np.exp(pipe.predict(row)[0])
        real = np.exp(y_val.iloc[example])
        fig = px.bar(neighbours, x='neighbour', y='price', title='Prices of the ' + str(k) + ' most similar listings')
        fig.add_hline(y=predicted, line_dash='dash', line_color='#F2A93B', annotation_text=f"Prediction £{predicted:,.0f}")
        fig.add_hline(y=real, line_color='#3987e5', annotation_text=f"Actual £{real:,.0f}")
        st.plotly_chart(fig)
        st.write('The model finds the listings most similar to this one, using all features, and averages their log prices '
                 '(closer neighbours count more when weights = distance). Averaging log prices usually gives a lower value '
                 'than the simple average of the bars.')
        st.dataframe(neighbours[['neighbourhood_cleansed', 'room_type', 'accommodates', 'bedrooms', 'distance_centre', 'price', 'distance']])

    elif model_name == 'Decision Tree':
        fig, ax = plt.subplots(figsize=(14, 6))
        plot_tree(fitted, max_depth=2, feature_names=names, impurity=False, filled=True, rounded=True, fontsize=11, ax=ax)
        st.pyplot(fig)
        st.write('The first 3 levels of the tree. Each box asks one yes/no question; left is yes, right is no. '
                 'samples = number of listings, value = their average log price (for example 5.0 is about £148). '
                 'Numeric features are scaled, so a rule like distance_centre <= -0.56 means closer to the centre than average.')

    elif model_name == 'Random Forest':
        row = X_val.iloc[[example]]
        tree_prices = np.exp([tree.predict(prep.transform(row))[0] for tree in fitted.estimators_])
        predicted = np.exp(pipe.predict(row)[0])
        real = np.exp(y_val.iloc[example])
        fig = px.histogram(x=tree_prices, nbins=20, labels={'x': 'Prediction of one tree (£)'},
                           title='Predictions of the ' + str(trees) + ' trees for one listing')
        fig.add_vline(x=predicted, line_dash='dash', line_color='#F2A93B', annotation_text=f"Forest £{predicted:,.0f}")
        fig.add_vline(x=real, line_color='#3987e5', annotation_text=f"Actual £{real:,.0f}")
        st.plotly_chart(fig)
        st.write('Each tree is trained on a different random sample of listings, so the trees disagree. '
                 'The forest averages their log predictions, which is more stable than any single tree.')

    else:
        X_val_prepared = prep.transform(X_val)
        steps = list(range(10, trees + 1, 10))
        errors = [mean_absolute_error(actual, np.exp(fitted.predict(X_val_prepared, iteration_range=(0, s)))) for s in steps]
        fig = px.line(x=steps, y=errors, markers=True, labels={'x': 'Number of trees', 'y': 'Validation MAE (£)'},
                      title='Error as trees are added')
        st.plotly_chart(fig)
        st.write('XGBoost adds trees one after another. Each new tree corrects the errors of the trees before it, '
                 'so the error falls quickly at first and then levels off. If it starts rising again, the model is overfitting.')
