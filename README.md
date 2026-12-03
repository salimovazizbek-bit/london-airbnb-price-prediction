# London Airbnb Price Prediction

Coursework 1 for 6COSC017C-n Machine Learning and Data Analytics.

The project predicts the nightly price of Airbnb listings in London. Five models are compared: Linear Regression, KNN, Decision Tree, Random Forest and XGBoost. XGBoost had the lowest error and is used in the app.

**Deployed app:** https://airbnb-london-price-2026.streamlit.app

## Data

Inside Airbnb, London detailed listings (`listings.csv.gz`), scraped between 18 and 23 September 2026 (see the `last_scraped` column): https://insideairbnb.com/get-the-data/. Licence: CC BY 4.0.

The raw file is too big for GitHub. Download it, unzip it and save it as `data/listings.csv`. Inside Airbnb updates the London data every few months, so a newer file will give slightly different results. The file used here is included in the coursework submission.

The cleaned file `data/listings_clean.csv` is created by the notebook and is used by the app.

## Files

- `airbnb_price_prediction.ipynb` - data loading, EDA, data preparation, model training and evaluation
- `app.py` - Streamlit app menu
- `home.py` and `app_pages/` - pages of the app
- `utils.py` - loading the data and the model, and the train/validation/test split, shared by the pages
- `tests/` - automated tests of the app
- `.streamlit/config.toml` - app theme
- `models/` - saved best model and result tables
- `figures/` - figures from the notebook
- `requirements.txt` - libraries with versions
- `Dockerfile` and `.dockerignore` - container for the app

## App pages

- Data exploration - summary statistics, distributions, prices by category and a correlation matrix
- Preprocessing - missing values, outliers (IQR method) and scaling
- Model training - train any of the five models with your own settings and see how it makes its predictions
- Evaluation - compare the models, see where the final model makes bigger errors and which features matter
- Dashboard - map of London listings with filters for room type, borough and price
- Price prediction - estimate the nightly price of a listing

## Results

The data was split into training (41,507 listings), validation (8,894) and test (8,895) sets. XGBoost had the lowest MAE on the validation set, so it was chosen as the final model. Results on the test set:

| Model | R2 | MAE (£) | RMSE (£) | MAPE (%) |
|---|---|---|---|---|
| Linear Regression | 0.600 | 62.98 | 112.93 | 28.69 |
| KNN | 0.651 | 58.45 | 105.62 | 26.98 |
| Decision Tree | 0.607 | 63.32 | 111.95 | 28.93 |
| Random Forest | 0.688 | 54.30 | 99.76 | 24.74 |
| XGBoost | 0.725 | 50.98 | 93.72 | 23.09 |

Robustness checks (notebook section 5.6):

- Split by host: many hosts own several similar flats. When every host is only in one set, XGBoost's test MAE rises from £50.98 to about £54, and it is still the best model.
- When the outlier limits and the top 10 property types are worked out on 70% of the data only, the limits barely change and the property types are the same.
- Without the availability and review features, XGBoost's test MAE rises to about £55, so these features were kept.
- Predictions of log price give typical (median) prices. Multiplying by a correction factor fixes the average but makes the MAE worse, so it was not used.

## Setup

Python 3.13 was used.

```
git clone https://github.com/salimovazizbek-bit/london-airbnb-price-prediction.git
cd london-airbnb-price-prediction
python -m venv .venv
.venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Run the notebook

```
jupyter notebook airbnb_price_prediction.ipynb
```

Run all cells (Kernel > Restart Kernel and Run All Cells). It takes about 20-30 minutes because of the grid search.

## Run the app

```
streamlit run app.py
```

## Run the tests

From the project folder:

```
python -m pytest
```

## Run with Docker

```
docker build -t airbnb-price .
docker run -p 8501:8501 airbnb-price
```

## Reproducibility

- All library versions are fixed in `requirements.txt`.
- Random states are fixed (42), so the notebook gives the same results every time it is run on the same computer. Random Forest and the default Decision Tree can differ in the second decimal place between Windows and Linux.
- The app can be run in a container with the `Dockerfile`.
- The app has automated tests (`python -m pytest`).

## License

MIT
