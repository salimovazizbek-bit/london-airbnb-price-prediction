# London Airbnb Price Prediction

Coursework 1 for 6COSC017C-n Machine Learning and Data Analytics.

The project predicts the nightly price of Airbnb listings in London. Five models are compared: Linear Regression, KNN, Decision Tree, Random Forest and XGBoost.

**Deployed app:** https://airbnb-london-price-2026.streamlit.app

## Data

Inside Airbnb, London detailed listings: https://insideairbnb.com/get-the-data/ (London, `listings.csv.gz`). Licence: CC BY 4.0.

The raw file is too big for GitHub. Download it, unzip it and save it as `data/listings.csv`.
The cleaned file `data/listings_clean.csv` is created by the notebook and is used by the app.

## Files

- `airbnb_price_prediction.ipynb` - data loading, EDA, data preparation, model training and evaluation
- `app.py` and `pages/` - Streamlit app
- `models/` - saved best model and result tables
- `figures/` - figures from the notebook
- `requirements.txt` - libraries with versions
- `Dockerfile` - container for the app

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

## Run with Docker

```
docker build -t airbnb-price .
docker run -p 8501:8501 airbnb-price
```

## License

MIT