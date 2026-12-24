# NYC Taxi Trip Duration Prediction

Predict how long a New York taxi trip will take, in seconds, using only what is known at pickup. This is a **regression** problem. The final model is **XGBoost**, with **R² = 0.789** and **RMSE = 323 seconds** on June, a month it had never seen.

## Pipeline

```mermaid
flowchart TD
    A[Raw data: 1,458,644 trips] --> B[Cleaning: 1,443,519 trips left]
    B --> C[Add weather, taxi zones and past traffic]
    C --> D[Split by time, 300,000 trips sampled]
    D --> E[Encoding and scaling: 64 features]
    E --> F[Train the models on January to April]
    F --> G[GridSearchCV on January to April]
    G --> H[Compare all models on May]
    H --> I[Choose XGBoost]
    I --> J[Test once on June]
    J --> K[App: predict a new trip]
```

## Data

- **Source:** [NYC Taxi Trip Duration, Kaggle](https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data), with NOAA weather and NYC taxi zones.
- **Prepared data:** download link in [data/README.md](data/README.md).

| Step | What was done |
|---|---|
| Missing values | Checked. The raw file has none. Gaps in the features are filled with the training median |
| Duplicates | No fully repeated rows. 7 trips saved under a second ID were removed |
| Outliers | Removed trips under 1 minute or over 3 hours, impossible speeds, and points outside the city |
| Class balancing | Not applicable: the target is a number, not a class. Its long tail was checked with a log transform |
| Encoding | One-hot encoding for 5 categorical fields |
| Scaling | Standardization for 26 numeric fields |

| Split | Period | Trips |
|---|---|---:|
| Training and tuning | January to April 2016 | 200,000 |
| Model comparison | May 2016 | 50,000 |
| Final test | June 2016 | 50,000 |

## Results

All models use the same trips and the same 64 features, except simple linear regression, which uses distance only. The table shows the May results after tuning.

| Model | MSE | RMSE (s) | R² | Training R² |
|---|---:|---:|---:|---:|
| **XGBoost** | **106,195** | **325.9** | **0.786** | 0.816 |
| Random Forest | 112,598 | 335.6 | 0.773 | 0.844 |
| Bagging | 112,896 | 336.0 | 0.773 | 0.855 |
| Decision Tree | 127,288 | 356.8 | 0.744 | 0.771 |
| Multiple Linear Regression | 149,003 | 386.0 | 0.700 | 0.711 |
| SVR (linear) | 156,624 | 395.8 | 0.684 | 0.707 |
| Simple Linear Regression | 205,613 | 453.4 | 0.586 | 0.606 |

**Why XGBoost:** it has the lowest error on May, a smaller gap between training and May than Random Forest and Bagging, and the best result in every week of May and every trip-length group.

**Final test on June:** MSE 104,560, RMSE 323.4 s, R² 0.789. The model was not changed after this test.

## Repository

| Notebook | Content |
|---|---|
| [00_data_preparation](notebooks/00_data_preparation.ipynb) | Cleaning, features, split, encoding and scaling |
| [01_linear_regression](notebooks/01_linear_regression.ipynb) | Simple and multiple linear regression |
| [02_svr](notebooks/02_svr.ipynb) | Kernel comparison and tuned linear SVR |
| [03_decision_tree](notebooks/03_decision_tree.ipynb) | Default and tuned decision tree |
| [04_bagging](notebooks/04_bagging.ipynb) | Default and tuned bagging |
| [05_random_forest](notebooks/05_random_forest.ipynb) | Default and tuned random forest |
| [06_xgboost](notebooks/06_xgboost.ipynb) | Default and tuned XGBoost |
| [07_model_comparison](notebooks/07_model_comparison.ipynb) | Comparison, model choice and June test |
| [08_gui](notebooks/08_gui.ipynb) | Opens the app in Colab |

`app/` holds the app. `src/` holds the shared feature code. `results/` holds the tables and charts of each model.

## How to run

1. Install the libraries: `pip install -r requirements.txt`
2. Download the prepared data from the link in [data/README.md](data/README.md). Do not extract it.
3. Open a notebook in Colab or Jupyter and place the data ZIP and `src/features.py` beside it.

The saved SVR and decision tree models were created with scikit-learn 1.6.1 and need that version to load. The XGBoost model loads with the versions in `requirements.txt`.

## App (GUI)

![The app](results/gui/01_predict.png)

Pick two areas, a date, a time and the weather, and the app predicts the trip duration with the final XGBoost model. It fills in distance, past traffic and the recorded 2016 weather by itself. A second screen compares predictions with real June trips.

To run it on a computer: `cd app`, then `pip install -r requirements.txt`, then `python app.py`. To run it in Colab, see [app/README.md](app/README.md).

## Limits

- Accidents, closures and detours are not in the data, so very long trips are underestimated.
- The data covers January to June 2016 only.
- The full SVR is linear. Other kernels were compared only on a small sample.

## Team

| Name | Part |
|---|---|
| | |
| | |
| | |
| | |
| | |
| | |
