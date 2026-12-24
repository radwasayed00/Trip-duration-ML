# NYC Taxi Trip Duration Prediction

Predicting how long a New York taxi trip will take, using only what is known at pickup.

**Final model: XGBoost.** On June 2016, a month it had never seen:

| RMSE | R² | Models compared |
|:---:|:---:|:---:|
| **323 seconds** | **0.789** | **7** |

## Contents

[Results](#results) · [Data](#data) · [Pipeline](#pipeline) · [Repository](#repository) · [How to run](#how-to-run) · [App](#app) · [Limitations](#limitations) · [Team](#team)

## Results

May 2016 validation results, ordered from best to worst. RMSE is the typical prediction error in seconds, with large misses counting more (lower is better). R² is the share of variation in trip duration that the model explains (higher is better).

| Model | MSE | RMSE (s) | R² | Training R² |
|---|---:|---:|---:|---:|
| **XGBoost** | **106,195** | **325.9** | **0.786** | 0.816 |
| Random Forest | 112,598 | 335.6 | 0.773 | 0.844 |
| Bagging | 112,896 | 336.0 | 0.773 | 0.855 |
| Decision Tree | 127,288 | 356.8 | 0.744 | 0.771 |
| Multiple Linear Regression | 149,003 | 386.0 | 0.700 | 0.711 |
| SVR (linear) | 156,624 | 395.8 | 0.684 | 0.707 |
| Simple Linear Regression | 205,613 | 453.4 | 0.586 | 0.606 |

All models use the same trips and 64 features, except simple linear regression, which uses distance only.

**Why XGBoost:** it had the lowest error on May, a smaller training-to-May gap than Random Forest and Bagging, and the best result in every week of May and every trip-length group.

**Final June test:** MSE 104,560, RMSE 323.4 s, R² 0.789. The model was not changed after this test.

## Data

**Source:** [NYC Taxi Trip Duration (Kaggle)](https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data), combined with NOAA weather and NYC taxi zones. The prepared data is linked in [data/README.md](data/README.md).

The raw data has 1,458,644 trips, and 1,443,519 remain after cleaning.

| Step | What was done |
|---|---|
| Missing values | None in the raw file. Gaps in added features are filled with the training median |
| Duplicates | No fully repeated rows. Removed 7 trips saved under a second ID |
| Outliers | Removed trips under 1 minute or over 3 hours, impossible speeds and points outside the city |
| Encoding | One-hot encoding for 5 categorical fields |
| Scaling | Standardization for 26 numeric fields |

| Split | Period (2016) | Trips |
|---|---|---:|
| Training and tuning | January to April | 200,000 |
| Model comparison | May | 50,000 |
| Final test | June | 50,000 |

## Pipeline

1. **Clean:** remove duplicates and invalid trips.
2. **Enrich:** add weather, taxi zones and past traffic.
3. **Split:** separate the data by time and take a sample.
4. **Prepare:** encode categories and scale numbers.
5. **Train:** train and tune models on January to April.
6. **Compare:** pick the best model using May.
7. **Test:** test it once on June.
8. **Use:** predict new trips in the app.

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

Other folders: `app/` (the app), `src/` (shared feature code) and `results/` (tables and charts).

## How to run

1. Install the libraries: `pip install -r requirements.txt`
2. Download the prepared data using the link in [data/README.md](data/README.md). Do not extract it.
3. Open a notebook in Colab or Jupyter, with the data ZIP and `src/features.py` beside it.

**Note:** the saved SVR and decision tree models need scikit-learn 1.6.1 to load. The XGBoost model loads with the versions in `requirements.txt`.

## App

Choose two areas, a date, a time and the weather, and the app predicts the trip duration with the final XGBoost model. It fills in distance, past traffic and the recorded 2016 weather itself. A second screen compares predictions with real June trips.

- **On a computer:** `cd app`, then `pip install -r requirements.txt`, then `python app.py`
- **In Colab:** see [app/README.md](app/README.md)

## Limitations

- Accidents, closures and detours are not in the data, so very long trips are underestimated.
- The data covers January to June 2016 only.
- The full SVR is linear. Other kernels were compared only on a small sample.

## Team

| Member | Model | Also responsible for |
|---|---|---|
| Member 1 | Linear Regression | Data cleaning: missing values, duplicates and invalid trips |
| Member 2 | SVR | Encoding and scaling |
| Member 3 | Decision Tree | Features: distance, time, weather and traffic |
| Member 4 | Bagging | Time-based data split |
| Member 5 | Random Forest | Evaluation: MSE, RMSE and R² for all models |
| Member 6 | XGBoost | Model selection and the final June test |
