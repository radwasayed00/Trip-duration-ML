# Taxi trip duration app

A simple screen for the final XGBoost model. Pick two areas, a date, a time and the weather, and it predicts the trip duration. Dates outside January to June 2016 use the usual temperature of the month and the usual 2016 traffic.

## Run it in Colab
Open `notebooks/08_gui.ipynb`, choose **Runtime > Run all**, and select `NYC_Taxi_App.zip` when asked (a ZIP of this `app` folder). The app opens under the last cell, with a link you can share. The link works only while the notebook is running.

## Run it on a computer
```
cd app
pip install -r requirements.txt
python app.py
```
Then open the address it prints. xgboost 3.1 or newer is required.

## Files
| File | What it does |
|---|---|
| `app.py` | The screen |
| `predictor.py` | Turns the choices into the 64 features and predicts |
| `assets/` | The model, fitted scaling, traffic table, 2016 weather and taxi zones |
| `build_app_data.py` | How `assets/` was made. Not needed to run the app |

The app was checked on all 300,000 project rides: its 64 features are identical to the shared data, and its May and June predictions match the saved ones.
