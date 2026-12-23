# Data

**Source:** [NYC Taxi Trip Duration (Kaggle)](https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data), 1,458,644 taxi trips from January to June 2016. Weather comes from NOAA (LaGuardia Airport) and zones from the NYC Taxi and Limousine Commission.

**Prepared data (43 MB):** [NYC_Prepared_Data_300K.zip on Google Drive](https://drive.google.com/file/d/1-vox0HBSlA6OReXWMTa0awUYYyC5CeQ5/view)

The archive is too large for a browser upload to GitHub, so it is kept on Drive. Download it and put it next to the notebook you want to run. Do not extract it.

| Split | Period | Trips |
|---|---|---:|
| Training | January to April | 200,000 |
| Validation | May | 50,000 |
| Final test | June | 50,000 |

- **Target:** `trip_duration`, in seconds.
- **Features:** 64 columns, described in [NYC_64_Features.csv](NYC_64_Features.csv).
- **How it was made:** [00_data_preparation.ipynb](../notebooks/00_data_preparation.ipynb).
