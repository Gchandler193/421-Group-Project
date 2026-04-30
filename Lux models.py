# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 18:44:16 2026

@author: Gordon
"""

import numpy as np  
import pandas as pd  
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression
import requests

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from sklearn.model_selection import TimeSeriesSplit

# Okay fuck this shit, this project, and this scope. I am using Luxemburg A1 data

# I don't care anymore

# Executive Decision :
# I can use the GOVERNMENT official dataset and API!!! So fuck this all.
# Fuck Richmond. The data is behind a paywall and got screwed up so IDC
# Doing this my way since I am the one who has coded this for the past 4 days. 

# Going to use Meteo for the weather data and compare it to conditions

suck_it = pd.read_csv("datexDataA1.csv", sep=";")


# Fixing the time
suck_it["Time"] = pd.to_datetime(
    suck_it["Time"],
    utc=True,
    errors="coerce"
).dt.tz_convert("Europe/Luxembourg")

# Cleaning it up
suck_it = suck_it.dropna(subset=["Avg_Vehicle_Speed","Time"])

# Checking the 0 speeds
suck_it[suck_it["Avg_Vehicle_Speed"] == 0][
    ["Avg_Vehicle_Speed", "Vehicle_Flow_Rate", "Traffic_Concentration", "Traffic_Status"]
].value_counts()
# Looks like bad data so
suck_it = suck_it[
    (suck_it["Avg_Vehicle_Speed"] > 0)
]

# Sorting the values
suck_it = suck_it.sort_values("Time")

# Doing simple time conversion
suck_it["hour"] = suck_it["Time"].dt.hour
suck_it["day_of_week"] = suck_it["Time"].dt.dayofweek
suck_it["is_weekend"] = suck_it["day_of_week"] >= 5
suck_it["date"] = suck_it["Time"].dt.date

# Makes the API calls simplier
suck_it["lat_round"] = suck_it["Latitude"].astype(float).round(2)
suck_it["lon_round"] = suck_it["Longitude"].astype(float).round(2)

locations = suck_it[["lat_round", "lon_round"]].drop_duplicates()

suck_it["Traffic_Status"].value_counts()
# around 0.5% is impossible or unknown so we can cut them

suck_it = suck_it[~suck_it["Traffic_Status"].isin(["unknown", "impossible", "low"])]

#=========================================#
#
# The Weather data input
#
#=========================================#

weather_frames = []
sun_frames = []

start_date = suck_it["Time"].min().date()
end_date = suck_it["Time"].max().date()

for _, row in locations.iterrows():

    lat = row["lat_round"]
    lon = row["lon_round"]

    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly=temperature_2m,relative_humidity_2m,"
        f"windspeed_10m,precipitation,surface_pressure,weathercode"
        f"&daily=sunrise,sunset"
    )

    data = requests.get(url).json()
    df = pd.DataFrame(data["hourly"])

    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert("Europe/Luxembourg")
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour

    df["lat_round"] = lat
    df["lon_round"] = lon

    weather_frames.append(df)
    
    # =================
    # DAILY SUN DATA
    # =================
    sun_df = pd.DataFrame(data["daily"])
    
    sun_df["date"] = pd.to_datetime(sun_df["time"]).dt.date
    
    # 🔥 FIX: make tz-aware to match traffic time
    sun_df["sunrise"] = pd.to_datetime(sun_df["sunrise"], utc=True).dt.tz_convert("Europe/Luxembourg")
    sun_df["sunset"]  = pd.to_datetime(sun_df["sunset"],  utc=True).dt.tz_convert("Europe/Luxembourg")
    
    sun_df["lat_round"] = lat
    sun_df["lon_round"] = lon
    
    sun_frames.append(sun_df)

# Combine all locations
weather_api = pd.concat(weather_frames, ignore_index=True)
sun = pd.concat(sun_frames, ignore_index=True)
    
def decode_weather(code):
    if code == 0:
        return "clear"
    elif code <= 3:
        return "cloudy"
    elif 51 <= code <= 67:
        return "rain"
    elif 71 <= code <= 86:
        return "snow"
    elif code >= 95:
        return "storm"
    else:
        return "other"

weather_api["condition"] = weather_api["weathercode"].apply(decode_weather)

# FIXING THE UNITS AHHHH
weather_api["Temperature(F)"] = weather_api["temperature_2m"] * 9/5 + 32
weather_api["Wind_Speed(mph)"] = weather_api["windspeed_10m"] * 0.621371
weather_api["Pressure(in)"] = weather_api["surface_pressure"] * 0.02953
weather_api["Humidity(%)"] = weather_api["relative_humidity_2m"]
weather_api["Precipitation(in)"] = weather_api["precipitation"] * 0.0393701
    
weather_api = weather_api.drop(columns=[
    "temperature_2m","windspeed_10m",
    "surface_pressure",
    "relative_humidity_2m"])

suck_it = suck_it.merge(
    sun[["date", "sunrise", "sunset", "lat_round", "lon_round"]], 
    on=["date", "lat_round", "lon_round"], 
    how="left")

#===================================#
#
#  Day/Night thingy. Cuz seeing matters
#
#===================================#

suck_it["is_night"] = (
    (suck_it["Time"] < suck_it["sunrise"]) |
    (suck_it["Time"] > suck_it["sunset"])
).astype(int)

suck_it["Sunrise_Sunset"] = np.where(
    suck_it["is_night"] == 1,
    "Night",
    "Day"
)

suck_it = suck_it.drop(columns=["sunrise", "sunset", "is_night"])

suck_it_weather = suck_it.merge(
    weather_api,
    on=["date", "hour", "lat_round", "lon_round"],
    how="left"
)

#=====================================================#
#
# Playing with the data
#
#=====================================================#

# Why don't I make bins and a classifier?
suck_it_weather["Traffic_Status2"] = pd.cut(
    suck_it_weather["Avg_Vehicle_Speed"],
    bins=[0, 20, 40, 60, 200],
    labels=["jam", "heavy", "moderate", "free"]
)

suck_it["Avg_Vehicle_Speed"].describe()

print(suck_it_weather.isna().sum())

# The speed limit on the A1 is 130

suck_it_weather["speed_diff"] = 130 - suck_it_weather["Avg_Vehicle_Speed"]

suck_it_weather["speed_limit"] = np.where(
    suck_it_weather["Avg_Vehicle_Speed"] < 80,
    90,
    130
)
suck_it_weather["speed_efficiency"] = suck_it_weather["Avg_Vehicle_Speed"] / suck_it_weather["speed_limit"]

suck_it_weather["Traffic_Efficiency"] = suck_it_weather["Avg_Vehicle_Speed"] / suck_it_weather["Vehicle_Flow_Rate"]

suck_it_weather["Traffic_Density"] = suck_it_weather["Vehicle_Flow_Rate"] / suck_it_weather["Avg_Vehicle_Speed"]

#=========================================================#
# Adding lag
#=========================================================#

suck_it_weather = suck_it_weather.sort_values(["Latitude", "Longitude", "Time"])

# Lag features
suck_it_weather["speed_lag1"] = suck_it_weather.groupby(
    ["Latitude", "Longitude"]
)["Avg_Vehicle_Speed"].shift(1)

suck_it_weather["speed_lag3"] = suck_it_weather.groupby(
    ["Latitude", "Longitude"]
)["Avg_Vehicle_Speed"].shift(3)

suck_it_weather["flow_lag1"] = suck_it_weather.groupby(
    ["Latitude", "Longitude"]
)["Vehicle_Flow_Rate"].shift(1)

# Rolling average
suck_it_weather["speed_roll3"] = suck_it_weather.groupby(
    ["Latitude", "Longitude"]
)["Avg_Vehicle_Speed"].rolling(3).mean().reset_index(level=[0,1], drop=True)

# Interaction
suck_it_weather["rain_x_flow"] = (
    suck_it_weather["Precipitation(in)"] * suck_it_weather["Vehicle_Flow_Rate"]
)

# =========================================
# TARGET (FUTURE PREDICTION)
# =========================================

suck_it_weather["target_speed"] = suck_it_weather.groupby(
    ["Latitude", "Longitude"]
)["Avg_Vehicle_Speed"].shift(-1)

# Drop NA from lag + target
suck_it_weather = suck_it_weather.dropna(subset=[
    "speed_lag1", "speed_lag3", "flow_lag1", "target_speed"
])

#===========================================================#
# Targets and modeling time
#===========================================================#

#suck_it_weather = suck_it_weather.sample(100000, random_state=42)

y = suck_it_weather["target_speed"]

features = [
    "Vehicle_Flow_Rate",
    "Traffic_Concentration",
    "Temperature(F)",
    "Wind_Speed(mph)",
    "Pressure(in)",
    "Humidity(%)",
    "Precipitation(in)",
    "hour",
    "day_of_week",
    "is_weekend",
    "lat_round",
    "lon_round",
    "speed_lag1",
    "speed_lag3",
    "flow_lag1",
    "speed_roll3",
    "rain_x_flow"
]

X = suck_it_weather[features]

models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
}

tscv = TimeSeriesSplit(n_splits=5)

results = {name: [] for name in models}

for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        results[name].append({
            "MAE": mean_absolute_error(y_test, preds),
            "R2": r2_score(y_test, preds)
        })


final_results = {}

for name, scores in results.items():
    final_results[name] = {
        "MAE": np.mean([s["MAE"] for s in scores]),
        "R2": np.mean([s["R2"] for s in scores])
    }

print(final_results)

#======================================================#
# Before lag and interaction added to the model
#======================================================#

#{'Linear Regression':  {'MAE': 12.205448067906701, 'R2': 0.20112014114662236}, 
#'Random Forest':       {'MAE': 9.287178836948069,  'R2': 0.43100293328901407}, 
#'XGBoost':             {'MAE': 8.32507525988336,   'R2': 0.6129011983571785}}

#======================================================#
# After lag and interaction added to the model
#======================================================#

# DO NOT DO IT! FUCKER TAKES HOURS!

# So running into a computational issue. These models take so damn long to run...longer than 40 mins...
# So Smaller Model....

suck_it_weather_smol = suck_it_weather.sample(75000, random_state=42)


models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=50,
        max_depth=10,
        n_jobs=-1,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42
    )
}

y = suck_it_weather_smol["target_speed"]

features = [
    "Vehicle_Flow_Rate",
    "Traffic_Concentration",
    "Temperature(F)",
    "Wind_Speed(mph)",
    "Pressure(in)",
    "Humidity(%)",
    "Precipitation(in)",
    "hour",
    "day_of_week",
    "is_weekend",
    "lat_round",
    "lon_round",
    "speed_lag1",
    "speed_lag3",
    "flow_lag1",
    "speed_roll3",
    "rain_x_flow"
]

X = suck_it_weather_smol[features]

tscv = TimeSeriesSplit(n_splits=5)

results = {name: [] for name in models}

for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        results[name].append({
            "MAE": mean_absolute_error(y_test, preds),
            "R2": r2_score(y_test, preds)
        })


final_results = {}

for name, scores in results.items():
    final_results[name] = {
        "MAE": np.mean([s["MAE"] for s in scores]),
        "R2": np.mean([s["R2"] for s in scores])
    }

print(final_results)

# {'Linear Regression': {'MAE': np.float64(4.979187148989871), 'R2': np.float64(0.8267327626099492)}, 
#'Random Forest':       {'MAE': np.float64(5.029441571233305), 'R2': np.float64(0.8249475229821762)}, 
#'XGBoost':             {'MAE': np.float64(5.085285358215332), 'R2': np.float64(0.8265166351520369)}}

# Looking at the models
# ================================
# PICK BEST MODEL
# ================================

best_model_name = min(final_results, key=lambda x: final_results[x]["MAE"])
print("Best model:", best_model_name)

best_model = models[best_model_name]

# ================================
# TRAIN FINAL MODEL
# ================================

best_model.fit(X, y)

# ================================
# Importance
# ================================

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(importance)

# Best model: Linear Regression
# speed_roll3              0.469184
# Traffic_Concentration    0.181023
# speed_lag3               0.168755
# lat_round                0.069763
# speed_lag1               0.037863
# hour                     0.028295
# lon_round                0.008789
# Vehicle_Flow_Rate        0.006796
# flow_lag1                0.005361
# day_of_week              0.003903
# Wind_Speed(mph)          0.003644
# Humidity(%)              0.003572
# Pressure(in)             0.003471
# Temperature(F)           0.003289
# rain_x_flow              0.003141
# Precipitation(in)        0.001907
# is_weekend               0.001243

# ================================
# SAVE MODEL
# ================================

import joblib

joblib.dump(best_model, "traffic_model.pkl")
joblib.dump(features, "features.pkl")

print("Model saved successfully!")

# ================================
# Looking at the weather effects
# ================================

features_no_weather = [
    "Vehicle_Flow_Rate",
    "Traffic_Concentration",
    "hour",
    "day_of_week",
    "speed_lag1",
    "speed_roll3",
    "flow_lag1"
]


models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=50,
        max_depth=10,
        n_jobs=-1,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42
    )
}



X = suck_it_weather_smol[features_no_weather]

tscv = TimeSeriesSplit(n_splits=5)

results = {name: [] for name in models}

for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        results[name].append({
            "MAE": mean_absolute_error(y_test, preds),
            "R2": r2_score(y_test, preds)
        })


final_results = {}

for name, scores in results.items():
    final_results[name] = {
        "MAE": np.mean([s["MAE"] for s in scores]),
        "R2": np.mean([s["R2"] for s in scores])
    }

print(final_results)

#Linear Regression': {'MAE': np.float64(4.979187148989871), 'R2': np.float64(0.8267327626099492)}
#Linear Regression': {'MAE': np.float64(4.974156964272138), 'R2': np.float64(0.8263791842478806)}

print(0.8267327626099492-0.8263791842478806)
#0.00035357836206861837 difference in the R2 between the weather and not weather.

plt.scatter(y_test, preds)

#=========================================#
# Printing the model

model = best_model

lin = model.named_steps["model"]
scaler = model.named_steps["scaler"]

coeffs = lin.coef_
intercept = lin.intercept_

for feature, coef in zip(features, coeffs):
    print(f"{feature}: {coef}")

print("Intercept:", intercept)

# KEEP IN MIND IT IS ALL SCALED
# Vehicle_Flow_Rate:        -2.437538097273644
# Traffic_Concentration:    -0.6344055416283649
# Temperature(F):           0.14845498166298124
# Wind_Speed(mph):          -0.1221903615527635
# Pressure(in):             -0.08091591511180626
# Humidity(%):              -0.015523054836122138
# Precipitation(in):        0.007324618683490611
# hour:                     0.30481780231150307
# day_of_week:              -0.01881197134258432
# is_weekend:               0.102766976131175
# lat_round:                -0.3028062797246892
# lon_round:                -0.0015931444999691808
# speed_lag1:               -10.450120239388609
# speed_lag3:               0.2830887791939524
# flow_lag1:                2.3395582464112006
# speed_roll3:              25.61715023082419
# rain_x_flow:              -0.13204870375147332
# Intercept:                107.02674666666667

# UNSCALED VERSION

means = scaler.mean_
scales = scaler.scale_

real_coeffs = coeffs / scales
real_intercept = intercept - sum((coeffs * means) / scales)

for feature, coef in zip(features, real_coeffs):
    print(f"{feature}: {coef}")

print("Intercept:", real_intercept)

# Vehicle_Flow_Rate:        -0.0024218440452515783
# Traffic_Concentration:    -0.17374936406978492
# Temperature(F):           0.024129355359653517
# Wind_Speed(mph):          -0.024998901774324428
# Pressure(in):             -0.20843396831176533
# Humidity(%):              -0.0022319982903438204
# Precipitation(in):        0.5589020267819332
# hour:                     0.043991395925385056
# day_of_week:              -0.009548493370031462
# is_weekend:               0.23048097828296837
# lat_round:                -7.752600067974428
# lon_round:                -0.014607518263802924
# speed_lag1:               -0.5842490262793516
# speed_lag3:               0.0157495304515809
# flow_lag1:                0.002324485465318266
# speed_roll3:              1.4876539470716055
# rain_x_flow:              -0.0060139388169039515
# Intercept:                399.09875569958274















