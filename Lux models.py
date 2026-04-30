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

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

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

# Doing simple time conversion
suck_it["hour"] = suck_it["Time"].dt.hour
suck_it["day_of_week"] = suck_it["Time"].dt.dayofweek
suck_it["is_weekend"] = suck_it["day_of_week"] >= 5
suck_it["date"] = suck_it["Time"].dt.date

# Makes the API calls simplier
suck_it["lat_round"] = suck_it["Latitude"].astype(float).round(2)
suck_it["lon_round"] = suck_it["Longitude"].astype(float).round(2)

locations = suck_it[["lat_round", "lon_round"]].drop_duplicates()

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
# Setting the targets
#
#=====================================================#

# Why don't I make bins and a classifier?
suck_it_weather["Traffic_Status"] = pd.cut(
    suck_it_weather["Avg_Vehicle_Speed"],
    bins=[0, 20, 40, 60, 200],
    labels=["jam", "heavy", "moderate", "free"]
)

suck_it["Avg_Vehicle_Speed"].describe()

print(suck_it_weather.isna().sum())

# 
