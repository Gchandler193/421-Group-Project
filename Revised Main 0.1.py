# -*- coding: utf-8 -*-
"""
Created on Sun Apr 26 14:04:04 2026

@author: Gordon, Michelle, Pranav
"""

# -*- coding: utf-8 -*-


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

# Reading in the datasets
traffic = pd.read_csv("US_Accidents_March23_VA_RVA.csv")


print(traffic.head())


# ----- TRAFFIC DATA -----

# Convert timestamp column into real datetime values
traffic["Start_Time"] = pd.to_datetime(traffic["Start_Time"], errors="coerce")

# Removes rows where the timestamp is missing
traffic = traffic.dropna(subset=['Start_Time'])

# Removing the extra columns

traffic = traffic.drop(columns=[
    "Amenity", "Bump", "Crossing", "Give_Way", "Junction","No_Exit",
    "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming",
    "Traffic_Signal", "Turning_Loop", "Civil_Twilight",
    "Nautical_Twilight", "Astronomical_Twilight", "ID", "Source",
    "Severity", "End_Time", "End_Lat", "End_Lng", "Distance(mi)",
    "Description", "City", "State", "Zipcode", "Country",
    "Timezone", "Airport_Code"
])

# Keep only Richmond County

accidents = traffic[traffic["County"] == "Richmond City"]

# Removing all NAs 

weather_cols = [
    "Precipitation(in)", "Wind_Speed(mph)", "Humidity(%)",
    "Temperature(F)", "Wind_Chill(F)", "Pressure(in)", "Visibility(mi)",
    "Weather_Condition"
]


accidents = accidents.dropna(subset=weather_cols)

########################################################

# Setting up the case control so that we can have the other data

accidents["congestion"] = 1

non_accidents = accidents.copy()

non_accidents = non_accidents.drop(columns=weather_cols)

# Shift time (randomized)
non_accidents["Start_Time"] = non_accidents["Start_Time"] + pd.to_timedelta(
    np.random.randint(6, 72, size=len(non_accidents)), unit="h"
)

non_accidents["congestion"] = 0

#---------------------------------#
#
# Making the Time features stuff
#
#---------------------------------#

accidents["date"] = accidents["Start_Time"].dt.date
accidents["hour"] = accidents["Start_Time"].dt.hour

non_accidents["date"] = non_accidents["Start_Time"].dt.date
non_accidents["hour"] = non_accidents["Start_Time"].dt.hour

#---------------------------------#
#
# Better weather API pull
#
#---------------------------------#

lat = 37.5407  
lon = -77.4360

start_date = non_accidents["Start_Time"].min().date()
end_date   = non_accidents["Start_Time"].max().date()

url = (
    f"https://archive-api.open-meteo.com/v1/archive?"
    f"latitude={lat}&longitude={lon}"
    f"&start_date={start_date}&end_date={end_date}"
    f"&hourly=temperature_2m,relative_humidity_2m,"
    f"windspeed_10m,precipitation,surface_pressure,weathercode"
)

response = requests.get(url)
data = response.json()

weather_api = pd.DataFrame(data["hourly"])

#--------------------------#
#
# Fixng the Dumbass weather issue. So sick of this bullshit.
#
#--------------------------#

weather_api["time"] = pd.to_datetime(weather_api["time"])
weather_api["date"] = weather_api["time"].dt.date
weather_api["hour"] = weather_api["time"].dt.hour

# Need to rename this dumb shit 
weather_api = weather_api.rename(columns={
    "temperature_2m": "Temperature(F)",
    "relative_humidity_2m": "Humidity(%)",
    "windspeed_10m": "Wind_Speed(mph)",
    "precipitation": "Precipitation(in)",
    "surface_pressure": "Pressure(hPa)"
})

# FIXING THE UNITS AHHHH
weather_api["Temperature(F)"] = weather_api["Temperature(F)"] * 9/5 + 32
weather_api["Wind_Speed(mph)"] = weather_api["Wind_Speed(mph)"] * 0.621371

# -------------------------------
# WEATHER CODE → CONDITION
# -------------------------------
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



# -------------------------------#
#
# MERGING NOW BECAUSE ReAsOns
#
# -------------------------------#

non_accidents = pd.merge(
    non_accidents,
    weather_api[[
        "date", "hour",
        "Temperature(F)",
        "Humidity(%)",
        "Wind_Speed(mph)",
        "Precipitation(in)",
        "Pressure(hPa)",
        "condition"
    ]],
    on=["date", "hour"],
    how="left"
)

# Converting to inches ;)

non_accidents["Pressure(in)"] = non_accidents["Pressure(hPa)"] * 0.02953

non_accidents = non_accidents.drop(columns=["Pressure(hPa)"])

non_accidents["Weather_Condition"] = non_accidents["condition"]

non_accidents = non_accidents.drop(columns=["condition"])

# I FORGOT TO MERGE THE WEATHER WITH THE NEW STUFF. T.T

df = pd.concat([accidents, non_accidents], ignore_index=True)

print(df.isna().sum())

df["congestion"].value_counts()
# need this thingy. 
from sklearn.utils import resample

df_majority = df[df.congestion == 0]
df_minority = df[df.congestion == 1]

df_majority_downsampled = resample(
    df_majority,
    replace=False,
    n_samples=len(df_minority),
    random_state=42
)

df = pd.concat([df_minority, df_majority_downsampled])

###############################################################

# df = df.dropna(subset=weather_cols)

df["day_of_week"] = df["Start_Time"].dt.day_of_week

df["rush_hour"] = df["hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)

# -------------------------------
# SANITY CHECK - NULL
# -------------------------------
print(df.isna().sum())

print(df.groupby("congestion")[["Temperature(F)", "Humidity(%)"]].mean())

print(df["congestion"].value_counts())
# -------------------------------
# Defining our target- "CoNgEsTiOn"
# -------------------------------

y = df["congestion"]

X = df.drop(columns=[
    "congestion", "Start_Time", "date", "Start_Lat", "Start_Lng", "Street", 
    "County", "Weather_Timestamp", "Wind_Chill(F)", "Visibility(mi)" 
])

print(X.isna().sum())

X = X.select_dtypes(include=[np.number])

# -------------------------------
# Cross Validation time
# -------------------------------

kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# -------------------------------
# Models
# -------------------------------

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),
    
    "CART (Decision Tree)": DecisionTreeClassifier(random_state=42),
    
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ]),
    
    "Random Forest": RandomForestClassifier(random_state=42),
    
    "XGBoost": XGBClassifier(
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    )
}

# -------------------------------
# Run it all
# -------------------------------

results = {}

for name, model in models.items():
    cm_total = np.array([[0, 0], [0, 0]])
    acc_scores = []

    for train_idx, test_idx in kf.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        cm = confusion_matrix(y_test, y_pred)
        cm_total += cm

        acc_scores.append(accuracy_score(y_test, y_pred))

    results[name] = {
        "Mean Accuracy": np.mean(acc_scores),
        "Confusion Matrix": cm_total
    }

# -------------------------------
# Results
# -------------------------------

for name, res in results.items():
    print("\n========================")
    print(name)
    print("Mean Accuracy:", round(res["Mean Accuracy"], 4))
    print("Confusion Matrix:\n", res["Confusion Matrix"])

# ========================
# Logistic Regression
# Mean Accuracy: 0.6571
# Confusion Matrix:
#  [[11304  6183]
#  [ 5809 11678]]

# ========================
# CART (Decision Tree)
# Mean Accuracy: 0.9901
# Confusion Matrix:
#  [[17309   178]
#  [  167 17320]]

# ========================
# SVM
# Mean Accuracy: 0.7886
# Confusion Matrix:
#  [[13550  3937]
#  [ 3458 14029]]

# ========================
# Random Forest
# Mean Accuracy: 0.9668
# Confusion Matrix:
#  [[16861   626]
#  [  535 16952]]

# ========================
# XGBoost
# Mean Accuracy: 0.9933
# Confusion Matrix:
#  [[17305   182]
#  [   54 17433]]

#--------------------------------------------------------------------------

print(df.duplicated().sum())

print(df.groupby(["Start_Lat", "Start_Lng", "Start_Time"]).size().sort_values(ascending=False).head())

df.groupby("congestion")[["Temperature(F)", "Humidity(%)", "Wind_Speed(mph)"]].describe()

# Cart Won so let's see why
# Random Forest is good at showing better accuracy and importance

model = RandomForestClassifier().fit(X, y)
print(model.feature_importances_)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print(importance_df)

#              Feature  Importance
# 8        day_of_week    0.237201
# 3       Pressure(in)    0.161809
# 2        Humidity(%)    0.135251
# 1      Wind_Chill(F)    0.109273
# 0     Temperature(F)    0.107561
# 5    Wind_Speed(mph)    0.096821
# 7               hour    0.093602
# 4     Visibility(mi)    0.025620
# 6  Precipitation(in)    0.016589
# 9          rush_hour    0.016274

# The CART Decisions
# cart = DecisionTreeClassifier(random_state=42)
# cart.fit(X, y)

# from sklearn.tree import export_text

# print(export_text(cart, feature_names=list(X.columns)))

# cart.feature_importances_

df.groupby("day_of_week")["congestion"].mean().sort_values(ascending=False)

# day_of_week
# 0    0.773015
# 4    0.527015
# 1    0.511717
# 2    0.511354
# 3    0.501132
# 6    0.395215
# 5    0.267967
# Name: congestion, dtype: float64

# Looking for overfitting in the winning model...

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

train_acc = accuracy_score(y_train, model.predict(X_train))
test_acc = accuracy_score(y_test, model.predict(X_test))

print(train_acc, test_acc)

# 1.0 0.8025350233488993
# The 1 means overfit in the training, but 0.8 is not too bad in the testing

print(np.mean(acc_scores))
print(np.std(acc_scores))

# 0.6865568755903328
# 0.009584419582895432
# The small std means good performance across the fold

# Crap. It over fit...

# The decision tree exhibits mild overfitting, as indicated by perfect training accuracy compared to lower test accuracy. However, cross-validation results show low variance, suggesting the model generalizes consistently across different data splits.

# Random Forest Overfit Check

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

print("Train:", train_acc)
print("Test:", test_acc)

# CV Mean: 0.5963234377573461
# CV Std: 0.05096618010794763
# Also Overfitting

# XGBoosting overfit test

model = XGBClassifier(
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42)
model.fit(X_train, y_train)

print("Train:", model.score(X_train, y_train))
print("Test:", model.score(X_test, y_test))

# Train: 0.7847077564024016
# Test: 0.6682550271609644
# Slight overfitting, Adjustment made.

# Logistic Regression Overfit check

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

print("Train:", lr.score(X_train, y_train))
print("Test:", lr.score(X_test, y_test))

# Train: 0.5634930359841522
# Test: 0.5538930715715239
# Looks good! No Change Needed!

# SVM Overfitting check

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

svm = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC())
])

svm.fit(X_train, y_train)

print("Train:", accuracy_score(y_train, svm.predict(X_train)))
print("Test:", accuracy_score(y_test, svm.predict(X_test)))

# Train: 0.5915941673814483
# Test: 0.5542742780901554
# UNDERFITTING! OMG!
# Testing a correction...

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

svm_poly = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(kernel="poly", degree=3, C=10))
])

svm_poly.fit(X_train, y_train)

print("Train:", accuracy_score(y_train, svm_poly.predict(X_train)))
print("Test:", accuracy_score(y_test, svm_poly.predict(X_test)))

# Train: 0.5754196789609116
# Test: 0.5612312970551796
# It got worse so... SVM is not the correct model for this data...

# Trying to fix Overfitting

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),
    
    "CART (Decision Tree)": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42),
    
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=50, gamma=0.1))
    ]),
    
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10, random_state=42),
    
    "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
            )
}

# -------------------------------
# Run it all
# -------------------------------

results = {}

for name, model in models.items():
    cm_total = np.array([[0, 0], [0, 0]])
    acc_scores = []

    for train_idx, test_idx in kf.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        cm = confusion_matrix(y_test, y_pred)
        cm_total += cm

        acc_scores.append(accuracy_score(y_test, y_pred))

    results[name] = {
        "Mean Accuracy": np.mean(acc_scores),
        "Confusion Matrix": cm_total
    }

# -------------------------------
# Results
# -------------------------------

for name, res in results.items():
    print("\n========================")
    print(name)
    print("Mean Accuracy:", round(res["Mean Accuracy"], 4))
    print("Confusion Matrix:\n", res["Confusion Matrix"])

# ========================
# Logistic Regression
# Mean Accuracy: 0.5632
# Confusion Matrix:
#  [[10238  7250]
#  [ 8028  9460]]

# ========================
# CART (Decision Tree)
# Mean Accuracy: 0.5787
# Confusion Matrix:
#  [[ 4571 12917]
#  [ 1820 15668]]

# ========================
# SVM
# Mean Accuracy: 0.6076
# Confusion Matrix:
#  [[11081  6407]
#  [ 7318 10170]]

# ========================
# Random Forest
# Mean Accuracy: 0.6174
# Confusion Matrix:
#  [[ 9120  8368]
#  [ 5014 12474]]

# ========================
# XGBoost
# Mean Accuracy: 0.6001
# Confusion Matrix:
#  [[ 9521  7967]
#  [ 6021 11467]]

# The relatively modest performance across all models suggests that congestion 
# is influenced by factors not fully captured in the dataset. While tree-based 
# methods perform slightly better, overall predictive power remains limited, 
# indicating that traffic congestion is a partially unobserved process with 
# additional latent variables.