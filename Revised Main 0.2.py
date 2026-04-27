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

# Generation 2 times data for clean driving because there are more clean driving than accidents

accidents["congestion"] = 1

start = accidents["Start_Time"].min()
end   = accidents["Start_Time"].max()

min_lat, max_lat = accidents["Start_Lat"].min(), accidents["Start_Lat"].max()
min_lon, max_lon = accidents["Start_Lng"].min(), accidents["Start_Lng"].max()

n_neg = len(accidents)

non_accidents = pd.DataFrame({
    "Start_Time": pd.to_datetime(
        np.random.uniform(start.value, end.value, n_neg)
    ),
    "Start_Lat": np.random.uniform(min_lat, max_lat, n_neg),
    "Start_Lng": np.random.uniform(min_lon, max_lon, n_neg),
})

non_accidents["congestion"] = 0

#---------------------------------#
#
# Making the Time features stuff
#
#---------------------------------#

for df_ in [accidents, non_accidents]:
    df_["date"] = df_["Start_Time"].dt.date
    df_["hour"] = df_["Start_Time"].dt.hour
    df_["day_of_week"] = df_["Start_Time"].dt.dayofweek
    df_["rush_hour"] = df_["hour"].isin([7,8,9,16,17,18]).astype(int)

#---------------------------------#
#
# Better weather API pull
#
#---------------------------------#

lat = 37.5407  
lon = -77.4360  

start_date = str(start.date())
end_date   = str(end.date())

url = (
    f"https://archive-api.open-meteo.com/v1/archive?"
    f"latitude={lat}&longitude={lon}"
    f"&start_date={start_date}&end_date={end_date}"
    f"&hourly=temperature_2m,relative_humidity_2m,"
    f"windspeed_10m,precipitation,surface_pressure,weathercode"
    f"&daily=sunrise,sunset"
)

data = requests.get(url).json()
weather_api = pd.DataFrame(data["hourly"])

weather_api["time"] = pd.to_datetime(weather_api["time"])
weather_api["date"] = weather_api["time"].dt.date
weather_api["hour"] = weather_api["time"].dt.hour

#--------------------------#
#
# Fixng the Dumbass weather issue. So sick of this bullshit.
#
#--------------------------#

sun = pd.DataFrame(data["daily"])

sun["date"] = pd.to_datetime(sun["time"]).dt.date
sun["sunrise"] = pd.to_datetime(sun["sunrise"])
sun["sunset"] = pd.to_datetime(sun["sunset"])

# FIXING THE UNITS AHHHH
weather_api["Temperature(F)"] = weather_api["temperature_2m"] * 9/5 + 32
weather_api["Wind_Speed(mph)"] = weather_api["windspeed_10m"] * 0.621371
weather_api["Pressure(in)"] = weather_api["surface_pressure"] * 0.02953
weather_api["Humidity(%)"] = weather_api["relative_humidity_2m"]
weather_api["Precipitation(in)"] = weather_api["precipitation"] * 0.0393701
    
weather_api = weather_api.drop(columns=["temperature_2m","windspeed_10m",
                                        "surface_pressure",
                                        "relative_humidity_2m"])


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

data["daily"]

sun = pd.DataFrame(data["daily"])

sun["date"] = pd.to_datetime(sun["time"]).dt.date
sun["sunrise"] = pd.to_datetime(sun["sunrise"])
sun["sunset"] = pd.to_datetime(sun["sunset"])

non_accidents = non_accidents.merge(sun[["date", "sunrise", "sunset"]], on="date", how="left")

non_accidents["is_night"] = (
    (non_accidents["Start_Time"] < non_accidents["sunrise"]) |
    (non_accidents["Start_Time"] > non_accidents["sunset"])
).astype(int)

non_accidents["Sunrise_Sunset"] = np.where(
    non_accidents["is_night"] == 1,
    "Night",
    "Day"
)

non_accidents = non_accidents.drop(columns=["sunrise", "sunset", "is_night"])
# -------------------------------#
#
# MERGING NOW BECAUSE ReAsOns
#
# -------------------------------#

weather_cols = ["date", "hour", "Temperature(F)", "Humidity(%)",
                "Wind_Speed(mph)", "Pressure(in)", "Precipitation(in)",
                "condition"]

non_accidents = non_accidents.merge(weather_api[weather_cols], on=["date","hour"], how="left")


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
    "County", "Weather_Timestamp", "Wind_Chill(F)", "Visibility(mi)", "Wind_Direction" 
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
# Mean Accuracy: 0.627
# Confusion Matrix:
#  [[11857  5630]
#  [ 7417 10070]]

# ========================
# CART (Decision Tree)
# Mean Accuracy: 0.9925
# Confusion Matrix:
#  [[17329   158]
#  [  104 17383]]

# ========================
# SVM
# Mean Accuracy: 0.7635
# Confusion Matrix:
#  [[13287  4200]
#  [ 4073 13414]]

# ========================
# Random Forest
# Mean Accuracy: 0.9574
# Confusion Matrix:
#  [[16717   770]
#  [  719 16768]]

# ========================
# XGBoost
# Mean Accuracy: 0.9913
# Confusion Matrix:
#  [[17245   242]
#  [   62 17425]]

# OVERFITTED LIKE A MOTHERFUCKER AND THAT IS WHAT WE GET FOR MAKING THE NEGATIVE CASES...

from sklearn.model_selection import cross_val_score

print(cross_val_score(RandomForestClassifier(), X, y, cv=5))

#--------------------------------------------------#
#
# Test bed for data SINCE WE HAD TO MAKE UP THE NULL VALUES!!!
#
#-------------------------------------------------#
df = df.sort_values("Start_Time")

split_point = int(len(df) * 0.7)

train = df.iloc[:split_point]
test  = df.iloc[split_point:]

drop_cols = ["congestion", "Start_Time", "date", "Start_Lat", "Start_Lng", "Street", 
"County", "Weather_Timestamp", "Wind_Chill(F)", "Visibility(mi)", "Wind_Direction",
"Weather_Condition", "Sunrise_Sunset"]

X_train = train.drop(columns=drop_cols)
y_train = train["congestion"]

X_test = test.drop(columns=drop_cols)
y_test = test["congestion"]

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=10,
    random_state=42
)
model.fit(X_train, y_train)

print("Train:", model.score(X_train, y_train))
print("Test:", model.score(X_test, y_test))

log = LogisticRegression(max_iter=1000)
log.fit(X_train, y_train)

print("Train:", log.score(X_train, y_train))
print("Test:", log.score(X_test, y_test))

# Accidents by hour Plot
df.groupby("hour")["congestion"].mean().plot()

from sklearn.utils import shuffle

X_shuffled, y_shuffled = shuffle(X, y, random_state=42)

scores = cross_val_score(model, X_shuffled, y_shuffled, cv=5)
print(scores.mean())

#--------------------------------------------------------------------------
# ROUND TWO
# Time to fix the over fitting
#--------------------------------------------------------------------------

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),
    
    "CART (Decision Tree)": DecisionTreeClassifier( max_depth=4,
                                                   min_samples_leaf=50,
                                                   min_samples_split=100,
                                                   random_state=42),
    
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(C=0.5, kernel="rbf"))
    ]),
    
    "Random Forest": RandomForestClassifier(n_estimators=200,
    max_depth=8,
    min_samples_leaf=30,
    max_features="sqrt",
    random_state=42),
    
    "XGBoost": XGBClassifier(
        use_label_encoder=False,
        eval_metric="logloss",
        n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.7,
    colsample_bytree=0.7,
    reg_lambda=2,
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
    
#--------------------------------------------------------------------------
# Results
# I am so done.
#--------------------------------------------------------------------------    


# ========================
# Logistic Regression
# Mean Accuracy: 0.627
# Confusion Matrix:
#  [[11857  5630]
#  [ 7417 10070]]

# ========================
# CART (Decision Tree)
# Mean Accuracy: 0.748
# Confusion Matrix:
#  [[ 8816  8671]
#  [  143 17344]]

# ========================
# SVM
# Mean Accuracy: 0.7578
# Confusion Matrix:
#  [[13176  4311]
#  [ 4160 13327]]

# ========================
# Random Forest
# Mean Accuracy: 0.8202
# Confusion Matrix:
#  [[14375  3112]
#  [ 3177 14310]]

# ========================
# XGBoost
# Mean Accuracy: 0.9641
# Confusion Matrix:
#  [[16588   899]
#  [  357 17130]] 
    
# While ensemble methods such as XGBoost achieve high predictive performance, 
# this is partially driven by the structured nature of synthetic negative 
# sampling, which may introduce separability not present in real-world driving 
# conditions.