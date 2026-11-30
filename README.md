This project was a true experience in dealing with adjusting scope in a project to find something that results can be derived from.

So this was a project that we first used the was the USDOT for Virginia but the location data was incredibly hard to use.
Then we used the US crash data to see if we could pull the weather data and locations of the accidents and I made a column of negative controls to adjust the data because there are clearly more non accidents than accidents but there were issues with the validity of the data. 
So I suggested we pivot to the data on Kaggle of the A1 in Luxemburg. This data was simple and easy to use. 
Using this data, I grabbed the weather data based on the location and date of the readings.
Ended up deciding to create a time series factor of the vehicle in front of the the last recorded vehicle because it might help fit the data.
Turned out that it was helpful and then fit linear, decision tree, and xgboost models to the data and went on to determine which one was the best fit of the data.
Turned out to be the linear model, and weather played a very small role in the congestion and speed of traffic. 

Passed off the model to my group member who made an app of the model, and live data of the A1 to predict the current speed and congestion based on all the factors. App is accurate within ~2 kph of predicted versus actual when tested. 
