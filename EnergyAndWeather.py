import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.metrics import mean_squared_error


energy_data = pd.read_csv('energy_data.csv')
weather_data = pd.read_csv('weather_data.csv')

energy_dataframe = pd.DataFrame(energy_data)
weather_dataframe = pd.DataFrame(weather_data)

'''
Task 1
Examine the data, parse the time fields wherever necessary. Take the sum of the energy usage
(Use [kW]) to get per day usage and merge it with weather data (10 Points).
'''
#Convert "Date & Time" to datetime
energy_dataframe["Date & Time"] = pd.to_datetime(energy_dataframe["Date & Time"])
weather_dataframe["Date & Time"] = pd.to_datetime(weather_dataframe["time"], unit='s')

#Extract just the date
energy_dataframe["date"] = energy_dataframe["Date & Time"].dt.date
weather_dataframe["date"] = weather_dataframe["Date & Time"].dt.date

#Group by date and sum "use [kW]"
daily_energy_kW = energy_dataframe.groupby("date")["use [kW]"].sum()
daily_energy_kW.name = "Daily Total kW"
daily_energy_kW = daily_energy_kW.reset_index()

#Group weather data by date and average the numeric fields
daily_weather_avg = weather_dataframe.groupby("date").mean(numeric_only=True).reset_index()

#Get most common (mode) icon and summary for each day
icon_mode = weather_dataframe.groupby("date")["icon"].agg(lambda x: x.mode()[0]).reset_index()
summary_mode = weather_dataframe.groupby("date")["summary"].agg(lambda x: x.mode()[0]).reset_index()

# Convert icon and summary values to numerical representations
icon_encoder = LabelEncoder()
summary_encoder = LabelEncoder()
icon_mode["icon"] = icon_encoder.fit_transform(icon_mode["icon"])
summary_mode["summary"] = summary_encoder.fit_transform(summary_mode["summary"])

# Merge numeric weather data with categorical modes
daily_weather = daily_weather_avg.merge(icon_mode, on="date").merge(summary_mode, on="date")

#merge it with weather data
merged_weather_data_with_daily_energy_kW = pd.merge(daily_energy_kW, daily_weather, on="date", how="inner")

print(merged_weather_data_with_daily_energy_kW)


'''
Task 2
Split the data obtained from step 1, into training and testing sets. The aim is to predict the usage
for each day in the month of December using the weather data, so split accordingly. The usage as
per devices should be dropped, only the “use [kW]” column is to be used for prediction from the
dataset (5 points).
'''
# First, convert date to datetime if it's not already
merged_weather_data_with_daily_energy_kW["date"] = pd.to_datetime(merged_weather_data_with_daily_energy_kW["date"])
# Split the data based on the month: December = test, others = train
train_df = merged_weather_data_with_daily_energy_kW[merged_weather_data_with_daily_energy_kW["date"].dt.month != 12]
test_df = merged_weather_data_with_daily_energy_kW[merged_weather_data_with_daily_energy_kW["date"].dt.month == 12]

print("Training set:")
print(train_df)
print("\nTesting set:")
print(test_df)


'''
Task 3 Linear Regression - Predicting Energy Usage:
Set up a simple linear regression model to train, and then predict energy usage for each day in the
month of December using features from weather data (Note that you need to drop the “use [kW]”
column in the test set first). How well/badly does the model work? (Evaluate the correctness of
your predictions based on the original “use [kW]” column). Calculate the Root mean squared error
of your model.
Finally generate a csv dump of the predicted values. Format of csv: Two columns, first should be
the date and second should be the predicted value. (20 points)
'''

#Select Features and Target
# Drop unused or non-numeric columns
X_train = train_df.drop(columns=["Daily Total kW", "date"])
y_train = train_df["Daily Total kW"]
X_test = test_df.drop(columns=["Daily Total kW", "date"])
y_test = test_df["Daily Total kW"]

#Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

#Make Predictions
predictions = model.predict(X_test)

#Evaluate with RMSE
rmse = np.sqrt(mean_squared_error(y_test, predictions))
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

#Create and Export Prediction CSV
prediction_df = pd.DataFrame({
    "date": test_df["date"],
    "predicted_value": predictions
})

prediction_df.to_csv("cse351_hw3_lin_junmao_115040993_linear_regression.csv", index=False)
print("The model has a Root Mean Squared Error (RMSE) of 10.87, which means its daily energy usage predictions are off by about 10.87 kW on average. ")
print("This shows the model performs moderately well, capturing general trends based on weather data. However, ")
print("the error suggests it misses other factors affecting energy use, like human behavior or specific device usage.")



'''
Task 4 Logistic Regression - Temperature classification:
Using only weather data we want to classify if the temperature is high or low. Let's assume
temperature greater than or equal to 35 is 'high' and below 35 is 'low'. Set up a logistic regression
model to classify the temperature for each day in the month of December. Calculate the F1 score
for the model.
Finally generate a csv dump of the classification (1 for high, 0 for low)
Format: Two columns, first should be the date and second should be the classification (1/0).
'''
train_df = train_df.copy()
test_df = test_df.copy()

train_df["temp_class"] = (train_df["temperature"] >= 35).astype(int)
test_df["temp_class"] = (test_df["temperature"] >= 35).astype(int)

#Drop target and non-feature columns
X_train_temp = train_df.drop(columns=["date", "temp_class"])
y_train_temp = train_df["temp_class"]
X_test_temp = test_df.drop(columns=["date", "temp_class"])
y_test_temp = test_df["temp_class"]

#Handle missing values
X_train_temp = X_train_temp.fillna(0)
X_test_temp = X_test_temp.fillna(0)

#Scale features
scaler = StandardScaler()
X_train_temp = scaler.fit_transform(X_train_temp)
X_test_temp = scaler.transform(X_test_temp)

#Train logistic regression model
log_model = LogisticRegression()
log_model.fit(X_train_temp, y_train_temp)

#Make predictions
temp_predictions = log_model.predict(X_test_temp)

#Evaluate using F1 Score
f1 = f1_score(y_test_temp, temp_predictions)
print(f"F1 Score: {f1:.2f}")

#Export predictions
classification_df = pd.DataFrame({
    "date": test_df["date"],
    "classification": temp_predictions
})
classification_df.to_csv("cse351_hw3_lin_junmao_115040993_logistic_regression.csv", index=False)
print("An F1 Score of 0.72 means that my model's performance is good/strong.")


'''
Task 5 Energy usage data Analysis:
We want to analyze how different devices are being used in different times of the day.
    - Is the washer being used only during the day?
    - During what time of the day is AC used most?
There are a number of questions that can be asked.
For simplicity, let's divide a day in two parts:
    - Day: 6AM - 7PM
    - Night: 7PM - 6AM
Analyze the usage of any two devices of your choice during the 'day' and 'night'. Plot these
trends. Explain your findings. (10 points)
'''

#Define day/night
def label_day_night(row):
    hour = row["Date & Time"].hour
    return "Day" if 6 <= hour < 19 else "Night"

#Apply label
energy_dataframe["Time of Day"] = energy_dataframe.apply(label_day_night, axis=1)
energy_dataframe["date"] = energy_dataframe["Date & Time"].dt.date

#Group by date and time of day, then calculate mean usage for selected devices
device_usage = energy_dataframe.groupby(["date", "Time of Day"])[
    ["AC [kW]", "Microwave (R) [kW]"]
].mean().reset_index()

#Now take average usage across all days for each time period
avg_usage_by_time = device_usage.groupby("Time of Day")[
    ["AC [kW]", "Microwave (R) [kW]"]
].mean().reset_index()

#Plotting
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 5))

#AC Plot
plt.subplot(1, 2, 1)
plt.bar(avg_usage_by_time["Time of Day"], avg_usage_by_time["AC [kW]"], color="lightcoral")
plt.title("Average AC Usage (Day vs Night)")
plt.ylabel("Average kW")
plt.xlabel("Time of Day")

#Microwave Plot
plt.subplot(1, 2, 2)
plt.bar(avg_usage_by_time["Time of Day"], avg_usage_by_time["Microwave (R) [kW]"], color="mediumseagreen")
plt.title("Average Microwave Usage (Day vs Night)")
plt.ylabel("Average kW")
plt.xlabel("Time of Day")
plt.tight_layout()
plt.show()

print("Average AC usage is substantially higher at night (around 0.145 kW) compared to the day (about 0.04 kW), ")
print("suggesting it's used more for nighttime cooling. Conversely, ")
print("the microwave sees much higher average usage during the day (approximately 0.021 kW) than at night (around 0.008 kW), ")
print("likely due to daytime meal preparation being more common.")