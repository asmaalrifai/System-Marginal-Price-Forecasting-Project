<<<<<<< HEAD
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

# Load and Merge Training and Test Data (At Least 3 Days)
train_dfs = []
test_dfs = []

# Use at least three datasets
for i in range(3):  
    train_dfs.append(pd.read_csv(f"data/processed/modeling/train_data_{i+1}.csv", parse_dates=['Tarih'], index_col='Tarih'))
    test_dfs.append(pd.read_csv(f"data/processed/modeling/test_data_{i+1}.csv", parse_dates=['Tarih'], index_col='Tarih'))

# Concatenate all selected datasets
train_df = pd.concat(train_dfs)
test_df = pd.concat(test_dfs)

# Remove duplicate timestamps
train_df = train_df[~train_df.index.duplicated(keep='first')]
test_df = test_df[~test_df.index.duplicated(keep='first')]

# Set Frequency for Time Series
train_df = train_df.asfreq('h')
test_df = test_df.asfreq('h')

# Select Relevant Features
features = ['Smf', 'Smf_Lag1', 'Smf_Lag7', 'Smf_Lag30', 'Ptfdolar', 'Dolar', 'Euro']
train_df = train_df[features]
test_df = test_df[features]

# Handle Missing Values
train_df.ffill(inplace=True)
test_df.ffill(inplace=True)
train_df.bfill(inplace=True)
test_df.bfill(inplace=True)

# Normalize `Smf` for Better Training
scaler = StandardScaler()
train_df['Smf'] = scaler.fit_transform(train_df[['Smf']])
test_df['Smf'] = scaler.transform(test_df[['Smf']])

# Train SARIMA Model
def train_sarima(train, test):
    model = SARIMAX(
        train['Smf'],
        order=(3,1,3),  # Optimized SARIMA order
        seasonal_order=(2,1,2,24),  
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    
    sarima_fit = model.fit()
    predictions = sarima_fit.forecast(steps=len(test))
    predictions.index = test.index  

    # Compute Evaluation Metrics
    mape = mean_absolute_percentage_error(test['Smf'], predictions)
    mae = mean_absolute_error(test['Smf'], predictions)
    rmse = np.sqrt(mean_squared_error(test['Smf'], predictions))

    return predictions, mape, mae, rmse

# Run SARIMA Model
sarima_preds, sarima_mape, sarima_mae, sarima_rmse = train_sarima(train_df, test_df)

# Save Model Regardless of MAPE Score
joblib.dump(sarima_preds, "models/optimized_sarima.pkl")

# Print Performance Metrics
print(f"SARIMA Model Performance:")
print(f"MAPE: {sarima_mape:.2%}")
print(f"MAE: {sarima_mae:.4f}")
print(f"RMSE: {sarima_rmse:.4f}")

# Plot Actual vs. Predicted Values
plt.figure(figsize=(12, 6))
plt.plot(test_df.index, test_df['Smf'], label='Actual Smf', linestyle='dashed', color='blue')
plt.plot(test_df.index, sarima_preds, label='Predicted Smf', linestyle='solid', color='red')
plt.xlabel('Timestamp')
plt.ylabel('System Marginal Price (Smf)')
plt.title('Actual vs Predicted Smf')
plt.legend()
plt.show()
=======
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error, mean_squared_error

# Ensure results directories exist
os.makedirs("results", exist_ok=True)
os.makedirs("results/graphs", exist_ok=True)

# Define test and train files (Same as ML models)
test_files = ["test_data_1.csv", "test_data_2.csv", "test_data_3.csv"]
train_files = ["train_data_1.csv", "train_data_2.csv", "train_data_3.csv"]

# Function to load and preprocess train/test data
def load_data(train_file, test_file):
    train_df = pd.read_csv(f"data/processed/modeling/{train_file}", parse_dates=["Tarih"], index_col="Tarih")
    test_df = pd.read_csv(f"data/processed/modeling/{test_file}", parse_dates=["Tarih"], index_col="Tarih")

    # Ensure test data has full 24-hour range
    test_df = test_df.resample("h").asfreq()

    # Create lag features for Ptfdolar
    for lag in [1, 7, 30]:
        train_df[f"Ptfdolar_Lag{lag}"] = train_df["Ptfdolar"].shift(lag)
        test_df[f"Ptfdolar_Lag{lag}"] = test_df["Ptfdolar"].shift(lag)

    # **Fill missing lag values instead of dropping**
    train_df.fillna(method="bfill", inplace=True)  # Fill backward for first rows
    test_df.fillna(method="bfill", inplace=True)  

    # Define target and feature columns
    target_column = "Ptfdolar"
    feature_columns = [
        "Ptfdolar_Lag1", "Ptfdolar_Lag7", "Ptfdolar_Lag30",
        "Istanbul_anadolu_temp", "Istanbul_anadolu_humidity",
        "Istanbul_avrupa_temp", "Istanbul_avrupa_humidity",
        "Bursa_temp", "Bursa_humidity",
        "Izmir_temp", "Izmir_humidity",
        "Adana_temp", "Adana_humidity",
        "Gaziantep_temp", "Gaziantep_humidity",
        "Hour", "Is_Weekend", "Season"
    ]

    # Ensure test_df is not empty before proceeding
    if test_df.empty or test_df[feature_columns].isna().all().all():
        raise ValueError(f"Error: Test dataset `{test_file}` is empty or has only NaNs after preprocessing!")

    # Select relevant columns
    train_df = train_df[feature_columns + [target_column]]
    test_df = test_df[feature_columns + [target_column]]

    # Handle missing values
    train_df.ffill(inplace=True)
    test_df.ffill(inplace=True)

    # **Debugging: Print dataset sizes**
    print(f"Train size for {train_file}: {train_df.shape}")
    print(f"Test size for {test_file}: {test_df.shape}")

    return train_df, test_df


# Function to evaluate model performance
def evaluate_model(y_true, y_pred):
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100  # Convert to percentage
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {"MAE": mae, "MAPE (%)": mape, "RMSE": rmse}


# Function to Train SARIMA Model and Save Graphs
def train_sarima(train_df, test_df, test_file):
    print(f"Training SARIMA for {test_file}...")

    # Train SARIMA model
    model = SARIMAX(train_df["Ptfdolar"], order=(1,1,1), seasonal_order=(1,1,1,24),
                    enforce_stationarity=False, enforce_invertibility=False)
    sarima_fit = model.fit(maxiter=50, disp=False)

    # **Evaluate on training data**
    train_predictions = sarima_fit.fittedvalues
    train_mae = mean_absolute_error(train_df["Ptfdolar"], train_predictions)
    train_mape = mean_absolute_percentage_error(train_df["Ptfdolar"], train_predictions) * 100
    train_rmse = np.sqrt(mean_squared_error(train_df["Ptfdolar"], train_predictions))

    # **Evaluate on test data**
    predictions = sarima_fit.forecast(steps=len(test_df))
    predictions.index = test_df.index  # Align timestamps
    metrics = evaluate_model(test_df["Ptfdolar"], predictions)

    # **Print Overfitting Check**
    print(f"📌 {test_file} - SARIMA Model:")
    print(f"   Train MAE: {train_mae:.4f} | Test MAE: {metrics['MAE']:.4f}")
    print(f"   Train MAPE: {train_mape:.2f}% | Test MAPE: {metrics['MAPE (%)']:.2f}%")
    print(f"   Train RMSE: {train_rmse:.4f} | Test RMSE: {metrics['RMSE']:.4f}")

    # **Save predictions**
    predictions_df = pd.DataFrame({"Actual": test_df["Ptfdolar"], "Predicted": predictions})
    predictions_df.to_csv(f"results/sarima_predictions_{test_file}.csv")

    # **Plot Results**
    plt.figure(figsize=(10, 5))
    plt.plot(test_df.index, test_df["Ptfdolar"], label="Actual", marker="o")
    plt.plot(test_df.index, predictions, label="Predicted (SARIMA)", marker="s", linestyle="dashed")
    plt.title(f"SARIMA Forecast - {test_file}")
    plt.xlabel("Time")
    plt.ylabel("Ptfdolar")
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid()
    plt.savefig(f"results/graphs/sarima_{test_file}.png")
    plt.show()

    return {"Model": "SARIMA", "Test File": test_file, **metrics}


# Run SARIMA models for all test days
results = []
for train_file, test_file in zip(train_files, test_files):
    train_df, test_df = load_data(train_file, test_file)
    sarima_results = train_sarima(train_df, test_df, test_file)
    results.append(sarima_results)

# Convert results to DataFrame and save
results_df = pd.DataFrame(results)
results_df.to_csv("results/sarima_results.csv", index=False)

# Compute the average of MAE, MAPE, and RMSE
average_results = results_df[["MAE", "MAPE (%)", "RMSE"]].mean().to_frame().T
average_results.to_csv("results/sarima_results_avg.csv", index=False)

print("SARIMA results and average metrics successfully saved in `results/`")
>>>>>>> 9c31f82d1b2e45b6f7bb25ba531db600629cb7c8
