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
