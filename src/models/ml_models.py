from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import joblib

# Load training and testing datasets
train_df = pd.read_csv("data/processed/modeling/train_data_1.csv", parse_dates=['Tarih'], index_col='Tarih')
test_df = pd.read_csv("data/processed/modeling/test_data_1.csv", parse_dates=['Tarih'], index_col='Tarih')

# Select features
features = ['Smf_Lag1', 'Smf_Lag7', 'Smf_Lag30', 'Ptfdolar', 'Dolar', 'Euro']
X_train, y_train = train_df[features], train_df['Smf']
X_test, y_test = test_df[features], test_df['Smf']

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train ML models
models = {
    "SVR": SVR(kernel="rbf"),
    "RandomForest": RandomForestRegressor(n_estimators=100),
    "XGBoost": XGBRegressor(n_estimators=100)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # Evaluate model
    mape = mean_absolute_percentage_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print(f"{name} - MAPE: {mape:.2%}, MAE: {mae:.4f}, RMSE: {rmse:.4f}")

    # Save the model
    joblib.dump(model, f"models/{name.lower()}_model.pkl")
