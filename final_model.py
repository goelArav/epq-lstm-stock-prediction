"""
Final model (Secondary Design, Section 3.3 of the EPQ report).

Stacked, multivariate LSTM using direct multi-step forecasting:
the model predicts all 30 future closing prices in a single pass,
rather than feeding each prediction back in iteratively.

Final hyperparameters (Section 4.1):
    LSTM layers:     2 (50 units each)
    Epochs:          40 (with early stopping)
    Batch size:      64
    Lookback period: 120 trading days
    Forecast:        30 days
"""

import numpy as np
import pandas as pd
import yfinance as yf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# -------------------------------
# Parameters and Data Download
# -------------------------------
ticker = 'AAPL'
n_steps = 120      # Number of days used as input (lookback period)
n_forecast = 30    # Number of days to forecast directly
target_index = 3   # 'Close' price is at index 3

# Download historical data for training (2019 - beginning 2024)
data = yf.download(ticker, start='2019-01-01', end='2024-01-01')
data = data[['Open', 'High', 'Low', 'Close', 'Volume']]

# Download test data
test_data = yf.download(ticker, start='2024-01-01', end='2025-01-31')
test_data = test_data[['Open', 'High', 'Low', 'Close', 'Volume']]

# -------------------------------
# Data Scaling
# -------------------------------
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# -------------------------------
# Prepare Multi-Step Sequences
# -------------------------------
def split_sequence_multistep(sequence, n_steps, n_forecast, target_index):
    x_train, y_train = [], []
    for i in range(len(sequence) - n_steps - n_forecast + 1):
        X_seq = sequence[i : i + n_steps, :]                                     # Input (n_steps, features)
        y_seq = sequence[i + n_steps : i + n_steps + n_forecast, target_index]  # Target (n_forecast,)
        x_train.append(X_seq)
        y_train.append(y_seq)
    return np.array(x_train), np.array(y_train)

X_train, y_train = split_sequence_multistep(scaled_data, n_steps, n_forecast, target_index)
# X_train shape: (samples, 120, 5)
# y_train shape: (samples, 30)

# -------------------------------
# Build the Multi-Step Direct Forecasting Model
# -------------------------------
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(n_steps, X_train.shape[2])))
model.add(Dropout(0.2))
model.add(LSTM(50, return_sequences=False))
model.add(Dropout(0.2))
# Output layer with n_forecast units, one for each day to predict
model.add(Dense(n_forecast))
model.compile(optimizer='adam', loss='mean_squared_error')

# -------------------------------
# Train the Model with EarlyStopping
# -------------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
history = model.fit(X_train, y_train, batch_size=64, epochs=40,
                    validation_split=0.1, callbacks=[early_stop], verbose=1)

# Plot training and validation loss
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

# -------------------------------
# Multi-Step Direct Forecasting
# -------------------------------
# Use the last n_steps days from the scaled data for forecasting
last_sequence = scaled_data[-n_steps:]
last_sequence = last_sequence.reshape((1, n_steps, X_train.shape[2]))
# Directly predict the next n_forecast days in a single pass
forecast_scaled = model.predict(last_sequence).flatten()

# -------------------------------
# Inverse Transform the Forecasted 'Close' Prices
# -------------------------------
# The scaler was fit on all 5 features, so a dummy array is used to invert scaling for 'Close' only.
dummy = np.zeros((n_forecast, scaled_data.shape[1]))
dummy[:, target_index] = forecast_scaled
forecast_inverted = scaler.inverse_transform(dummy)[:, target_index]

# -------------------------------
# Evaluation: Mean Squared Error (MSE)
# -------------------------------
# Compare the forecast to actual test data for as many days as available
n_compare = min(len(test_data['Close']), n_forecast)
actual_values = test_data['Close'].values[:n_compare]
predicted_values = forecast_inverted[:n_compare]
mse = mean_squared_error(actual_values, predicted_values)
print("Mean Squared Error:", mse)
print("LSTM RMSE:", np.sqrt(mse))

# -------------------------------
# Naive Baseline: hold the last known close flat
# -------------------------------
# A fair benchmark for a 30-day forecast made on the last training day:
# assume the price stays at the last observed close for every forecast day.
last_close = float(np.asarray(data['Close']).flatten()[-1])
baseline_values = np.full(n_compare, last_close)
baseline_mse = mean_squared_error(actual_values, baseline_values)
print("Naive baseline MSE:", baseline_mse)
print("Naive baseline RMSE:", np.sqrt(baseline_mse))
print("LSTM beats flat baseline:", mse < baseline_mse)

# -------------------------------
# Naive Baseline 2: previous close, day by day
# -------------------------------
# Predicts each day's close as the actual close of the day before.
# This baseline sees the real price every day, so it is a much harder
# benchmark than a 30-day forecast made from a single starting point.
actual_flat = actual_values.flatten()
prev_close_values = np.concatenate([[last_close], actual_flat[:-1]])
prev_mse = mean_squared_error(actual_flat, prev_close_values)
print("Previous-close baseline MSE:", prev_mse)
print("Previous-close baseline RMSE:", np.sqrt(prev_mse))
print("LSTM beats previous-close baseline:", mse < prev_mse)

# -------------------------------
# Visualisation: Forecast vs Actual
# -------------------------------
forecast_dates = pd.date_range(start=test_data.index[0] + pd.Timedelta(days=1), periods=n_forecast, freq='D')
forecast_df = pd.DataFrame(forecast_inverted[:n_compare], index=forecast_dates[:n_compare], columns=['Prediction'])
actual_df = pd.DataFrame(actual_values, index=forecast_dates[:n_compare], columns=['Actual'])

plt.figure(figsize=(10, 5))
plt.plot(actual_df, label='Actual Close Prices', linestyle='-')
plt.plot(forecast_df, label='30-Day Direct Forecast', linestyle='--')
plt.plot(actual_df.index, baseline_values, label='Naive Baseline (last close)', linestyle=':')
plt.xlabel('Date')
plt.ylabel('Stock Price')
plt.legend()
plt.title(f'{ticker} - {n_compare}-Day Forecast vs Actual')
plt.show()
