"""
Primary Design (Section 3.2 of the EPQ report) - kept to show how the project developed.

Univariate LSTM (closing price only) using iterative forecasting:
the model predicts one day ahead, appends that prediction to its input
window, and repeats to build a 30-day forecast.

Best primary-design parameters (Section 3.2.5): 60-day lookback, 10 epochs.
This approach was later replaced by direct multi-step forecasting
(see ../final_model.py), because errors accumulated over the iterations
and the forecast flattened into a smooth curve.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# Step 1: Download Stock Data
ticker = 'AAPL'
n_steps = 60       # Lookback period
n_forecast = 30    # Days to forecast

data = yf.download(ticker, start='2020-01-01', end='2025-01-01')
stockData = yf.download(ticker, start='2025-01-01', end='2025-01-31')

# Focus on 'Close' prices only (univariate)
data = data[['Close']]
stockData = stockData[['Close']]

# Step 2: Preprocess Data - scale between 0 and 1
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Step 3: Prepare Training Data (80:20 split)
training_data_len = int(np.ceil(len(scaled_data) * 0.8))
train_data = scaled_data[0:training_data_len, :]

def split_sequence(sequence, n_steps):
    x_train, y_train = [], []
    for i in range(len(sequence)):
        # find the end of this pattern
        end_ix = i + n_steps
        # check if we are beyond the sequence
        if end_ix > len(sequence) - 1:
            break
        # gather input and output parts of the pattern
        seq_x, seq_y = sequence[i:end_ix], sequence[end_ix]
        x_train.append(seq_x)
        y_train.append(seq_y)
    return np.array(x_train), np.array(y_train)

x_train, y_train = split_sequence(train_data, n_steps)
# Reshape x_train to [samples, time steps, features] as required for LSTM
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

# Step 4: Build LSTM Model
model = Sequential()
model.add(LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
model.add(Dropout(0.2))  # Dropout layer to prevent overfitting
# return_sequences=False so only the final hidden state is output (see bug fix in Section 3.2.4)
model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))
# Output layer with 1 unit (the predicted price)
model.add(Dense(units=1))
model.compile(optimizer='adam', loss='mean_squared_error')

# Step 5: Train the Model
history = model.fit(x_train, y_train, batch_size=32, epochs=10)

plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

# Step 6: Take the last n_steps days as the starting input window
last_window = scaled_data[-n_steps:]
x_future = last_window.reshape((1, n_steps, 1))

# Step 7: Generate 30-Day Forecast iteratively
future_predictions = []
for _ in range(n_forecast):
    # Predict the next day's closing price based on the last n_steps days
    pred = model.predict(x_future, verbose=0)
    future_predictions.append(pred[0, 0])
    # Slide the window: drop the oldest value and append the new prediction
    x_future = np.append(x_future[:, 1:, :], [[pred[0]]], axis=1)

# Step 8: Transform predictions back to the original scale
future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))

# Step 9: Visualise the Results
forecast_dates = pd.date_range(start=stockData.index[0] + pd.Timedelta(days=1), periods=n_forecast)
forecast = pd.DataFrame(future_predictions, index=forecast_dates, columns=['Prediction'])

plt.figure(figsize=(10, 5))
plt.plot(stockData['Close'], label='Actual Prices', linestyle='-')
plt.plot(forecast, label='30-Day Forecast', linestyle='--')
plt.xlabel('Date')
plt.ylabel('Stock Price')
plt.legend()
plt.show()

# Mean Squared Error over the days where actual prices are available
actual_prices = stockData['Close'].values
mse = mean_squared_error(actual_prices, future_predictions[:len(actual_prices)])
print("Mean Squared Error:", mse)
