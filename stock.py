import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout,Input


# 1. Load dataset
data = pd.read_csv("C:/Users/hp/OneDrive/Desktop/pra_data/Synthetic_Stock_Data.csv")

#print(data[0:5])
# Use only the 'Close' column
close_prices = data['Close'].values.reshape(-1, 1)

# 2. Normalize data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

# 3. Create sequences
X, y = [], []
seq_length = 60  # look back 60 days

for i in range(seq_length, len(scaled_data)):
    X.append(scaled_data[i-seq_length:i, 0])
    y.append(scaled_data[i, 0])

X, y = np.array(X), np.array(y)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))  # (samples, timesteps, features)

# 4. Train-test split
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 5. Build LSTM model
model = Sequential([
    LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    Dropout(0.2),
    LSTM(units=50, return_sequences=False),
    Dropout(0.2),
    Dense(units=1)  # prediction of next closing price
])

model.compile(optimizer='adam', loss='mean_squared_error')

# 6. Train model

history = model.fit(X_train, y_train, epochs=20, batch_size=32,
                    validation_data=(X_test, y_test))


# 7. Make predictions
predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions)  # invert normalization
real_prices = scaler.inverse_transform(y_test.reshape(-1, 1))

# 8. Plot results
plt.figure(figsize=(12, 6))
plt.plot(real_prices, color='black', label='Real Price')
plt.plot(predictions, color='green', label='Predicted Price')
plt.title("Stock Price Prediction")
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend()
