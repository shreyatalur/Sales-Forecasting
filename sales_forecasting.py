# Sales Forecasting System
# Algorithm: ARIMA

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

# ── 1. Generate Sample Sales Dataset ─────────────────────────────
np.random.seed(42)
dates = pd.date_range(start='2020-01-01', periods=36, freq='MS')
trend = np.linspace(1000, 3000, 36)
seasonality = 500 * np.sin(np.linspace(0, 3 * np.pi, 36))
noise = np.random.normal(0, 100, 36)
sales = trend + seasonality + noise

df = pd.DataFrame({'Date': dates, 'Sales': sales})
df.set_index('Date', inplace=True)

print("Dataset:")
print(df.head(10))
print(f"\nTotal months of data: {len(df)}")

# ── 2. Plot Raw Sales Data ────────────────────────────────────────
plt.figure(figsize=(12, 4))
plt.plot(df.index, df['Sales'], marker='o', color='steelblue')
plt.title('Monthly Sales Data (2020-2022)')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.grid(True)
plt.tight_layout()
plt.savefig('sales_data.png')
plt.show()

# ── 3. Check Stationarity ─────────────────────────────────────────
result = adfuller(df['Sales'])
print(f"\nADF Test p-value: {result[1]:.4f}")
if result[1] < 0.05:
    print("Data is Stationary")
else:
    print("Data is NOT Stationary - differencing needed")

# ── 4. Train/Test Split ───────────────────────────────────────────
train_size = int(len(df) * 0.8)
train = df['Sales'][:train_size]
test = df['Sales'][train_size:]
print(f"\nTraining months: {len(train)}, Test months: {len(test)}")

# ── 5. ARIMA Model ────────────────────────────────────────────────
arima_model = ARIMA(train, order=(2, 1, 2))
arima_result = arima_model.fit()
arima_pred = arima_result.forecast(steps=len(test))

mape = mean_absolute_percentage_error(test, arima_pred) * 100
rmse = np.sqrt(mean_squared_error(test, arima_pred))

print("\n===== ARIMA Model Results =====")
print(f"MAPE: {mape:.2f}%")
print(f"RMSE: {rmse:.2f}")

# ── 6. Plot Forecast ──────────────────────────────────────────────
plt.figure(figsize=(12, 5))
plt.plot(train.index, train, label='Training Data', color='blue')
plt.plot(test.index, test, label='Actual Sales', color='green')
plt.plot(test.index, arima_pred, label='ARIMA Forecast',
         color='red', linestyle='--', marker='o')
plt.title('ARIMA - Sales Forecasting')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('arima_forecast.png')
plt.show()

# ── 7. Residual Analysis ──────────────────────────────────────────
residuals = test.values - arima_pred.values

plt.figure(figsize=(12, 4))
plt.plot(test.index, residuals, color='purple', marker='o')
plt.axhline(y=0, color='black', linestyle='--')
plt.title('Residuals (Actual - Predicted)')
plt.xlabel('Date')
plt.ylabel('Residual')
plt.grid(True)
plt.tight_layout()
plt.savefig('residuals.png')
plt.show()

# ── 8. Summary ────────────────────────────────────────────────────
print("\n===== Final Summary =====")
print(f"Model        : ARIMA(2,1,2)")
print(f"MAPE         : {mape:.2f}% (lower is better)")
print(f"RMSE         : {rmse:.2f} (lower is better)")
print("\nDone! All plots saved.")
