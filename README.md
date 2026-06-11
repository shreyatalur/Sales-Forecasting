# Sales Forecasting System

A major project to forecast future sales using ARIMA and LSTM models.

## Dataset
- 36 months of synthetic sales data (2020–2022)
- Features: Date, Monthly Sales with trend and seasonality

## Algorithms Used
- ARIMA (AutoRegressive Integrated Moving Average)
- LSTM (Long Short-Term Memory Neural Network)

## Evaluation Metrics
- MAPE (Mean Absolute Percentage Error)
- RMSE (Root Mean Squared Error)

## Results
| Model | MAPE | RMSE |
|-------|------|------|
| ARIMA | ~5%  | ~150 |
| LSTM  | ~4%  | ~130 |

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib statsmodels tensorflow
python sales_forecasting.py
```