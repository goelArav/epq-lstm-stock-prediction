# Predicting Stock Prices with LSTM Neural Networks

Code for my Extended Project Qualification (EPQ): *Designing a code to predict stock prices using machine learning*.

The project builds a full machine learning pipeline: it downloads Apple (AAPL) stock data, prepares it, trains an LSTM model, and evaluates a 30-day closing price forecast against real prices.

The full write-up (research, design, development and evaluation) is in [`report/EPQ_Project_Report.pdf`](report/EPQ_Project_Report.pdf).

## Repository structure

```
├── final_model.py              # Final model: stacked, multivariate LSTM with direct multi-step forecasting
├── primary_design/
│   └── iterative_lstm.py       # Earlier design: univariate LSTM with iterative forecasting
└── report/
    └── EPQ_Project_Report.pdf  # Full EPQ report
```

## Final model

`final_model.py` is the secondary design from Section 3.3 of the report and the model evaluated in Section 4.

- **Input features:** Open, High, Low, Close, Volume (scaled with `MinMaxScaler`)
- **Architecture:** 2 stacked LSTM layers (50 units each) with 20% dropout, followed by a dense output layer of 30 units
- **Forecasting method:** direct multi-step, so all 30 days are predicted in one pass
- **Training data:** AAPL, 2019 to the start of 2024
- **Test data:** AAPL, January 2024 onward

| Hyperparameter  | Value |
|-----------------|-------|
| LSTM layers     | 2     |
| Epochs          | 40    |
| Batch size      | 64    |
| Lookback period | 120   |
| Forecast length | 30    |

**Result:** mean squared error of 18.9 (RMSE $4.35) on the 30-day test forecast, beating a flat last-close baseline (36.3) but not a day-by-day previous-close baseline (6.1). The best primary design scored 61.3.

## How the design developed

1. **Primary design** (`primary_design/iterative_lstm.py`): a univariate LSTM using closing prices only. It predicts one day at a time and feeds each prediction back into its input. The best setup (60-day lookback, 10 epochs) gave an MSE of 61.3, but the forecasts flattened into a smooth curve because errors built up over the iterations.
2. **Stacked, multivariate LSTM:** adding a second layer and all five features cut the MSE to 44.4.
3. **Direct multi-step forecasting:** predicting all 30 days at once fixed the error build-up and captured short-term volatility much better. After tuning, this gave the final MSE of 18.9.

## Running the code

```bash
pip install -r requirements.txt
python final_model.py
```

Data is downloaded automatically from Yahoo Finance using `yfinance`. Results will vary slightly between runs because of random weight initialisation.

## Disclaimer

This is an educational project. The model should not be used to make real investment decisions.
