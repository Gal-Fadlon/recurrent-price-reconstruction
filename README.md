# Reconstructing a price window and forecasting beyond it

A recurrent model can trace the last month of daily highs and still make a poor forecast for tomorrow. This experiment trains it on both tasks, then tests it in two settings. In one, the latest observed prices are available each day. In the other, the model has to live with its own predictions for fifteen successive trading days.

The source series consists of daily highs for individual S&P 500 constituents. The exploratory comparison used AMZN and GOOGL. The reproducible experiment below selects one ticker at a time, using AMZN for the reported numbers.

![One 31-day training slice, aligned reconstruction and shifted targets, and the difference between a rolling observed window and a recursive forecast](assets/architecture.svg)

## Building the two targets

Sort one symbol chronologically and reserve the last 20% of observations. Fit min–max scaling on the training period. Each 31-day training slice yields an input covering days 1–30. The reconstruction target is days 1–30 again, and the prediction target is days 2–31. This lets the forecast branch learn at each position even though evaluation uses its last output.

![Thirty hidden vectors travel between the two LSTMs in each independent branch](assets/recurrent-branches.svg)

Two independent branches each use a **1 → 32 LSTM encoder** and a **32 → 1 LSTM decoder**. The encoder sends the whole sequence of hidden outputs to the decoder. Adam minimizes the sum of the two MSEs. For recursive inference, discard the oldest day, append the newest predicted high and feed the resulting 30-day window back through the forecast branch. [Training and rollout implementation](src/experiment.py)

![Historical reconstruction, next-day prediction and training traces on the stock data](assets/joint-reconstruction.png)

## What happens after the chronological split?

| Evaluation on AMZN | Forecast origins and information available | MAE in price units |
| --- | --- | ---: |
| Recurrent one-step forecast | 202 origins, latest observed high available at each origin | 150.14 |
| Persistence baseline | Same 202 origins, predict the most recent observed high | 8.13 |
| Recursive recurrent forecast | One origin, first 15 held-out days, no later observations supplied | 19.14 |

![Measured AMZN forecasts across the chronological holdout and in the first recursive rollout](assets/holdout-forecasts.svg)

The CPU run used 805 training days, 30 epochs and seed 42. The time series shows where the errors accumulate. As observed highs rise above the training maximum, the recurrent forecast levels off. The decoder emits a bounded LSTM hidden output directly, while a new high above the training maximum has a scaled target greater than one. The recursive row covers a shorter period from a single starting date, so its smaller MAE cannot establish an advantage over one-step prediction.

## Getting started

Use Python 3.11 and the S&P 500 daily stock price data from Kaggle. The runner accepts the downloaded ZIP directly. Select another ticker with the symbol option.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
curl -fL https://www.kaggle.com/api/v1/datasets/download/gauravmehta13/sp-500-stock-prices -o prices.zip
python src/experiment.py prices.zip --symbol AMZN
```

[Dataset and column definitions](https://www.kaggle.com/datasets/gauravmehta13/sp-500-stock-prices)
