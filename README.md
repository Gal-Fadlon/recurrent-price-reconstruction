# Reconstructing daily highs and forecasting the next observation

A 30-day price window supplies two targets. One recurrent branch reconstructs the observed window. A second learns the same sequence shifted forward by one day. The experiment measures how much of the reconstruction quality carries over to an unseen next observation.

![Original training losses, reconstructions and next-day predictions](assets/joint-reconstruction.png)

## Temporal holdout

The runner sorts one symbol by date, reserves the final 20% for evaluation and fits a min–max scale using only the training period. Each branch has a 32-unit LSTM encoder followed by a one-output LSTM decoder. Adam minimizes the sum of the two mean squared errors. During recursive evaluation, each new prediction replaces the oldest value in the input window.

A CPU run on AMZN used **805 training days and 202 held-out days**, 30 epochs and seed 42. Errors are in the original price units.

| Evaluation | Mean absolute error |
| --- | ---: |
| One trading day ahead, recurrent model | 150.14 |
| One trading day ahead, previous observed high | 8.13 |
| First 15 held-out days, recursive rollout | 19.14 |

The persistence baseline wins the one-day comparison by a wide margin. The decoder's bounded LSTM output constrains its range after inverse scaling, particularly when prices rise beyond the training range. The 15-day row uses one origin and a different evaluation window. The figure above comes from the earlier exploratory run.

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
