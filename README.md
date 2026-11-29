# Reconstructing a price window and forecasting beyond it

## The problem

A recurrent model can trace the last month of daily highs and still make a poor forecast for tomorrow. This experiment trains it on both tasks, then tests it in two settings. In one, the latest observed prices are available each day. In the other, the model has to live with its own predictions for fifteen successive trading days.

The source series consists of daily highs for individual S&P 500 constituents. The exploratory comparison used AMZN and GOOGL. The reproducible experiment below selects one ticker at a time, using AMZN for the reported numbers.

The forecasting contract is specific. A record contributes one scalar, the highest traded price for that symbol on that trading day. The target is the next recorded trading day's high in the same price units. Weekends and holidays introduce calendar gaps but do not create artificial observations. The task uses a price level, so a change in the typical level between training and evaluation affects what the decoder has to express.

A useful reference is available without training a model. At the end of a day, its high is already known. Reusing that value as tomorrow's forecast tests whether the learned model adds information beyond the persistence of successive observations. Reconstruction has a different information boundary: it receives the very observations it is asked to reproduce. Its loss is valuable for examining representation quality but cannot stand in for a forecasting benchmark.

## Recurrent architecture and time alignment

![One 31-day training slice, aligned reconstruction and shifted targets, and the difference between a rolling observed window and a recursive forecast](assets/architecture.svg)

## Building the two targets

Sort one symbol chronologically and reserve the last 20% of observations. Fit min–max scaling on the training period. Each 31-day training slice yields an input covering days 1–30. The reconstruction target is days 1–30 again, and the prediction target is days 2–31. This lets the forecast branch learn at each position even though evaluation uses its last output.

![Thirty hidden vectors travel between the two LSTMs in each independent branch](assets/recurrent-branches.svg)

Two independent branches each use a **1 → 32 LSTM encoder** and a **32 → 1 LSTM decoder**. The encoder sends the whole sequence of hidden outputs to the decoder. Adam minimizes the sum of the two MSEs. For recursive inference, discard the oldest day, append the newest predicted high and feed the resulting 30-day window back through the forecast branch. [Training and rollout implementation](src/experiment.py)

![Historical reconstruction, next-day prediction and training traces on the stock data](assets/joint-reconstruction.png)

### Where the training examples end

For the reported AMZN split the training period spans 2 January 2014 through 14 March 2017. Evaluation runs from 15 March through 29 December 2017. The 805 training observations provide **775 overlapping slices of length 31**. Neighboring slices share 30 values. They increase the number of training examples available to the optimizer, but do not constitute 775 independent market histories. The code shuffles slices only after assigning all dates to their chronological partitions.

A first held-out prediction needs thirty observed inputs. The runner supplies these from the end of the training period. The second held-out one-step prediction can legitimately use the first actual held-out high because that high would then have been observed. The recursive experiment has a single origin and must use its first prediction in that position instead. This distinction affects even a baseline algorithm. A persistence forecast refreshed each day can move, whereas a persistence forecast rolled out from one date stays at the last known value for the entire horizon.

Although both recurrent branches are optimized together, they have separate parameter sets. A reconstruction error changes the reconstruction branch's gradients. The forecast decoder learns from the shifted targets. The experiment therefore tests two related learning tasks under one procedure. Good reconstruction by the first branch does not establish that its learned parameters were transferred to the second.

## What happens after the chronological split?

| Evaluation on AMZN | Forecast origins and information available | MAE in price units |
| --- | --- | ---: |
| Recurrent one-step forecast | 202 origins, latest observed high available at each origin | 150.14 |
| Persistence baseline | Same 202 origins, predict the most recent observed high | 8.13 |
| Recursive recurrent forecast | One origin, first 15 held-out days, no later observations supplied | 19.14 |

![Measured AMZN forecasts across the chronological holdout and in the first recursive rollout](assets/holdout-forecasts.svg)

The CPU run used 805 training days, 30 epochs and seed 42. The time series shows where the errors accumulate. As observed highs rise above the training maximum, the recurrent forecast levels off. The decoder emits a bounded LSTM hidden output directly, while a new high above the training maximum has a scaled target greater than one. The recursive row covers a shorter period from a single starting date, so its smaller MAE cannot establish an advantage over one-step prediction.

### A quantitative limit imposed by the output layer

The training highs span **290.42 to 860.86**. A standard LSTM hidden output is bounded by its output gate multiplied by a hyperbolic tangent. Here the scalar decoder hidden output goes straight to the loss, with no learned linear projection afterward. Its inverse-scaled forecast therefore cannot exceed 860.86. Of the 202 held-out highs, **193 exceed that ceiling**.

For an observation above 860.86, even a predictor that knew the future and returned the highest representable value would miss by at least the excess. Average those positive excesses over all 202 days, assigning a lower bound of zero to the other days, and the result is **148.87 MAE**. The model's measured one-step MAE is 150.14. This calculation explains most of that error using the output range and the actual holdout distribution alone. It also puts a limit on what longer training of this same output design could accomplish on this interval.

For a matched fifteen-day comparison, the last available training high was **853.75**. Repeating it for all fifteen days gives **14.01 MAE**, compared with **19.14** for the recursive model. Refreshing persistence with the actual previous day's high on those same dates gives **5.87**, but uses new observations after the origin. Reporting the information available at each forecast is essential to reading these numbers.

The output-ceiling diagnostic can be checked from the prepared array of highs alone. In this calculation `highs` contains the chronologically sorted observations of a single symbol.

```python
split = int(0.8 * len(highs))
ceiling = highs[:split].max()
excess = (highs[split:] - ceiling).clip(0, None)  # NumPy array
print((excess > 0).sum(), excess.mean())
```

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
