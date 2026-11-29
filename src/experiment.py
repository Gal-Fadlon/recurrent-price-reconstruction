"""Measure next-day and recursive error on a chronological holdout."""
import argparse
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader


class SequenceBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(1, 32, batch_first=True)
        self.decoder = nn.LSTM(32, 1, batch_first=True)

    def forward(self, prices):
        features, _ = self.encoder(prices)
        values, _ = self.decoder(features)
        return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prices', help='Kaggle CSV or single-CSV ZIP')
    parser.add_argument('--symbol', default='AMZN')
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    frame = pd.read_csv(args.prices, usecols=['date', 'symbol', 'high'], parse_dates=['date'])
    series = frame.loc[frame.symbol == args.symbol].dropna().sort_values('date').drop_duplicates('date')
    values = torch.tensor(series.high.to_numpy(), dtype=torch.float32)
    split = int(0.8 * len(values))
    if split < 31 or len(values) - split < 15:
        parser.error('The selected symbol needs at least 31 training and 15 holdout observations.')
    low, high = values[:split].min(), values[:split].max()
    scale = high - low
    if scale <= 0:
        parser.error('Training prices must vary.')
    normalized = (values - low) / scale
    train = normalized[:split].unfold(0, 31, 1).unsqueeze(-1)
    recon, forecast = SequenceBranch(), SequenceBranch()
    parameters = list(recon.parameters()) + list(forecast.parameters())
    optimizer = torch.optim.Adam(parameters, lr=0.01)
    for _ in range(args.epochs):
        for window in DataLoader(train, batch_size=32, shuffle=True):
            x, target = window[:, :-1], window[:, 1:]
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(recon(x), x) + nn.functional.mse_loss(forecast(x), target)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 2)
            optimizer.step()
    with torch.no_grad():
        windows = normalized[split-30:].unfold(0, 31, 1)
        x = windows[:, :-1].unsqueeze(-1)
        last = x[:, -1, 0]
        truth = windows[:, -1]
        pred = forecast(x)[:, -1, 0]
        rolling = x[:1]
        predictions = []
        for _ in range(15):
            following = forecast(rolling)[:, -1:]
            predictions.append(following.item())
            rolling = torch.cat((rolling[:, 1:], following), dim=1)
        print(f'{args.symbol}: {split} training days, {len(truth)} held-out days')
        print(f'One-step MAE: {((pred-truth).abs().mean()*scale).item():.2f}')
        print(f'Persistence MAE: {((last-truth).abs().mean()*scale).item():.2f}')
        print(f'First 15-day recursive MAE: {((torch.tensor(predictions)-truth[:15]).abs().mean()*scale).item():.2f}')


if __name__ == '__main__':
    main()
