from pathlib import Path
import argparse, zipfile, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

URL = 'https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip'


def get_data(root, smoke=False):
    raw = root / 'data' / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    txt = raw / 'LD2011_2014.txt'
    if not txt.exists():
        zpath = raw / 'electricity.zip'
        print('Downloading the official UCI dataset...')
        urllib.request.urlretrieve(URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            names = [n for n in z.namelist() if n.endswith('.txt')]
            if not names:
                raise RuntimeError('No TXT data file found in the UCI archive.')
            z.extract(names[0], raw)
            extracted = raw / names[0]
            if extracted != txt:
                extracted.rename(txt)
    print('Reading real electricity data...')
    df = pd.read_csv(txt, sep=';', decimal=',', index_col=0,
                     nrows=20000 if smoke else None)
    df.index = pd.to_datetime(df.index, errors='coerce')
    df = df.apply(pd.to_numeric, errors='coerce').dropna(axis=1, how='all')
    # The paper uses the first three real client series, aggregated hourly.
    return df.iloc[:, :3].sum(axis=1).resample('1h').sum().dropna()


def make_features(series):
    x = pd.DataFrame({'y': series})
    for lag in [1, 24, 168]:
        x[f'lag_{lag}'] = series.shift(lag)
    x['hour'] = x.index.hour
    x['dow'] = x.index.dayofweek
    return x.dropna()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='quick run on a real data prefix')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = root / 'results'
    out.mkdir(exist_ok=True)

    data = make_features(get_data(root, args.smoke))
    n = len(data)
    train_end, val_end = int(.6*n), int(.8*n)
    train, val, test = data.iloc[:train_end], data.iloc[train_end:val_end], data.iloc[val_end:]
    features = ['lag_1', 'lag_24', 'lag_168', 'hour', 'dow']

    model = Ridge(alpha=1.0).fit(train[features], train.y)
    pred = model.predict(test[features])
    naive = test['lag_24'].to_numpy()

    # Calibrate a nominal 90% split-conformal interval on validation only.
    val_pred = model.predict(val[features])
    radius = np.quantile(np.abs(val.y.to_numpy() - val_pred), .90, method='higher')
    lower, upper = pred - radius, pred + radius

    rows = [
        {'split': 'temporal_test', 'model': 'Ridge',
         'MAE': mean_absolute_error(test.y, pred),
         'RMSE': mean_squared_error(test.y, pred) ** .5,
         'coverage': np.mean((test.y.to_numpy() >= lower) & (test.y.to_numpy() <= upper)),
         'interval_width': np.mean(upper - lower)},
        {'split': 'temporal_test', 'model': 'SeasonalNaive24h',
         'MAE': mean_absolute_error(test.y, naive),
         'RMSE': mean_squared_error(test.y, naive) ** .5,
         'coverage': np.nan, 'interval_width': np.nan},
    ]
    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame({'timestamp': test.index, 'actual': test.y.to_numpy(),
                  'prediction': pred, 'lower_90': lower, 'upper_90': upper}).to_csv(
                      out / 'predictions.csv', index=False)

    plt.figure(figsize=(11, 4))
    show = min(300, len(test))
    plt.plot(test.index[:show], test.y.iloc[:show], label='actual')
    plt.plot(test.index[:show], pred[:show], label='Ridge')
    plt.fill_between(test.index[:show], lower[:show], upper[:show], alpha=.2,
                     label='90% conformal interval')
    plt.legend(); plt.tight_layout()
    plt.savefig(out / 'forecast_intervals.png', dpi=150)
    plt.close()
    print('\nFinished. Results:')
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'\nFiles saved in: {out}')


if __name__ == '__main__':
    main()
