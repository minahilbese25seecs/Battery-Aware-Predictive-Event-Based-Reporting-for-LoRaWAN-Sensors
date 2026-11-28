"""Test the saved 12-reading MLP against Basic SoD on the final 20%.
Run: python test_window_mlp.py
Needs NumPy and pandas only. Standalone; no training-file import.
Place the same dataset CSV and window_mlp_model.npz beside this script.
"""

from pathlib import Path

import hashlib

import numpy as np

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / 'dataset' / 'Manzano2022COMPAG_data.csv'

MODEL_PATH = BASE_DIR / 'window_mlp_model.npz'

LOOKBACK = 12
INTERVAL = '20min'

THRESHOLD = 1.0

DRY_LIMIT = 35.0

DRY_MINUTES = 40



def load_data():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f'Place the dataset here: {CSV_PATH}')
    data = pd.read_csv(CSV_PATH)
    data['t'] = pd.to_datetime(data['t'], format='%m/%d/%Y %H:%M')
    data['Moist'] = pd.to_numeric(data['Moist'], errors='raise')
    if data[['Node_ID', 't', 'Moist']].isna().any().any():
        raise ValueError('Required source columns contain missing values.')
    if not np.isfinite(data['Moist']).all():
        raise ValueError('Moisture contains infinite values.')
    series = []
    for _, node in data.sort_values(['Node_ID', 't']).groupby('Node_ID'):
        s = node.set_index('t')['Moist'].resample(
            INTERVAL, closed='right', label='right').last()
        series.append(s)
    if not series:
        raise ValueError('No sensors found.')
    fingerprint = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()
    return series, fingerprint



def features(history, scale):
    # Twelve shared values become eleven differences from the latest value.
    # This preserves the temporal shape without depending on absolute moisture.
    values = np.asarray(history, dtype='float32')
    if values.shape != (LOOKBACK,):
        raise ValueError(f'Expected {LOOKBACK} shared history values.')
    return np.clip((values[:-1] - values[-1]) / scale, -10, 10)



def estimate(history, weights, alpha):
    x = features(history, float(weights['scale']))
    hidden = np.maximum(x @ weights['W1'] + weights['b1'], 0.0)
    change = float((hidden @ weights['W2'] + weights['b2']).ravel()[0])
    change = np.clip(alpha * change * float(weights['scale']), -THRESHOLD, THRESHOLD)
    return history[-1] + float(change)



def simulate(series, weights=None, alpha=1.0, collect=False, scale=1.0):
    n = sent = 0
    absolute_error = squared_error = 0.0
    inputs, targets = [], []
    slot = pd.Timedelta(INTERVAL)
    duration = pd.Timedelta(minutes=DRY_MINUTES)
    for readings in series:
        history = None
        previous_time = dry_since = None
        status = 'OK'
        for time, actual in readings.items():
            if pd.isna(actual):
                history = previous_time = dry_since = None
                status = 'OK'
                continue
            if previous_time is not None and time-previous_time != slot:
                history = dry_since = None
                status = 'OK'
            actual = float(actual)
            previous_status = status
            if actual < DRY_LIMIT:
                if dry_since is None:
                    dry_since = time
                if time-dry_since >= duration:
                    status = 'DRY'
            else:
                status, dry_since = 'OK', None
            if history is None:
                prediction, send = actual, True
            else:
                if collect:
                    inputs.append(features(history, scale))
                    targets.append((actual-history[-1]) / scale)
                prediction = history[-1] if weights is None else estimate(history, weights, alpha)
                send = abs(actual-prediction) > THRESHOLD or status != previous_status
            value = actual if send else prediction
            sent += int(send)
            n += 1
            error = actual-value
            absolute_error += abs(error)
            squared_error += error*error
            history = [value]*LOOKBACK if history is None else history[1:]+[value]
            previous_time = time
    if n == 0:
        raise ValueError('This data period has no valid readings.')
    stats = {'Readings': n, 'Sent': sent, 'Skipped': n-sent,
             'Reduction_%': 100*(1-sent/n), 'MAE': absolute_error/n,
             'RMSE': float(np.sqrt(squared_error/n))}
    return stats, np.asarray(inputs, dtype='float32').reshape(-1, LOOKBACK-1), np.asarray(targets, dtype='float32')



def show(baseline, mlp):
    print(pd.DataFrame([{'Method': 'Basic SoD', **baseline},
                        {'Method': 'Window MLP', **mlp}]).round(4).to_string(index=False))



def test():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError('Run: python train_window_mlp.py')
    with np.load(MODEL_PATH, allow_pickle=False) as z:
        weights = {k: z[k] for k in z.files}
    if int(weights.get('lookback', -1)) != LOOKBACK:
        raise ValueError('Use window_mlp_model.npz from train_window_mlp.py.')
    series, fingerprint = load_data()
    if fingerprint != str(weights['data_sha256']):
        raise ValueError('Dataset differs from training. Use the same original CSV for this test.')
    if (str(weights['interval']) != INTERVAL or float(weights['threshold']) != THRESHOLD
            or float(weights['dry_limit']) != DRY_LIMIT or int(weights['dry_minutes']) != DRY_MINUTES):
        raise ValueError('Reporting settings differ from the saved training settings.')
    start = pd.Timestamp(str(weights['test_start']))
    testing = [s.loc[s.index >= start] for s in series]
    show(simulate(testing)[0], simulate(testing, weights, float(weights['alpha']))[0])



if __name__ == "__main__":
    test()
