"""Train a sliding-window MLP using 12 shared moisture values.
Run: python train_window_mlp.py
Requires TensorFlow, NumPy and pandas.
A plain MLP with 209 parameters, not an LSTM or a paper reproduction.
The first reading is copied into the history; only one startup packet is sent.
Training/validation/test use chronological 60/20/20 time boundaries.
"""

from pathlib import Path

import hashlib

import os

import numpy as np

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / 'dataset' / 'Manzano2022COMPAG_data.csv'

MODEL_PATH = BASE_DIR / 'window_mlp_model.npz'

KERAS_PATH = BASE_DIR / 'window_mlp_model.keras'

LOOKBACK = 12
INTERVAL = '20min'

THRESHOLD = 1.0

DRY_LIMIT = 35.0

DRY_MINUTES = 40

EPOCHS = 80

PATIENCE = 12

ALPHAS = (0.25, 0.5, 0.75, 1.0)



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



def split_data(series):
    # Use common time boundaries across all sensors, never random rows.
    times = pd.DatetimeIndex(sorted({t for s in series for t in s.dropna().index}))
    if len(times) < 10:
        raise ValueError('Not enough timestamps for a 60/20/20 split.')
    val_start = times[int(len(times) * .6)]
    test_start = times[int(len(times) * .8)]
    train = [s.loc[s.index < val_start] for s in series]
    val = [s.loc[(s.index >= val_start) & (s.index < test_start)] for s in series]
    return train, val, val_start, test_start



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



def measured_examples(series, scale):
    x, y = [], []
    for s in series:
        values = s.to_numpy(dtype='float32')
        for i in range(LOOKBACK, len(values)):
            w = values[i-LOOKBACK:i+1]
            if np.isfinite(w).all():
                x.append(features(w[:-1], scale))
                y.append((w[-1]-w[-2])/scale)
    return np.asarray(x, dtype='float32').reshape(-1, LOOKBACK-1), np.asarray(y, dtype='float32')



def rank(stats, baseline):
    # First seek <= baseline MAE AND RMSE, then minimize transmissions.
    mae_ratio = stats['MAE'] / max(baseline['MAE'], 1e-12)
    rmse_ratio = stats['RMSE'] / max(baseline['RMSE'], 1e-12)
    feasible = stats['MAE'] <= baseline['MAE'] + 1e-10 and stats['RMSE'] <= baseline['RMSE'] + 1e-10
    if feasible:
        return (0, stats['Sent'], stats['MAE'], stats['RMSE'])
    return (1, max(mae_ratio, rmse_ratio), stats['Sent'], stats['MAE'])



def show(baseline, mlp):
    print(pd.DataFrame([{'Method': 'Basic SoD', **baseline},
                        {'Method': 'Window MLP', **mlp}]).round(4).to_string(index=False))



def train():
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    series, fingerprint = load_data()
    training, validation, val_start, test_start = split_data(series)
    changes = np.concatenate([s.diff().dropna().to_numpy() for s in training])
    scale = float(changes.std()) if len(changes) else 1.0
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    mx, my = measured_examples(training, scale)
    baseline, bx, by = simulate(training, collect=True, scale=scale)
    if len(mx) == 0 or len(bx) == 0:
        raise ValueError('Not enough continuous training observations.')
    base_x, base_y = np.concatenate([mx, bx]), np.concatenate([my, by])
    fit_x, fit_y = base_x, base_y
    val_base, _, _ = simulate(validation)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(LOOKBACK-1,)),
        tf.keras.layers.Dense(16, activation='relu',
                              kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        tf.keras.layers.Dense(1, kernel_initializer='zeros', bias_initializer='zeros')])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001, clipnorm=1.0),
                  loss="mae")
    rng = np.random.default_rng(42)
    best_rank = best_weights = best_stats = None
    best_alpha, best_epoch, stale = 1.0, 0, 0
    print('Training 12-reading MLP. Test period is reserved.')
    for epoch in range(1, EPOCHS+1):
        order = rng.permutation(len(fit_y))
        for start in range(0, len(order), 64):
            batch = order[start:start+64]
            model.train_on_batch(fit_x[batch], fit_y[batch, None])
        w1, b1, w2, b2 = model.get_weights()
        weights = dict(W1=w1, b1=b1, W2=w2, b2=b2, scale=scale)
        candidates = [(simulate(validation, weights, a)[0], a) for a in ALPHAS]
        stats, alpha = min(candidates, key=lambda v: rank(v[0], val_base))
        candidate_rank = rank(stats, val_base)
        if best_rank is None or candidate_rank < best_rank:
            best_rank, best_stats, best_alpha = candidate_rank, stats, alpha
            best_weights = {k: np.array(v, copy=True) for k, v in weights.items()}
            best_epoch, stale = epoch, 0
            # Save immediately, including when training is later interrupted.
            temp = MODEL_PATH.with_suffix('.tmp')
            with temp.open('wb') as stream:
                np.savez(stream, **best_weights, alpha=best_alpha,
                         validation_start=str(val_start), test_start=str(test_start),
                         data_sha256=fingerprint, interval=INTERVAL, threshold=THRESHOLD,
                         dry_limit=DRY_LIMIT, dry_minutes=DRY_MINUTES,
                         epoch=best_epoch, lookback=LOOKBACK, architecture='12 shared readings to 11 differences to 16 ReLU to 1 change')
            os.replace(temp, MODEL_PATH)
        else:
            stale += 1
        # Teach the network about its own estimated histories, using train data only.
        if epoch % 10 == 0:
            _, fx, fy = simulate(training, weights, alpha, collect=True, scale=scale)
            selected = rng.choice(len(fy), size=min(len(fy), len(base_y)), replace=False)
            fit_x = np.concatenate([base_x, fx[selected]])
            fit_y = np.concatenate([base_y, fy[selected]])
        if stale >= PATIENCE:
            break
    model.set_weights([best_weights[k] for k in ('W1', 'b1', 'W2', 'b2')])
    model.save(KERAS_PATH)
    print('\nValidation results:')
    show(val_base, best_stats)
    print(f'\nSaved {MODEL_PATH.name} and {KERAS_PATH.name} (epoch {best_epoch}).')
    if best_rank[0] != 0:
        print('The selected model did not meet both baseline validation error limits.')
    print('Test data has not been evaluated. Run: python test_window_mlp.py')



if __name__ == "__main__":
    train()
