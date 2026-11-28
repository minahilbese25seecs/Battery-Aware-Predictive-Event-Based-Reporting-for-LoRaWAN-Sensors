"""
Frozen-settings comparison of Basic SoD and the trained MLP on a NEW dataset
(InfluxDB export with _time, _value, _field, devaddr).

Needs:
  moisture_feedback_v2.npz   (made by train_feedback_mlp.py)
  testing_dataset.csv        (same folder as this script, or in dataset/)
Optional:
  dataset/Manzano2022COMPAG_data.csv  (only used for the overlap check)
"""

from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

WEIGHTS_PATH = BASE_DIR / "moisture_feedback_v2.npz"
TRAIN_CSV_PATH = BASE_DIR / "dataset" / "Manzano2022COMPAG_data.csv"

TEST_CANDIDATES = [
    BASE_DIR / "testing_dataset.csv",
    BASE_DIR / "dataset" / "testing dataset.csv",
]


# ================= FROZEN SETTINGS =================

THRESHOLD = 1.0
ALPHA = 1.0
MIN_STRETCH_READINGS = 24

FIELD = "water_SOIL"         # soil moisture in the new file

# None = use the whole new file.
# Set to "after_test_start" to use only data later than the original
# test split (use this if the overlap check shows the files share data).
EVAL_FROM = None

DRY_LIMIT = 35.0
DRY_DURATION = pd.Timedelta(minutes=40)

# Must match the training script.
HIST_LEN = 4
STEPS_CAP = 24
FEATURE_CLIP = 10.0

# ===================================================


# ---------- Loading ----------

def load_influx(path):
    """Reads an InfluxDB annotated CSV and returns {device: 20-min series}."""
    raw = pd.read_csv(path, header=None, dtype=str, low_memory=False)

    header_row = raw.index[raw.eq("_time").any(axis=1)][0]
    raw.columns = raw.loc[header_row]
    data = raw.loc[header_row + 1:]

    # Drop annotation lines and repeated header lines.
    first = data.iloc[:, 0].fillna("")
    data = data[~first.str.startswith("#")]
    data = data[data["_time"] != "_time"]

    data = data[data["_field"] == FIELD]

    if data.empty:
        raise ValueError(f"No rows with _field == {FIELD!r}.")

    frame = pd.DataFrame({
        "Node_ID": data["devaddr"].to_numpy(),
        "t": pd.to_datetime(data["_time"]).dt.tz_localize(None).to_numpy(),
        "Moist": pd.to_numeric(data["_value"], errors="raise").to_numpy(),
    })

    if frame.isna().any().any():
        raise ValueError("Required columns contain missing values.")

    if not np.isfinite(frame["Moist"]).all():
        raise ValueError("Moisture contains invalid numerical values.")

    frame = frame.sort_values(["Node_ID", "t"])

    regular = {}

    for node_id, node in frame.groupby("Node_ID"):
        regular[node_id] = (
            node.set_index("t")["Moist"]
            .resample("20min", closed="right", label="right")
            .last()
        )

    return regular, frame


def load_weights():
    with np.load(WEIGHTS_PATH) as f:
        weights = {
            "W1": f["W1"],
            "b1": f["b1"],
            "W2": f["W2"],
            "b2": f["b2"],
            "scale": float(f["scale"]),
        }
        test_start = pd.Timestamp(str(f["test_start"]))

    if not np.isfinite(weights["scale"]) or weights["scale"] <= 0:
        raise ValueError("Invalid saved scale.")

    return weights, test_start


def overlap_check(new_frame):
    """How many new readings also appear in the training file?"""
    if not TRAIN_CSV_PATH.exists():
        print("Overlap check skipped (training CSV not found).")
        return

    old = pd.read_csv(TRAIN_CSV_PATH)
    old["t"] = pd.to_datetime(old["t"], format="%m/%d/%Y %H:%M")
    old["Moist"] = pd.to_numeric(old["Moist"], errors="coerce")

    print("Training file range:", old["t"].min(), "to", old["t"].max())
    print("New file range:     ", new_frame["t"].min(),
          "to", new_frame["t"].max())

    old_keys = set(zip(old["t"], old["Moist"].round(2)))
    best = 0.0
    best_shift = 0

    # Try a few hour shifts in case one file is in local time.
    for hours in range(-3, 4):
        shifted = new_frame["t"] + pd.Timedelta(hours=hours)
        keys = zip(shifted, new_frame["Moist"].round(2))
        share = np.mean([k in old_keys for k in keys])

        if share > best:
            best, best_shift = share, hours

    print(
        f"Readings also found in the training file: {100 * best:.1f}% "
        f"(time shift {best_shift:+d} h)"
    )

    if best > 0.2:
        print(
            "WARNING: the files share data, so this is NOT fully unseen. "
            "Consider EVAL_FROM = 'after_test_start'."
        )


# ---------- Model and simulation (identical to the validated code) ----------

def split_stretches(readings, min_len):
    present = readings.notna()
    block_ids = present.ne(present.shift()).cumsum()

    stretches = []

    for _, group in readings.groupby(block_ids):
        if group.isna().any():
            continue

        if len(group) >= min_len:
            stretches.append(group)

    return stretches


def make_features(hist, steps_since, scale):
    last = hist[-1]

    features = np.array(
        [
            (hist[-4] - last) / scale,
            (hist[-3] - last) / scale,
            (hist[-2] - last) / scale,
            min(steps_since, STEPS_CAP) / STEPS_CAP,
        ],
        dtype=np.float32,
    )

    return np.clip(features, -FEATURE_CLIP, FEATURE_CLIP)


def predict_change_scaled(features, weights):
    hidden = np.maximum(features @ weights["W1"] + weights["b1"], 0.0)
    return float((hidden @ weights["W2"] + weights["b2"])[0])


def estimate_next(method, hist, steps_since, weights):
    last = hist[-1]

    if method == "Basic SoD":
        return last

    if method == "Feedback MLP":
        scale = weights["scale"]
        features = make_features(hist, steps_since, scale)
        change = ALPHA * predict_change_scaled(features, weights) * scale
        change = float(np.clip(change, -THRESHOLD, THRESHOLD))

        return last + change

    raise ValueError(f"Unknown method: {method}")


def run_stretch(readings, method, weights):
    sent = 0
    abs_err = 0.0
    sq_err = 0.0

    hist = None
    steps_since = 0

    status = "OK"
    dry_since = None

    for time, actual in readings.items():
        actual = float(actual)
        previous_status = status

        if actual < DRY_LIMIT:
            if dry_since is None:
                dry_since = time

            if time - dry_since >= DRY_DURATION:
                status = "DRY"
        else:
            dry_since = None
            status = "OK"

        status_changed = status != previous_status

        if hist is None:
            send = True
            estimate = actual
        else:
            estimate = estimate_next(method, hist, steps_since, weights)
            send = status_changed or abs(actual - estimate) > THRESHOLD

        if send:
            sent += 1
            server_value = actual
            steps_since = 0
        else:
            server_value = estimate
            steps_since += 1

        if hist is None:
            hist = [server_value] * HIST_LEN
        else:
            hist = hist[1:] + [server_value]

        error = actual - server_value
        abs_err += abs(error)
        sq_err += error * error

    return {
        "Readings": len(readings),
        "Sent": sent,
        "Total_error": abs_err,
        "Total_squared_error": sq_err,
    }


# ---------- Main ----------

def main():
    test_path = next((p for p in TEST_CANDIDATES if p.exists()), None)

    if test_path is None:
        raise FileNotFoundError(
            "testing_dataset.csv not found next to this script."
        )

    weights, test_start = load_weights()
    regular_data, new_frame = load_influx(test_path)

    print("FINAL RESULTS ON NEW DATA (frozen settings)")
    print("File:", test_path.name)
    print("Field:", FIELD)
    print("Devices:", len(regular_data))
    print("Threshold:", THRESHOLD)
    print("Alpha:", ALPHA)
    print("Delivery assumption: every packet arrives.")
    print()

    overlap_check(new_frame)

    if EVAL_FROM == "after_test_start":
        print("Evaluating only data from", test_start)

    stretches = []
    available_readings = 0

    for node_id, readings in regular_data.items():
        part = readings

        if EVAL_FROM == "after_test_start":
            part = readings[readings.index >= test_start]

        available_readings += int(part.notna().sum())

        for stretch in split_stretches(part, MIN_STRETCH_READINGS):
            stretches.append((node_id, stretch))

    included_readings = sum(len(s) for _, s in stretches)

    if not stretches:
        raise ValueError("No eligible stretches.")

    print("\nStretches included:", len(stretches))
    print("Available readings:", available_readings)
    print("Included readings:", included_readings)
    print(f"Coverage: {100 * included_readings / available_readings:.2f}%")

    methods = ["Basic SoD", "Feedback MLP"]

    totals = {
        m: {"Readings": 0, "Sent": 0,
            "Total_error": 0.0, "Total_squared_error": 0.0}
        for m in methods
    }

    per_node = {}

    for node_id, stretch in stretches:
        for method in methods:
            stats = run_stretch(stretch, method, weights)

            for key in totals[method]:
                totals[method][key] += stats[key]

            row = per_node.setdefault(
                node_id,
                {m: {"Readings": 0, "Sent": 0} for m in methods}
            )
            row[method]["Readings"] += stats["Readings"]
            row[method]["Sent"] += stats["Sent"]

    results = {}

    for method in methods:
        t = totals[method]
        count = t["Readings"]

        results[method] = {
            "Sent": t["Sent"],
            "Reduction": 100 * (1 - t["Sent"] / count),
            "MAE": t["Total_error"] / count,
            "RMSE": np.sqrt(t["Total_squared_error"] / count),
        }

        print(f"\n{method}")
        print("Readings:", count)
        print("Packets sent:", t["Sent"])
        print("Packets skipped:", count - t["Sent"])
        print(f"Transmission reduction: {results[method]['Reduction']:.2f}%")
        print(f"Server MAE: {results[method]['MAE']:.4f}")
        print(f"Server RMSE: {results[method]['RMSE']:.4f}")

    sod = results["Basic SoD"]
    mlp = results["Feedback MLP"]
    saved = sod["Sent"] - mlp["Sent"]

    print("\nMLP compared with Basic SoD")
    print(f"Packets saved: {saved} ({100 * saved / sod['Sent']:.1f}% fewer)")
    print(f"MAE change: {mlp['MAE'] - sod['MAE']:+.4f}")
    print(f"RMSE change: {mlp['RMSE'] - sod['RMSE']:+.4f}")

    print("\nPer device (packets sent)")
    print(f"{'Device':<14}{'Readings':>10}{'SoD':>8}{'MLP':>8}{'Saved':>8}")

    wins = 0

    for node_id, row in per_node.items():
        sod_sent = row["Basic SoD"]["Sent"]
        mlp_sent = row["Feedback MLP"]["Sent"]
        wins += int(mlp_sent < sod_sent)

        print(
            f"{str(node_id):<14}"
            f"{row['Basic SoD']['Readings']:>10}"
            f"{sod_sent:>8}"
            f"{mlp_sent:>8}"
            f"{sod_sent - mlp_sent:>8}"
        )

    print(f"\nMLP sent fewer packets on {wins} of {len(per_node)} devices.")
    print(
        "Raw data is used as is, including zero readings. "
        "MCU inference energy and packet loss are not included."
    )


if __name__ == "__main__":
    main()
