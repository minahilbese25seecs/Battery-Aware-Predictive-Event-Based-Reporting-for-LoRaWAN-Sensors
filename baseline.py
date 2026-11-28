import pandas as pd

NODE_ID = None  # None = all nodes. Use 7 for only Node 7.

# Example settings for this simulation.
REPORT_THRESHOLD = 1.0
DRY_LIMIT = 35.0
DRY_DURATION = pd.Timedelta(minutes=40)
MAX_GAP = pd.Timedelta(minutes=25)


def simulate_node(node_id, readings):
    status = "OK"
    dry_since = None
    previous_time = None
    last_sent = None

    packets_sent = 0
    status_packets = 0
    total_error = 0.0

    for time, actual in readings.items():
        previous_status = status

        # Missing observations cannot count toward the dry timer.
        if previous_time is not None:
            if time - previous_time > MAX_GAP:
                dry_since = None

        # Update the soil status.
        if actual < DRY_LIMIT:
            if dry_since is None:
                dry_since = time

            if time - dry_since >= DRY_DURATION:
                status = "DRY"
        else:
            dry_since = None
            status = "OK"

        first_reading = last_sent is None
        status_changed = status != previous_status

        sod_triggered = (
            first_reading
            or abs(actual - last_sent) > REPORT_THRESHOLD
        )

        # Either trigger sends one packet with the reading and status.
        if sod_triggered or status_changed:
            packets_sent += 1
            last_sent = actual

            if status_changed:
                status_packets += 1

                print(
                    f"Node {node_id} | {time} | "
                    f"{previous_status} -> {status} | "
                    f"Moisture: {actual:.2f}%"
                )

        # Perfect delivery: the server displays the last sent reading.
        total_error += abs(actual - last_sent)
        previous_time = time

    return {
        "Node": node_id,
        "Readings": len(readings),
        "Sent": packets_sent,
        "Skipped": len(readings) - packets_sent,
        "Status_packets": status_packets,
        "Total_error": total_error,
    }


def main():
    data = pd.read_csv("dataset/Manzano2022COMPAG_data.csv")

    data["t"] = pd.to_datetime(
        data["t"],
        format="%m/%d/%Y %H:%M"
    )

    data["Moist"] = pd.to_numeric(data["Moist"], errors="raise")

    if data[["t", "Node_ID", "Moist"]].isna().any().any():
        raise ValueError(
            "Timestamp, node ID and moisture must contain no missing values."
        )

    if NODE_ID is not None:
        data = data.loc[data["Node_ID"] == NODE_ID]

    if data.empty:
        raise ValueError("No readings found for the selected node.")

    results = []

    for node_id, node in data.groupby("Node_ID"):
        # Average readings sharing a timestamp and sort by time.
        readings = node.groupby("t")["Moist"].mean().sort_index()
        results.append(simulate_node(node_id, readings))

    summary = pd.DataFrame(results)
    summary["MAE"] = summary["Total_error"] / summary["Readings"]

    print("\nResults per node")
    print(
        summary.drop(columns="Total_error")
        .round(3)
        .to_string(index=False)
    )

    total_readings = summary["Readings"].sum()
    total_sent = summary["Sent"].sum()
    overall_mae = summary["Total_error"].sum() / total_readings
    reduction = 100 * (1 - total_sent / total_readings)

    print(f"\nPeriodic reporting would send: {total_readings} packets")
    print(f"Basic SoD with status sent: {total_sent} packets")
    print(f"Packets skipped: {total_readings - total_sent}")
    print(f"Transmission reduction: {reduction:.2f}%")
    print(
        f"Status packets: {summary['Status_packets'].sum()} "
        "(already included in packets sent)"
    )
    print(f"Overall server MAE: {overall_mae:.3f} percentage points")


if __name__ == "__main__":
    main()