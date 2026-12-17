"""
host_hil_harness.py
------------------------------------------------------------------------
Host-side Hardware-in-the-Loop (HIL) simulation harness (Section 3.6,
Appendix B). Streams a solar meteorological CSV to the target MCU over a
serial (UART) interface, one observation per line, and logs the device's
returned forecast / drift-flag responses together with round-trip timing.

Protocol (matches Core/Src/main.cpp):
    HOST -> MCU : "<idx>,<ghi_actual>,<temperature>,<humidity>\n"
    MCU  -> HOST: "<idx>,<predicted_ghi>,<actual_ghi>,<abs_error>,<drift_flag>\n"

Usage:
    python host_hil_harness.py --port COM3 --baud 115200 --csv solar_data.csv
    python host_hil_harness.py --dry-run --csv solar_data.csv   # no MCU attached;
                                                                  # runs the identical
                                                                  # Python reference
                                                                  # model (Appendix B.2)
                                                                  # in place of the device.
------------------------------------------------------------------------
"""
import argparse
import csv
import os
import time
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ai_model"))


def run_hardware(port, baud, rows, log_path):
    import serial
    print(f"[HIL] Connecting to target MCU on {port} @ {baud} bps ...")
    ser = serial.Serial(port=port, baudrate=baud, timeout=2)
    time.sleep(2)  # allow MCU reset/initialization to complete
    banner = ser.readline().decode(errors="ignore").strip()
    print(f"[HIL] Device banner: {banner}")

    with open(log_path, "w", newline="") as logf:
        writer = csv.writer(logf)
        writer.writerow(["idx", "predicted_ghi", "actual_ghi", "abs_error", "drift_flag", "rtt_ms"])
        for row in rows:
            idx, ghi, temp, hum = row
            t0 = time.perf_counter()
            ser.write(f"{idx},{ghi},{temp},{hum}\n".encode())
            resp = ser.readline().decode(errors="ignore").strip()
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            parts = resp.split(",")
            if len(parts) == 5:
                writer.writerow(parts + [f"{rtt_ms:.2f}"])
                if parts[4] == "1":
                    print(f"[DRIFT ALERT] idx={parts[0]}  |error|={parts[3]}  rtt={rtt_ms:.1f} ms")
    ser.close()
    print(f"[HIL] Streaming complete. Log written to {log_path}")


def run_dry_run(rows, log_path):
    """
    Software-in-the-loop fallback: executes the identical Python reference
    model (model.py) and drift monitor (drift_monitor.py) used in Chapter
    Four, in place of physical hardware. Useful for validating the harness
    and protocol logic before, or in the absence of, a connected MCU.
    """
    import numpy as np
    from model import TinyCNNForecaster, make_windows, T_WINDOW, train
    from drift_monitor import PageHinkleyMonitor
    from dataset import generate_dataset, STEPS_PER_DAY

    print("[HIL][DRY-RUN] No physical MCU attached -- running the Python reference "
          "model and drift monitor locally to emulate on-device behaviour.")

    # Re-derive the same trained model and calibrated thresholds as Chapter Four.
    np.random.seed(1)
    d = generate_dataset(n_days=120, drift_start_day=70, seed=1)
    ghi_n = d["ghi"] / 1000.0
    train_end = 55 * STEPS_PER_DAY
    val_end = d["drift_onset_idx"]
    Xtr, ytr = make_windows(ghi_n[:train_end], T_WINDOW)
    Xval, yval = make_windows(ghi_n[train_end:val_end], T_WINDOW)
    model = TinyCNNForecaster(T=T_WINDOW, seed=0)
    train(model, Xtr, ytr, Xval, yval, epochs=60, batch_size=128, lr=0.01, verbose=False)

    monitor = PageHinkleyMonitor(baseline_error=21.13, noise_slack=7.40, alarm_threshold=105.64)
    window = []

    with open(log_path, "w", newline="") as logf:
        writer = csv.writer(logf)
        writer.writerow(["idx", "predicted_ghi", "actual_ghi", "abs_error", "drift_flag", "rtt_ms"])
        for row in rows:
            idx, ghi, temp, hum = row
            ghi = float(ghi)
            t0 = time.perf_counter()
            if len(window) < T_WINDOW:
                window.append(ghi / 1000.0)
                writer.writerow([idx, "NA", ghi, "NA", 0, f"{(time.perf_counter() - t0) * 1000:.3f}"])
                continue
            x = np.array(window, dtype=np.float32).reshape(1, T_WINDOW, 1)
            y_hat = float(model.forward(x)[0, 0]) * 1000.0
            abs_err = abs(ghi - y_hat)
            flag = monitor.update_and_detect(ghi, y_hat)
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            writer.writerow([idx, f"{y_hat:.2f}", ghi, f"{abs_err:.2f}", int(flag), f"{rtt_ms:.3f}"])
            if flag:
                print(f"[DRIFT ALERT] idx={idx}  |error|={abs_err:.2f}")
            window.pop(0)
            window.append(ghi / 1000.0)
    print(f"[HIL][DRY-RUN] Complete. Log written to {log_path}")


def main():
    ap = argparse.ArgumentParser(description="HIL simulation harness for the on-device drift detector.")
    ap.add_argument("--csv", required=True, help="CSV file with columns idx,ghi,temperature,humidity")
    ap.add_argument("--port", default="COM3", help="Serial port of the target MCU")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--log", default="hil_run_log.csv")
    ap.add_argument("--dry-run", action="store_true",
                     help="Run without physical hardware, using the Python reference model")
    args = ap.parse_args()

    with open(args.csv) as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        rows = [r for r in reader]

    if args.dry_run:
        run_dry_run(rows, args.log)
    else:
        run_hardware(args.port, args.baud, rows, args.log)


if __name__ == "__main__":
    main()
