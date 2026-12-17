import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import generate_dataset, STEPS_PER_DAY
from model import TinyCNNForecaster, train, make_windows, T_WINDOW
from quantize import quantize_model_weights, fake_quantize_model
from drift_monitor import PageHinkleyMonitor

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
import os
os.makedirs(OUT, exist_ok=True)

np.random.seed(1)

# ============================================================
# 1) DATASET
# ============================================================
d = generate_dataset(n_days=120, drift_start_day=70, seed=1)
ghi = d["ghi"]
GHI_NORM = 1000.0
ghi_n = ghi / GHI_NORM

drift_idx = d["drift_onset_idx"]

# Train/val split: first 55 days train, days 55-70 validation (both PRE-DRIFT, stationary)
train_end = 55 * STEPS_PER_DAY
val_end = drift_idx  # 70 days
test_start = val_end - 3 * STEPS_PER_DAY  # small overlap so PHT sees a stable run-in before drift
test_end = d["n_days"] * STEPS_PER_DAY

Xtr, ytr = make_windows(ghi_n[:train_end], T_WINDOW)
Xval, yval = make_windows(ghi_n[train_end:val_end], T_WINDOW)
Xtest, ytest = make_windows(ghi_n[test_start:test_end], T_WINDOW)
test_series_start_idx = test_start + T_WINDOW  # global index of ytest[0]

print(f"Train windows: {Xtr.shape[0]}, Val windows: {Xval.shape[0]}, Test windows: {Xtest.shape[0]}")

# ============================================================
# 2) TRAIN FLOAT32 MODEL
# ============================================================
model = TinyCNNForecaster(T=T_WINDOW, seed=0)
param_count = model.param_count()
print("Param count:", param_count)
history = train(model, Xtr, ytr, Xval, yval, epochs=60, batch_size=128, lr=0.01)

# ============================================================
# 3) EVALUATE FLOAT32: pre-drift vs post-drift segments of the test set
# ============================================================
yhat_test = model.forward(Xtest)
err_test = (yhat_test - ytest) * GHI_NORM        # signed error, W/m^2
abs_err_test = np.abs(err_test)[:, 0]        # flattened to 1-D scalars (avoids numpy in-place aliasing in the PHT accumulation loop)

# indices (within test arrays) that fall pre- vs post- drift onset
global_idx = np.arange(test_series_start_idx, test_series_start_idx + Xtest.shape[0])
is_post = global_idx >= drift_idx

daylight_mask = (ytest[:, 0] * GHI_NORM) > 1.0

def rmse_mae(mask):
    m = mask & daylight_mask
    if m.sum() == 0:
        return float("nan"), float("nan")
    e = err_test[m, 0]
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))

rmse_pre, mae_pre = rmse_mae(~is_post)
rmse_post, mae_post = rmse_mae(is_post)

print(f"FLOAT32  pre-drift  RMSE={rmse_pre:.2f} MAE={mae_pre:.2f}  (W/m^2)")
print(f"FLOAT32  post-drift RMSE={rmse_post:.2f} MAE={mae_post:.2f}  (W/m^2)")

# ============================================================
# 4) POST-TRAINING QUANTIZATION (int8) & accuracy impact
# ============================================================
qinfo, weight_bytes, bias_bytes = quantize_model_weights(model)
qmodel = fake_quantize_model(model)
yhat_q = qmodel.forward(Xtest)
err_q = (yhat_q - ytest) * GHI_NORM

def rmse_mae_arr(mask, e_arr):
    m = mask & daylight_mask
    e = e_arr[m, 0]
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))

rmse_pre_q, mae_pre_q = rmse_mae_arr(~is_post, err_q)
rmse_post_q, mae_post_q = rmse_mae_arr(is_post, err_q)
rmse_overall_f32, _ = rmse_mae_arr(np.ones_like(is_post, dtype=bool), err_test)
rmse_overall_q, _ = rmse_mae_arr(np.ones_like(is_post, dtype=bool), err_q)
quant_overhead_pct = 100.0 * (rmse_overall_q - rmse_overall_f32) / rmse_overall_f32

print(f"INT8 PTQ pre-drift  RMSE={rmse_pre_q:.2f} MAE={mae_pre_q:.2f}")
print(f"INT8 PTQ post-drift RMSE={rmse_post_q:.2f} MAE={mae_post_q:.2f}")
print(f"Quantization RMSE overhead: {quant_overhead_pct:.2f}%")

# ============================================================
# 5) DRIFT DETECTION: single illustrative run (for the figure)
# ============================================================
# Baseline error statistics (gamma) are established from the VALIDATION set,
# consistent with Section 3.6.2 ("gamma is the average observed error across
# the baseline validation dataset") -- a much larger, more robust stationary
# sample (1,424 windows) than the short pre-drift run-in in the test stream.
yhat_val = model.forward(Xval)
abs_err_val = np.abs((yhat_val - yval) * GHI_NORM)[:, 0]
val_daylight = (yval[:, 0] * GHI_NORM) > 1.0
baseline_gamma = float(np.mean(abs_err_val[val_daylight]))
alpha_slack = 0.35 * baseline_gamma

def run_pht(abs_err_stream, gamma, alpha, lam):
    mon = PageHinkleyMonitor(gamma, alpha, lam)
    flags = np.zeros(len(abs_err_stream), dtype=bool)
    for i, e in enumerate(abs_err_stream):
        flags[i] = mon.update_and_detect(e, 0.0)  # e already |actual-pred|; feed as actual, pred=0
    return flags

# ---- threshold tuning: grid search lambda for target FAR on the (large, stationary) validation stream ----
lam_grid = np.array([5, 10, 15, 20, 30, 40, 60, 80, 100, 140, 180, 240]) * baseline_gamma
best_lam, best_far = None, None
for lam in lam_grid:
    flags = run_pht(abs_err_val[val_daylight], baseline_gamma, alpha_slack, lam)
    far = flags.mean()
    if far <= 0.01:  # target: <=1% false-alarm rate on stationary validation data
        best_lam = lam
        best_far = far
        break
if best_lam is None:
    best_lam = lam_grid[-1]
    best_far = run_pht(abs_err_val[val_daylight], baseline_gamma, alpha_slack, best_lam).mean()

lam_threshold = float(best_lam)
print(f"Selected lambda={lam_threshold:.2f} giving validation-set FAR={best_far:.4f}")

flags_full = run_pht(abs_err_test, baseline_gamma, alpha_slack, lam_threshold)
onset_pos_in_test = int(np.argmax(is_post))  # first index where is_post True
detect_positions = np.where(flags_full & is_post)[0]
if len(detect_positions) > 0:
    first_detect = detect_positions[0]
    detection_delay_steps = int(first_detect - onset_pos_in_test)
else:
    first_detect = None
    detection_delay_steps = None

print(f"Drift onset (test-array index): {onset_pos_in_test}, first alarm: {first_detect}, "
      f"delay: {detection_delay_steps} steps")

# ============================================================
# 6) DRIFT DETECTION: multi-trial TPR / FAR / detection-delay statistics
# ============================================================
n_trials = 20
tp_count, delay_list, far_list = 0, [], []
for trial in range(n_trials):
    dt = generate_dataset(n_days=120, drift_start_day=70, seed=100 + trial)
    ghi_t = dt["ghi"] / GHI_NORM
    di = dt["drift_onset_idx"]
    t_start = di - 3 * STEPS_PER_DAY
    t_end = dt["n_days"] * STEPS_PER_DAY
    Xt, yt = make_windows(ghi_t[t_start:t_end], T_WINDOW)
    yhat_t = model.forward(Xt)
    abs_e = np.abs((yhat_t - yt) * GHI_NORM)[:, 0]
    gidx = np.arange(t_start + T_WINDOW, t_start + T_WINDOW + Xt.shape[0])
    post = gidx >= di
    day_mask = (yt[:, 0] * GHI_NORM) > 1.0

    flags = run_pht(abs_e, baseline_gamma, alpha_slack, lam_threshold)
    onset_pos = int(np.argmax(post))
    far_trial = flags[~post].mean() if (~post).sum() > 0 else 0.0
    far_list.append(far_trial)
    dpos = np.where(flags & post)[0]
    if len(dpos) > 0:
        tp_count += 1
        delay_list.append(int(dpos[0] - onset_pos))

TPR = tp_count / n_trials
FAR_mean = float(np.mean(far_list))
mean_delay_steps = float(np.mean(delay_list)) if delay_list else None
mean_delay_minutes = mean_delay_steps * 15.0 if mean_delay_steps is not None else None

print(f"[{n_trials} trials] TPR={TPR:.2f}  mean FAR={FAR_mean:.4f}  "
      f"mean detection delay={mean_delay_steps} steps ({mean_delay_minutes} min)")

# ============================================================
# 7) RESOURCE / LATENCY ANALYTICAL ESTIMATES
# ============================================================
MCU_CLOCK_HZ = 480e6  # STM32H7 Cortex-M7
mac_conv1 = T_WINDOW * 3 * 1 * 8
mac_conv2 = T_WINDOW * 3 * 8 * 4
mac_dense1 = (T_WINDOW * 4) * 16
mac_dense2 = 16 * 1
total_macs = mac_conv1 + mac_conv2 + mac_dense1 + mac_dense2

# activation buffer (largest concurrently-live float32 intermediate tensors, worst case)
act_floats = (T_WINDOW * 8) + (T_WINDOW * 4) + (T_WINDOW * 4) + 16 + 1
act_bytes = act_floats * 4
pht_state_bytes = 4 * 3 + 4  # running_sum, minimum_sum, gamma/alpha/lambda not counted (compile-time consts), sample_counter

model_flash_bytes = weight_bytes + bias_bytes
model_sram_bytes = act_bytes + pht_state_bytes

for macs_per_cycle in [1, 2, 4]:
    cycles = total_macs / macs_per_cycle
    latency_us = cycles / MCU_CLOCK_HZ * 1e6

resource = {
    "param_count": int(param_count),
    "weight_bytes_int8": int(weight_bytes),
    "bias_bytes": int(bias_bytes),
    "model_flash_bytes": int(model_flash_bytes),
    "activation_bytes": int(act_bytes),
    "pht_state_bytes": int(pht_state_bytes),
    "model_sram_bytes": int(model_sram_bytes),
    "total_macs_per_inference": int(total_macs),
    "latency_us_at_1_mac_per_cycle": total_macs / 1 / MCU_CLOCK_HZ * 1e6,
    "latency_us_at_2_mac_per_cycle": total_macs / 2 / MCU_CLOCK_HZ * 1e6,
    "latency_us_at_4_mac_per_cycle": total_macs / 4 / MCU_CLOCK_HZ * 1e6,
}
print(json.dumps(resource, indent=2))

# ============================================================
# 8) SAVE RESULTS
# ============================================================
results = {
    "dataset": {
        "n_days": d["n_days"], "drift_start_day": d["drift_start_day"],
        "steps_per_day": STEPS_PER_DAY, "total_samples": len(ghi),
        "ghi_daytime_mean_pre": float(ghi[:drift_idx][ghi[:drift_idx] > 1].mean()),
        "ghi_daytime_mean_post": float(ghi[drift_idx:][ghi[drift_idx:] > 1].mean()),
    },
    "training": {
        "param_count": int(param_count),
        "epochs": 60,
        "final_train_rmse_norm": history[-1][1],
        "final_val_rmse_norm": history[-1][2],
    },
    "float32_accuracy": {
        "rmse_pre_drift": rmse_pre, "mae_pre_drift": mae_pre,
        "rmse_post_drift": rmse_post, "mae_post_drift": mae_post,
        "degradation_pct": 100.0 * (rmse_post - rmse_pre) / rmse_pre,
    },
    "int8_ptq_accuracy": {
        "rmse_pre_drift": rmse_pre_q, "mae_pre_drift": mae_pre_q,
        "rmse_post_drift": rmse_post_q, "mae_post_drift": mae_post_q,
        "overall_rmse_overhead_pct": quant_overhead_pct,
    },
    "drift_detection_single_run": {
        "gamma_baseline_mae": baseline_gamma, "alpha_slack": alpha_slack,
        "lambda_threshold": lam_threshold, "pre_drift_far": best_far,
        "detection_delay_steps": detection_delay_steps,
        "detection_delay_minutes": detection_delay_steps * 15.0 if detection_delay_steps is not None else None,
    },
    "drift_detection_multi_trial": {
        "n_trials": n_trials, "tpr": TPR, "mean_far": FAR_mean,
        "mean_detection_delay_steps": mean_delay_steps,
        "mean_detection_delay_minutes": mean_delay_minutes,
    },
    "resource_estimate": resource,
}
with open(f"{OUT}/results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved results.json")

# ============================================================
# 9) FIGURES
# ============================================================
plt.rcParams.update({"font.size": 11})

# Figure 4.1: sample of raw GHI series across the drift transition (few days either side)
fig, ax = plt.subplots(figsize=(9, 3.2))
window_days = 10
start = (drift_idx - window_days * STEPS_PER_DAY // 2)
end = (drift_idx + window_days * STEPS_PER_DAY // 2)
xs = (np.arange(start, end) - drift_idx) / STEPS_PER_DAY
ax.plot(xs, ghi[start:end], color="black", linewidth=0.8)
ax.axvline(0, color="grey", linestyle="--", linewidth=1)
ax.set_xlabel("Days relative to dry-to-wet season drift onset")
ax.set_ylabel("GHI (W/m$^2$)")
ax.set_title("Simulated Global Horizontal Irradiance Across the Drift Transition")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_4_1_ghi_series.png", dpi=200)
plt.close(fig)

# Figure 4.2: training curves
fig, ax = plt.subplots(figsize=(7, 3.2))
h = np.array(history)
ax.plot(h[:, 0], h[:, 1], label="Training RMSE", color="black")
ax.plot(h[:, 0], h[:, 2], label="Validation RMSE", color="grey", linestyle="--")
ax.set_xlabel("Epoch")
ax.set_ylabel("RMSE (normalized GHI)")
ax.set_title("1D-CNN Forecasting Model Training Curve")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/fig_4_2_training_curve.png", dpi=200)
plt.close(fig)

# Figure 4.3: PHT statistic and error stream across drift transition (single illustrative run)
mon = PageHinkleyMonitor(baseline_gamma, alpha_slack, lam_threshold)
Ut, Mt, flag_pts = [], [], []
for i, e in enumerate(abs_err_test):
    mon.sample_counter += 1
    delta = float(e) - mon.gamma - mon.alpha
    mon.running_sum = float(mon.running_sum + delta)
    if mon.running_sum < mon.minimum_sum:
        mon.minimum_sum = mon.running_sum
    Ut.append(mon.running_sum)
    Mt.append(mon.minimum_sum)
    if (mon.running_sum - mon.minimum_sum) > mon.lam:
        flag_pts.append(i)
        mon.running_sum, mon.minimum_sum = 0.0, 0.0
Ut, Mt = np.array(Ut), np.array(Mt)
xs2 = (global_idx - drift_idx) / STEPS_PER_DAY

fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
axes[0].plot(xs2, abs_err_test, color="black", linewidth=0.7)
axes[0].axvline(0, color="grey", linestyle="--", linewidth=1)
axes[0].set_ylabel("|error| (W/m$^2$)")
axes[0].set_title("Forecast Error and Page-Hinkley Statistic Across the Drift Transition")

axes[1].plot(xs2, Ut - Mt, color="black", linewidth=0.9, label="$U_t - m_t$")
axes[1].axhline(lam_threshold, color="grey", linestyle=":", label="$\\lambda$ threshold")
axes[1].axvline(0, color="grey", linestyle="--", linewidth=1)
for fp in flag_pts:
    axes[1].axvline(xs2[fp], color="black", linewidth=1.4, alpha=0.6)
axes[1].set_xlabel("Days relative to drift onset")
axes[1].set_ylabel("$U_t - m_t$")
axes[1].legend(loc="upper left")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_4_3_pht_statistic.png", dpi=200)
plt.close(fig)

print("Saved figures to", OUT)
