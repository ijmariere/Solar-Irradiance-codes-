"""
Trains the model (same procedure as run_experiment.py) and exports the
post-training-quantized (int8) weights as C header arrays, together with
per-tensor scale/zero-point, so that the firmware listing in Appendix A
reflects the actual trained model validated in Chapter Four (rather than
placeholder values).
"""
import os
import numpy as np
from dataset import generate_dataset, STEPS_PER_DAY
from model import TinyCNNForecaster, train, make_windows, T_WINDOW
from quantize import quantize_model_weights

np.random.seed(1)
d = generate_dataset(n_days=120, drift_start_day=70, seed=1)
ghi_n = d["ghi"] / 1000.0
drift_idx = d["drift_onset_idx"]
train_end = 55 * STEPS_PER_DAY
val_end = drift_idx
Xtr, ytr = make_windows(ghi_n[:train_end], T_WINDOW)
Xval, yval = make_windows(ghi_n[train_end:val_end], T_WINDOW)

model = TinyCNNForecaster(T=T_WINDOW, seed=0)
train(model, Xtr, ytr, Xval, yval, epochs=60, batch_size=128, lr=0.01, verbose=False)

info, weight_bytes, bias_bytes = quantize_model_weights(model)


def c_array_1d(name, arr, dtype="int8_t"):
    flat = arr.flatten()
    vals = ", ".join(str(int(v)) for v in flat)
    return f"const {dtype} {name}[{flat.size}] = {{{vals}}};"


def c_array_f_1d(name, arr, dtype="float"):
    flat = arr.flatten()
    vals = ", ".join(f"{float(v):.8f}f" for v in flat)
    return f"const {dtype} {name}[{flat.size}] = {{{vals}}};"


lines = []
lines.append("// Auto-generated from the trained TinyCNNForecaster model (Section 4.1.2/4.1.3).")
lines.append("// Weights are quantized to int8 using the affine PTQ scheme of Equation 3.2.")
lines.append("// Shapes: W1(3,1,8) W2(3,8,4) W3(64,16) W4(16,1); biases kept in float32.")
lines.append("#pragma once")
lines.append("#include <cstdint>")
lines.append("")
for name in ["W1", "W2", "W3", "W4"]:
    Q = info[name]["Q"]
    S = info[name]["S"]
    Z = info[name]["Z"]
    lines.append(c_array_1d(f"{name}_DATA", Q))
    lines.append(f"const float {name}_SCALE = {S:.10f}f;")
    lines.append(f"const int {name}_ZERO_POINT = {Z};")
    lines.append("")

for name, b in [("B1", model.b1), ("B2", model.b2), ("B3", model.b3), ("B4", model.b4)]:
    lines.append(c_array_f_1d(f"{name}_DATA", b))
lines.append("")
lines.append(f"constexpr int T_WINDOW = {T_WINDOW};")
lines.append(f"constexpr float GHI_NORM = 1000.0f;  // normalization divisor used at training time")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "firmware", "Core", "Inc", "model_weights.h"), "w") as f:
    f.write("\n".join(lines))

print("Wrote model_weights.h")
print("W1 shape", info["W1"]["Q"].shape, "scale", info["W1"]["S"], "zp", info["W1"]["Z"])
print("Total header size (chars):", len("\n".join(lines)))
