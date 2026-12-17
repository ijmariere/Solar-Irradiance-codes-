"""
Affine (zero-point) int8 Post-Training Quantization, per Equation 3.2:
    Q = round(R / S + Z)
applied per-tensor to each weight matrix of the trained TinyCNNForecaster.
Biases are kept in higher precision (int32-equivalent) as is standard practice
(Jacob et al., 2018), since they contribute negligibly to total memory.

`fake_quantize_model` dequantizes back to float (R_hat = S * (Q - Z)) and
returns a model whose forward pass uses these quantization-approximated
weights, allowing the accuracy impact of int8 PTQ to be measured without
requiring an actual integer-arithmetic kernel.
"""
import numpy as np
import copy


def quantize_tensor(R, num_bits=8):
    qmin, qmax = -(2 ** (num_bits - 1)), 2 ** (num_bits - 1) - 1
    rmin, rmax = float(R.min()), float(R.max())
    if rmax == rmin:
        rmax = rmin + 1e-8
    S = (rmax - rmin) / (qmax - qmin)
    Z = int(round(qmin - rmin / S))
    Z = max(qmin, min(qmax, Z))
    Q = np.round(R / S + Z)
    Q = np.clip(Q, qmin, qmax).astype(np.int8)
    return Q, S, Z


def dequantize_tensor(Q, S, Z):
    return S * (Q.astype(np.float32) - Z)


def quantize_model_weights(model):
    """Returns (quant_info dict, total_int8_bytes for weight tensors)."""
    tensors = {"W1": model.W1, "W2": model.W2, "W3": model.W3, "W4": model.W4}
    info = {}
    total_bytes = 0
    for name, R in tensors.items():
        Q, S, Z = quantize_tensor(R)
        info[name] = {"Q": Q, "S": S, "Z": Z, "shape": R.shape}
        total_bytes += Q.size * 1  # int8 = 1 byte each
    # biases kept as float32 (int32-equivalent) - small, 4 bytes each
    bias_bytes = sum(getattr(model, b).size * 4 for b in ["b1", "b2", "b3", "b4"])
    return info, total_bytes, bias_bytes


def fake_quantize_model(model):
    """Returns a deep-copied model whose weights are quantization-approximated."""
    qmodel = copy.deepcopy(model)
    info, _, _ = quantize_model_weights(model)
    qmodel.W1 = dequantize_tensor(info["W1"]["Q"], info["W1"]["S"], info["W1"]["Z"]).reshape(model.W1.shape)
    qmodel.W2 = dequantize_tensor(info["W2"]["Q"], info["W2"]["S"], info["W2"]["Z"]).reshape(model.W2.shape)
    qmodel.W3 = dequantize_tensor(info["W3"]["Q"], info["W3"]["S"], info["W3"]["Z"]).reshape(model.W3.shape)
    qmodel.W4 = dequantize_tensor(info["W4"]["Q"], info["W4"]["S"], info["W4"]["Z"]).reshape(model.W4.shape)
    return qmodel
