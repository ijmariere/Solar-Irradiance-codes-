#include "forecast_engine.h"
#include <cmath>
#include <cstring>

ForecastEngine::ForecastEngine() {}

void ForecastEngine::dequantize(const int8_t* q, float scale, int zero_point, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = scale * (static_cast<float>(q[i]) - static_cast<float>(zero_point));
    }
}

void ForecastEngine::init() {
    dequantize(W1_DATA, W1_SCALE, W1_ZERO_POINT, w1_, 3 * 1 * 8);
    dequantize(W2_DATA, W2_SCALE, W2_ZERO_POINT, w2_, 3 * 8 * 4);
    dequantize(W3_DATA, W3_SCALE, W3_ZERO_POINT, w3_, T_WINDOW * 4 * 16);
    dequantize(W4_DATA, W4_SCALE, W4_ZERO_POINT, w4_, 16 * 1);
}

static inline float relu(float v) { return v > 0.0f ? v : 0.0f; }

// 'same'-padded 1-D convolution: in (T,Cin) -> out (T,Cout), kernel size 3.
static void conv1d_same_k3(const float* in, int T, int Cin, int Cout,
                            const float* W /* (3,Cin,Cout) row-major */,
                            const float* b /* (Cout) */, float* out) {
    for (int t = 0; t < T; ++t) {
        for (int co = 0; co < Cout; ++co) {
            float acc = b[co];
            for (int k = 0; k < 3; ++k) {
                int ti = t + k - 1;  // pad=1
                if (ti < 0 || ti >= T) continue;
                const float* in_row = in + ti * Cin;
                const float* W_row = W + k * Cin * Cout;
                for (int ci = 0; ci < Cin; ++ci) {
                    acc += in_row[ci] * W_row[ci * Cout + co];
                }
            }
            out[t * Cout + co] = relu(acc);
        }
    }
}

float ForecastEngine::forward(const float* x) const {
    const int T = T_WINDOW;

    // ---- Conv1 : (T,1) -> (T,8) ----
    float a1[T_WINDOW * 8];
    conv1d_same_k3(x, T, 1, 8, w1_, B1_DATA, a1);

    // ---- Conv2 : (T,8) -> (T,4) ----
    float a2[T_WINDOW * 4];
    conv1d_same_k3(a1, T, 8, 4, w2_, B2_DATA, a2);

    // ---- Flatten (T*4) -> Dense1 (16) ----
    float a3[16];
    const int flat_n = T * 4;
    for (int j = 0; j < 16; ++j) {
        float acc = B3_DATA[j];
        for (int i = 0; i < flat_n; ++i) {
            acc += a2[i] * w3_[i * 16 + j];
        }
        a3[j] = relu(acc);
    }

    // ---- Dense2 (16 -> 1), linear output ----
    float y = B4_DATA[0];
    for (int i = 0; i < 16; ++i) {
        y += a3[i] * w4_[i];
    }
    return y;
}
