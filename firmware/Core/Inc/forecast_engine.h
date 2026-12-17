#pragma once
/*
 * forecast_engine.h
 * ------------------------------------------------------------------------
 * Quantized 1D-CNN solar irradiance forecasting engine.
 *
 * Deployment scheme (Section 4.1.3): weights are STORED in Flash as int8
 * (via Post-Training Quantization, Equation 3.2), giving a 4x reduction in
 * Flash footprint versus float32. At initialization, weights are
 * dequantized once into a small float32 working buffer in SRAM
 * (R_hat = S * (Q - Z)); inference then runs in float32. This is the exact
 * scheme validated in Section 4.1.3 ("weight-only" PTQ), so the accuracy
 * figures reported in Chapter Four are directly reproduced on-device.
 *
 * Architecture (Section 3.6.1):
 *   Conv1D(1->8, k=3, pad=1) + ReLU
 *   Conv1D(8->4, k=3, pad=1) + ReLU
 *   Flatten
 *   Dense(T*4 -> 16) + ReLU
 *   Dense(16 -> 1)
 * ------------------------------------------------------------------------
 */
#include <cstdint>
#include "model_weights.h"   // auto-generated: W1..W4, B1..B4, scales/zero-points

class ForecastEngine {
public:
    ForecastEngine();

    // Must be called once at startup (dequantizes int8 weights into SRAM working buffers).
    void init();

    // x: pointer to T_WINDOW consecutive NORMALIZED GHI samples (value / GHI_NORM).
    // Returns the normalized forecast for the next step; caller multiplies by GHI_NORM.
    float forward(const float* x) const;

private:
    // Dequantized float32 working weights (SRAM)
    float w1_[3 * 1 * 8];
    float w2_[3 * 8 * 4];
    float w3_[T_WINDOW * 4 * 16];
    float w4_[16 * 1];

    static void dequantize(const int8_t* q, float scale, int zero_point, float* out, int n);
};
