/*
 * main.cpp  (STM32H7, STM32CubeIDE HAL project)
 * ------------------------------------------------------------------------
 * Integrates the ForecastEngine and TinyMLDriftMonitor into the firmware
 * main loop. Sensor observations are received over UART from the host
 * Hardware-in-the-Loop (HIL) simulation harness (Appendix B) as a single
 * text line:
 *
 *     <idx>,<ghi_actual>,<temperature>,<humidity>\n
 *
 * For every sample, the sliding window buffer is updated, a forecast is
 * produced for the CURRENT step from the PREVIOUS T_WINDOW samples, the
 * forecast is compared against the newly-arrived actual value, and the
 * resulting absolute error is fed to the drift monitor. A one-line status
 * reply is transmitted back to the host:
 *
 *     idx,predicted_ghi,actual_ghi,abs_error,drift_flag
 *
 * This file assumes a CubeMX-generated project with USART2 configured at
 * 115200 8N1 and a GPIO output (DRIFT_LED) wired to an indicator LED; the
 * generated HAL boilerplate (SystemClock_Config, MX_GPIO_Init, MX_USART2_UART_Init)
 * is created automatically by STM32CubeIDE and is not reproduced here -- see
 * Appendix C, Step 4.
 * ------------------------------------------------------------------------
 */
#include "main.h"
#include "forecast_engine.h"
#include "drift_monitor.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern UART_HandleTypeDef huart2;

// ---- Calibrated constants (Section 4.1.4) ----
static constexpr float GAMMA_BASELINE_MAE = 21.13f;   // W/m^2, from validation set
static constexpr float ALPHA_SLACK        = 7.40f;    // W/m^2
static constexpr float LAMBDA_THRESHOLD   = 105.64f;  // drift alarm threshold

static ForecastEngine g_engine;
static TinyMLDriftMonitor g_monitor(GAMMA_BASELINE_MAE, ALPHA_SLACK, LAMBDA_THRESHOLD);

static float g_window[T_WINDOW] = {0};   // sliding window of NORMALIZED past GHI values
static int   g_window_filled = 0;

static char  g_rx_line[128];
static int   g_rx_pos = 0;

static void uart_send_line(const char* s) {
    HAL_UART_Transmit(&huart2, reinterpret_cast<const uint8_t*>(s),
                       static_cast<uint16_t>(strlen(s)), HAL_MAX_DELAY);
}

// Parses "<idx>,<ghi>,<temp>,<hum>" -> fills fields, returns true on success.
static bool parse_sample_line(const char* line, long* idx, float* ghi, float* temp, float* hum) {
    char buf[128];
    strncpy(buf, line, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    char* tok = strtok(buf, ",");
    if (!tok) return false;
    *idx = atol(tok);
    tok = strtok(nullptr, ","); if (!tok) return false; *ghi = atof(tok);
    tok = strtok(nullptr, ","); if (!tok) return false; *temp = atof(tok);
    tok = strtok(nullptr, ","); if (!tok) return false; *hum = atof(tok);
    return true;
}

static void process_sample(long idx, float ghi_actual, float /*temp*/, float /*hum*/) {
    char out[96];

    if (g_window_filled < T_WINDOW) {
        // Still filling the initial sliding window; no forecast possible yet.
        g_window[g_window_filled++] = ghi_actual / GHI_NORM;
        snprintf(out, sizeof(out), "%ld,NA,%.2f,NA,0\n", idx, ghi_actual);
        uart_send_line(out);
        return;
    }

    // Forecast the CURRENT step from the window accumulated so far.
    const float y_hat_norm = g_engine.forward(g_window);
    const float y_hat = y_hat_norm * GHI_NORM;

    const float abs_error = fabsf(ghi_actual - y_hat);
    const bool drift_flag = g_monitor.update_and_detect(ghi_actual, y_hat);

    HAL_GPIO_WritePin(DRIFT_LED_GPIO_Port, DRIFT_LED_Pin,
                       drift_flag ? GPIO_PIN_SET : GPIO_PIN_RESET);

    snprintf(out, sizeof(out), "%ld,%.2f,%.2f,%.2f,%d\n",
             idx, y_hat, ghi_actual, abs_error, drift_flag ? 1 : 0);
    uart_send_line(out);

    // Slide the window forward by one step.
    for (int i = 0; i < T_WINDOW - 1; ++i) g_window[i] = g_window[i + 1];
    g_window[T_WINDOW - 1] = ghi_actual / GHI_NORM;
}

int main(void) {
    HAL_Init();
    SystemClock_Config();
    MX_GPIO_Init();
    MX_USART2_UART_Init();

    g_engine.init();
    uart_send_line("READY,on-device-drift-detection-firmware,v1\n");

    uint8_t rx_byte;
    while (1) {
        if (HAL_UART_Receive(&huart2, &rx_byte, 1, HAL_MAX_DELAY) == HAL_OK) {
            if (rx_byte == '\n') {
                g_rx_line[g_rx_pos] = '\0';
                long idx; float ghi, temp, hum;
                if (parse_sample_line(g_rx_line, &idx, &ghi, &temp, &hum)) {
                    process_sample(idx, ghi, temp, hum);
                }
                g_rx_pos = 0;
            } else if (g_rx_pos < static_cast<int>(sizeof(g_rx_line)) - 1) {
                g_rx_line[g_rx_pos++] = static_cast<char>(rx_byte);
            }
        }
    }
}
