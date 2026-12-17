// Standalone C++17 check of ForecastEngine + TinyMLDriftMonitor (no STM32 HAL needed).
// Build: g++ -std=c++17 -I../firmware/Core/Inc test_forecast_cpp.cpp ../firmware/Core/Src/forecast_engine.cpp -o test_forecast_cpp
#include "forecast_engine.h"
#include "drift_monitor.h"
#include <cstdio>
int main() {
    ForecastEngine eng; eng.init();
    float x[T_WINDOW];
    for (int i = 0; i < T_WINDOW; i++) x[i] = 0.3f + 0.02f * i;
    printf("%.4f\n", eng.forward(x) * GHI_NORM);
    return 0;
}
