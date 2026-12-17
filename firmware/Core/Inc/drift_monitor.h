#pragma once
/*
 * drift_monitor.h
 * ------------------------------------------------------------------------
 * Windowless Page-Hinkley Test (PHT) concept drift monitor (Section 3.6.2,
 * Equations 3.3-3.5). Requires only three scalar state variables
 * (running_sum, minimum_sum, sample_counter) -> O(1) space complexity.
 * This header/implementation is kept line-for-line equivalent to the Python
 * reference implementation (drift_monitor.py) used to produce the results
 * in Section 4.1.4, so that on-device behaviour is faithfully predicted by
 * the Software-in-the-Loop (SIL) simulation.
 * ------------------------------------------------------------------------
 */
#include <cstdint>
#include <cmath>

class TinyMLDriftMonitor {
public:
    TinyMLDriftMonitor(float baseline_error, float noise_slack, float alarm_threshold)
        : gamma_(baseline_error), alpha_(noise_slack), lambda_(alarm_threshold),
          running_sum_(0.0f), minimum_sum_(0.0f), sample_counter_(0) {}

    /**
     * @brief Evaluates the current forecasting error to check for concept drift.
     * @param actual_ghi    True measured solar irradiance value (W/m^2).
     * @param predicted_ghi Model output prediction (W/m^2).
     * @return true if concept drift is confirmed (monitor auto-resets), false otherwise.
     */
    bool update_and_detect(float actual_ghi, float predicted_ghi) {
        sample_counter_++;
        const float absolute_error = std::fabs(actual_ghi - predicted_ghi);
        const float delta = absolute_error - gamma_ - alpha_;
        running_sum_ += delta;
        if (running_sum_ < minimum_sum_) {
            minimum_sum_ = running_sum_;
        }
        if ((running_sum_ - minimum_sum_) > lambda_) {
            reset();
            return true;
        }
        return false;
    }

    void reset() {
        running_sum_ = 0.0f;
        minimum_sum_ = 0.0f;
    }

    uint32_t samples_processed() const { return sample_counter_; }

private:
    float gamma_;            // baseline mean error (validation set)
    float alpha_;             // noise tolerance slack
    float lambda_;            // drift alarm threshold
    float running_sum_;
    float minimum_sum_;
    uint32_t sample_counter_;
};
