"""
Python reference implementation of the windowless Page-Hinkley Test drift
monitor, kept line-for-line equivalent to the embedded C++ firmware in
Appendix A (TinyMLDriftMonitor), so that results obtained here in the
Software-in-the-Loop (SIL) simulation faithfully predict on-chip behaviour.
"""


class PageHinkleyMonitor:
    def __init__(self, baseline_error, noise_slack, alarm_threshold):
        self.gamma = baseline_error
        self.alpha = noise_slack
        self.lam = alarm_threshold
        self.running_sum = 0.0
        self.minimum_sum = 0.0
        self.sample_counter = 0

    def reset(self):
        self.running_sum = 0.0
        self.minimum_sum = 0.0

    def update_and_detect(self, actual, predicted):
        self.sample_counter += 1
        e = float(abs(actual - predicted))
        delta = e - self.gamma - self.alpha
        self.running_sum = float(self.running_sum + delta)
        if self.running_sum < self.minimum_sum:
            self.minimum_sum = self.running_sum
        if (self.running_sum - self.minimum_sum) > self.lam:
            self.reset()
            return True
        return False
