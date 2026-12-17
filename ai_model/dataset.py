"""
Synthetic multi-variable solar meteorological dataset generator.

Generates GHI (Global Horizontal Irradiance), Ambient Temperature, and Relative
Humidity at 15-minute resolution for a tropical coastal site (representative of
Port Harcourt, Niger Delta, ~4.8 deg N), reproducing:
  - a diurnal clear-sky irradiance envelope,
  - stochastic cloud-opacity attenuation (AR(1) process), and
  - a deliberate REGIME CHANGE (concept drift) at a known day, representing the
    dry-to-wet season transition described in Chapter One/Three of the study.

This synthetic generator is used strictly for controlled, ground-truth-labelled
algorithm validation in the Software-in-the-Loop (SIL) simulation of Chapter
Four, in place of live NASA POWER / NIMET downloads, which this offline
research environment cannot reach. The statistical structure (diurnal cycle +
stochastic cloud attenuation + regime shift) is designed to reproduce the same
qualitative behaviour documented for the study area in Section 3.2/3.5.
"""
import numpy as np

STEPS_PER_DAY = 96          # 15-minute resolution
GHI_MAX = 1000.0            # W/m^2 clear-sky peak
SUNRISE_HR, SUNSET_HR = 6.0, 18.0


def _clear_sky_ghi(hour_of_day):
    day_frac = (hour_of_day - SUNRISE_HR) / (SUNSET_HR - SUNRISE_HR)
    ghi = np.where(
        (hour_of_day >= SUNRISE_HR) & (hour_of_day <= SUNSET_HR),
        GHI_MAX * np.sin(np.clip(day_frac, 0, 1) * np.pi),
        0.0,
    )
    return np.maximum(ghi, 0.0)


def generate_dataset(n_days=120, drift_start_day=70, seed=0):
    """Returns dict with time series arrays and metadata (drift onset index)."""
    rng = np.random.default_rng(seed)
    n = n_days * STEPS_PER_DAY
    t = np.arange(n)
    hour_of_day = (t % STEPS_PER_DAY) * (24.0 / STEPS_PER_DAY)
    day_idx = t // STEPS_PER_DAY

    ghi_clear = _clear_sky_ghi(hour_of_day)
    # mild day-to-day peak variation (atmosphere/season, non-drift, +-4%)
    daily_peak_wobble = 1.0 + 0.04 * np.sin(2 * np.pi * day_idx / 365.0)
    ghi_clear = ghi_clear * daily_peak_wobble

    # --- Cloud opacity AR(1) process, regime-dependent ---
    is_drift = day_idx >= drift_start_day
    drift_onset_idx = int(drift_start_day * STEPS_PER_DAY)

    mean_pre, mean_post = 0.12, 0.42      # mean cloud opacity (0=clear,1=opaque)
    std_pre, std_post = 0.06, 0.18
    phi = 0.9  # AR(1) persistence (cloud cover is temporally correlated)

    cloud = np.zeros(n)
    cloud[0] = mean_pre
    for i in range(1, n):
        mean_i = mean_post if is_drift[i] else mean_pre
        std_i = std_post if is_drift[i] else std_pre
        innovation = rng.normal(0, std_i * np.sqrt(1 - phi ** 2))
        cloud[i] = mean_i + phi * (cloud[i - 1] - mean_i) + innovation
    cloud = np.clip(cloud, 0.0, 0.95)
    # zero cloud attenuation at night (no signal to attenuate, avoids skewing daytime-only stats)
    cloud_daylight = cloud * (ghi_clear > 1.0)

    # occasional short-lived heavy-storm spikes (sudden drift vectors), more frequent post-drift
    storm_prob = np.where(is_drift, 0.010, 0.002)
    storm_hit = rng.random(n) < storm_prob
    storm_depth = rng.uniform(0.5, 0.9, size=n)
    cloud_daylight = np.where(storm_hit, np.maximum(cloud_daylight, storm_depth), cloud_daylight)

    ghi_noise = rng.normal(0, 8.0, size=n)  # sensor/instrument noise
    ghi = np.maximum(ghi_clear * (1 - cloud_daylight) + ghi_noise, 0.0)
    ghi = np.where(ghi_clear > 1.0, ghi, 0.0)  # exactly zero at night

    # --- Ambient temperature: diurnal sinusoid, reduced under cloud cover ---
    temp_base = 27.0 + 4.5 * np.sin(2 * np.pi * (hour_of_day - 9.0) / 24.0)
    temp = temp_base - 5.0 * cloud + rng.normal(0, 0.4, size=n)

    # --- Relative humidity: diurnal sinusoid (inverse phase), increased under cloud cover ---
    hum_base = 78.0 - 14.0 * np.sin(2 * np.pi * (hour_of_day - 9.0) / 24.0)
    hum = hum_base + 18.0 * cloud + rng.normal(0, 1.5, size=n)
    hum = np.clip(hum, 30.0, 100.0)

    # derived cloud opacity index (%) reported as a variable feature (Table 3.1)
    cloud_index_pct = cloud * 100.0

    return {
        "t": t, "day_idx": day_idx, "hour_of_day": hour_of_day,
        "ghi": ghi, "temp": temp, "hum": hum, "cloud_index_pct": cloud_index_pct,
        "drift_onset_idx": drift_onset_idx, "n_days": n_days,
        "drift_start_day": drift_start_day,
    }


if __name__ == "__main__":
    d = generate_dataset()
    print("n samples:", len(d["ghi"]))
    print("drift onset idx:", d["drift_onset_idx"])
    print("GHI daytime mean (pre-drift):",
          d["ghi"][:d["drift_onset_idx"]][d["ghi"][:d["drift_onset_idx"]] > 1].mean())
    print("GHI daytime mean (post-drift):",
          d["ghi"][d["drift_onset_idx"]:][d["ghi"][d["drift_onset_idx"]:] > 1].mean())
