# On-Device Concept Drift Detection for TinyML-Based Solar Irradiance Forecasting

MSc dissertation (Embedded Artificial Intelligence, University of Port Harcourt, SGS standardized format).
This repository holds the **report**, the **AI/Python model code**, the **testing** suite and HIL harness,
and the **embedded C++ firmware**, kept in separate folders.

| Folder | Contents |
|---|---|
| [`report/`](report/) | Dissertation (Word): full Chapters 1-5 + References + Appendices, and the earlier Chapters 1-3 proposal |
| [`ai_model/`](ai_model/) | Python AI scripts: synthetic dataset, 1D-CNN, int8 quantization, Page-Hinkley monitor, experiment runner |
| [`testing/`](testing/) | pytest suite, C++ cross-check, Hardware-in-the-Loop (HIL) harness, sample data stream |
| [`firmware/`](firmware/) | STM32 C++ firmware (forecast engine, drift monitor, main loop, generated weights) |
| [`results/`](results/) | `results.json` and Figures 4.1-4.3 produced by `ai_model/run_experiment.py` |

---

## Dissertation Summary

### Problem
Solar irradiance is non-stationary. A static TinyML forecaster on a microcontroller loses accuracy when seasonal or
cloud regimes shift (concept drift). Standard detectors (DDM, ADWIN) need memory-hungry history windows that exceed
microcontroller SRAM, so no lightweight on-device detector existed for this use case.

### Aim and objectives
Develop and evaluate a resource-efficient, on-device drift detection framework for TinyML solar forecasting:
1. Design a compressed 1D-CNN forecaster for ARM Cortex-M.
2. Develop a windowless, O(1)-memory on-device drift detector.
3. Build a Hardware-in-the-Loop (HIL) simulation environment.
4. Implement the pipeline and evaluate accuracy, memory, latency and power.

### Solution
- **Forecasting engine:** 1D-CNN (1,189 parameters), int8 post-training quantization to 1,276 bytes of Flash.
- **Drift engine:** windowless Page-Hinkley Test on forecast error, three scalar state variables (16 bytes), O(1) space.
- **Validation:** Software-in-the-Loop simulation plus a UART HIL harness for a physical STM32H7 board.

### Key results (reproducible via `ai_model/run_experiment.py`)
| Measure | Result |
|---|---|
| Accuracy loss after simulated drift (float32 RMSE) | 46.41 to 73.06 W/m2 (+57.4%) |
| Int8 quantization impact on RMSE | -0.9% (negligible) |
| Drift detection rate (20 trials) | 100% TPR |
| Mean false-alarm rate | 0.33% |
| Mean detection delay | 35.3 steps (about 8.8 h) |
| Est. model + monitor SRAM / Flash | about 1.1 KB / about 1.3 KB (targets: 128 KB / 512 KB) |
| Est. core inference latency | 1.5-6.2 us (target: 50 ms) |

C++ firmware output matched the Python int8 reference (601.6398 W/m2 on the test window).

### Limitations (honest scope)
- The dataset is **synthetic** (diurnal cycle + AR(1) cloud opacity + injected dry-to-wet regime change); NASA POWER / NIMET data were not reachable.
- Memory and latency are **analytical estimates**; no physical board profiling or power measurement yet.
- Only one drift class (seasonal with storm spikes) and a univariate GHI model were evaluated.

### Recommendations
Flash and profile on an STM32H7 board (Appendix C of the report), re-validate on archival NASA POWER/NIMET data,
add temperature/humidity inputs, adaptive thresholds, OTA model updates, then a field trial in a Niger Delta microgrid.

### Contributions
A windowless on-device Page-Hinkley adaptation for TinyML solar forecasting, an integrated forecaster-plus-monitor
pipeline with quantified footprints, a ground-truth-labelled performance baseline, and a reusable HIL harness and STM32 setup guide.

---

## Running the code

```bash
pip install numpy matplotlib pytest pyserial

# AI model + experiments (regenerates results/ and figures)
cd ai_model && python run_experiment.py
python export_weights.py          # regenerates firmware/Core/Inc/model_weights.h

# Tests (includes C++ vs Python cross-validation; needs g++)
cd .. && python -m pytest testing -q

# HIL harness without hardware
cd testing && python host_hil_harness.py --csv sample_stream.csv --dry-run
# With a board attached:
python host_hil_harness.py --port COM5 --baud 115200 --csv sample_stream.csv
```

Firmware setup on STM32CubeIDE is documented in Appendix C of the dissertation in `report/`.
`firmware/Core/Src/main.cpp` needs the CubeMX-generated HAL; the forecast engine and drift monitor are plain C++17.
