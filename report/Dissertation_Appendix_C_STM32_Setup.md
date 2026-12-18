# Appendices

**Appendix A (embedded C++ firmware)** is in [`../firmware/`](../firmware/). **Appendix B (Python simulation and HIL harness code)** is in [`../ai_model/`](../ai_model/) and [`../testing/`](../testing/). Appendix C follows.

**APPENDIX C: PRACTICAL GUIDE TO SETTING UP THE STM32 MICROCONTROLLER UNIT**

This appendix provides a step-by-step practical guide for compiling, flashing, and validating the firmware of Appendix A on a physical STM32H7-series development board, and for running the Hardware-in-the-Loop harness of Appendix B.5 against it. It is intended to allow a future student or researcher (Section 5.4, Recommendation 1) to move directly from the software simulation reported in Chapter Four to physical hardware validation.

**C.1 Hardware and Software Requirements**

> • **Development board:** an STM32H7-series board (e.g., NUCLEO-H743ZI2 or STM32H747I-DISCO), ARM Cortex-M7 core, ≥480 MHz, ≥1 MB SRAM, ≥2 MB Flash (Section 3.6);
>
> • **Programmer/debugger:** an ST-LINK V3 probe (integrated on most Nucleo/Discovery boards) for flashing and power profiling;
>
> • **Host PC:** a Windows, macOS, or Linux computer with a free USB port and a free serial (UART) port for the HIL harness;
>
> • **Software:** STM32CubeIDE (includes the ARM GCC toolchain and ST-LINK GDB server), STM32CubeMX (bundled with CubeIDE, for peripheral configuration), Python 3.9+ with the pyserial and numpy packages, and a USB-to-UART cable if the board does not expose a virtual COM port directly.

**C.2 Creating the STM32CubeIDE Project**

> 1\. Launch STM32CubeIDE and select File \> New \> STM32 Project.
>
> 2\. In the Target Selector, choose the specific board in use (e.g., NUCLEO-H743ZI2) from the Board Selector tab, then click Next and give the project a name (e.g., on_device_drift_detection).
>
> 3\. When prompted to initialize all peripherals with their default mode, select Yes; this automatically configures the ST-LINK Virtual COM Port UART and the user LED used later for the drift indicator.
>
> 4\. In the generated .ioc file, open the Pinout & Configuration view and confirm that USART2 (or the UART connected to the ST-LINK Virtual COM Port on the chosen board) is set to Asynchronous mode, 115200 baud, 8 data bits, no parity, 1 stop bit -- matching the protocol in Appendix A.4 and B.5.
>
> 5\. Select an unused GPIO output pin (e.g., PB0, wired to an external LED and current-limiting resistor, or an on-board user LED) and rename it DRIFT_LED in the Pinout view so that the generated GPIO macros (DRIFT_LED_GPIO_Port, DRIFT_LED_Pin) match Appendix A.4.
>
> 6\. Save the .ioc file to regenerate the HAL initialization code (SystemClock_Config, MX_GPIO_Init, MX_USART2_UART_Init).

**C.3 Adding the Firmware Source Files**

> 1\. Copy forecast_engine.h and drift_monitor.h (Appendix A.1, A.3) into the project's Core/Inc directory, and model_weights.h (generated in full, un-truncated form by export_weights.py, Appendix B) alongside them.
>
> 2\. Copy forecast_engine.cpp (Appendix A.2) into Core/Src.
>
> 3\. Replace the auto-generated Core/Src/main.c with the main.cpp listing of Appendix A.4 (renaming the file extension to .cpp, and enabling C++ support for the project via Project \> Properties \> C/C++ Build \> Settings \> Tool Settings, if not already enabled by the board template).
>
> 4\. Build the project (Project \> Build All) and confirm zero errors. Expected Flash/SRAM usage reported by the linker for the model-and-monitor logic alone should be consistent with the estimates in Section 4.1.5 (approximately 1.3 KB Flash, 1.1 KB SRAM), plus the additional overhead contributed by the HAL and startup code.

**C.4 Flashing and Running the Firmware**

> 1\. Connect the development board to the host PC via the ST-LINK USB port.
>
> 2\. In STM32CubeIDE, select Run \> Debug (or Run \> Run) to flash the compiled firmware to the board over the ST-LINK SWD interface.
>
> 3\. Open a serial terminal (e.g., PuTTY, Tera Term, or the STM32CubeIDE integrated terminal) on the board's Virtual COM Port at 115200 8N1, and confirm that the firmware prints its startup banner: READY,on-device-drift-detection-firmware,v1.
>
> 4\. Identify the operating-system device name of this same serial port (e.g., COM5 on Windows, or /dev/ttyACM0 on Linux) for use by the host HIL harness in the next step.

**C.5 Running the Hardware-in-the-Loop Validation**

> 1\. On the host PC, install the required Python packages: pip install pyserial numpy.
>
> 2\. Export a CSV of the synthetic (or, once available, archival) solar dataset with columns idx, ghi, temperature, humidity, using the dataset.py generator of Appendix B.1.
>
> 3\. Run the HIL harness against the connected board: python host_hil_harness.py --port COM5 --baud 115200 --csv solar_data.csv --log hil_run_log.csv (substituting the correct port identified in Step C.4.4).
>
> 4\. Observe the streamed console output for \[DRIFT ALERT\] messages, and confirm that the on-board DRIFT_LED illuminates at the same points at which the harness reports an alert.
>
> 5\. After the run completes, inspect hil_run_log.csv (columns: idx, predicted_ghi, actual_ghi, abs_error, drift_flag, rtt_ms) to compute on-hardware RMSE/MAE, detection delay, and round-trip latency for direct comparison against the Software-in-the-Loop figures reported in Sections 4.1.2 and 4.1.4.

**C.6 Power Profiling**

> 1\. Open the STM32CubeMonitor-Power application (or the equivalent ST-LINK V3 power-profiling tool) and connect it to the board's ST-LINK V3 power-measurement channel.
>
> 2\. Configure a measurement window spanning several forecast-and-monitor cycles while the HIL harness of Step C.5 is streaming data.
>
> 3\. Record the average and peak current draw during inference and during drift-flag events, and compare the resulting energy-per-inference figure against the milliwatt-scale power budget described in Section 1.1, completing the resource validation left outstanding in Section 4.1.5 and Section 5.2.

**C.7 Troubleshooting Notes**

> • No startup banner received: confirm the UART baud rate matches 115200 on both the firmware (.ioc configuration) and the host terminal/harness, and that the correct COM port has been selected.
>
> • Firmware builds but resets continuously: check that DRIFT_LED_GPIO_Port/Pin macros in main.cpp match the pin actually configured in the .ioc file (Step C.2.5).
>
> • HIL harness reports serial timeout: increase the pyserial timeout parameter in host_hil_harness.py, and confirm no other application (e.g., a serial terminal) is holding the port open.
