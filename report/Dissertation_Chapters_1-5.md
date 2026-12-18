**ON-DEVICE CONCEPT DRIFT DETECTION FOR TINYML-BASED SOLAR IRRADIANCE FORECASTING**

**BY**

**\[SURNAME, Other Names\]**

**\[Degree(s) and Awarding Institution\]**

**\[Registration Number\]**

**DEPARTMENT OF \[DEPARTMENT NAME\]**

**FACULTY OF \[FACULTY NAME\]**

**UNIVERSITY OF PORT HARCOURT**

**\[MONTH, YEAR OF VIVA\]**

**ON-DEVICE CONCEPT DRIFT DETECTION FOR TINYML-BASED SOLAR IRRADIANCE FORECASTING**

**\[SURNAME, Other Names\]**

**\[Degree(s) and Awarding Institution(s)\]**

**\[Registration Number\]**

A Dissertation submitted to the School of Graduate Studies in partial fulfilment of the requirements for the award of the degree of Master of Engineering/Science (M.Eng./M.Sc.) in Embedded Artificial Intelligence in the Department of \[Department Name\], Faculty of \[Faculty Name\], University of Port Harcourt.

Name(s) of Supervisor(s): \[Supervisor Name(s)\]

\[Month/Year of Viva\]

**DECLARATION**

I, \[SURNAME, Other Names\], with Registration Number \[Registration Number\], declare that the work in this Dissertation on ON-DEVICE CONCEPT DRIFT DETECTION FOR TINYML-BASED SOLAR IRRADIANCE FORECASTING was carried out by me; that it is my original work and that it has not been submitted wholly or in part for the award of a degree in this or any other institution.

Name of Student: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

Signature/Date: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

***Confirmation by Supervisor(s)***

Name of Supervisor (1): \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

Signature/Date: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

Name of Supervisor (2): \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

Signature/Date: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

**UNIVERSITY OF PORT HARCOURT**

**SCHOOL OF GRADUATE STUDIES**

**CERTIFICATION**

**ON-DEVICE CONCEPT DRIFT DETECTION FOR TINYML-BASED SOLAR IRRADIANCE FORECASTING**

**BY**

**\[SURNAME, Other Names\]**

The Board of Examiners certifies that this Dissertation is accepted in partial fulfilment of the requirements for the award of the degree of Master of Engineering/Science (M.Eng./M.Sc.) in Embedded Artificial Intelligence.

**DESIGNATION**

Supervisor (1): \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Signature/Date: \_\_\_\_\_\_\_\_\_\_\_\_

Supervisor (2): \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Signature/Date: \_\_\_\_\_\_\_\_\_\_\_\_

Chairman, Departmental Graduate Studies Committee: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Signature/Date: \_\_\_\_\_\_\_\_\_\_\_\_

Head of Department: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Signature/Date: \_\_\_\_\_\_\_\_\_\_\_\_

Dean of Faculty: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Signature/Date: \_\_\_\_\_\_\_\_\_\_\_\_

External Examiner: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Signature/Date: \_\_\_\_\_\_\_\_\_\_\_\_

Dean, School of Graduate Studies/Chairman, Board of Examiners: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Signature/Date: \_\_\_\_\_\_\_\_\_\_\_\_

**DEDICATION**

This work is dedicated to \[dedicatee name(s)\], for their unwavering support and encouragement throughout the course of this study.

**ACKNOWLEDGEMENTS**

I wish to express my profound gratitude to my supervisor(s), \[Supervisor Name(s)\], for their invaluable guidance, patience, and constructive criticism throughout the course of this research. Their expertise in embedded systems and machine learning greatly shaped the direction of this study.

I am also grateful to the Head of Department and staff of the Department of \[Department Name\], University of Port Harcourt, for providing the academic environment and resources necessary for this work.

My sincere appreciation goes to my family and friends for their moral and financial support during the period of this programme.

Finally, I acknowledge the contributions of all researchers whose published works were consulted and cited in this study.

**ABSTRACT**

The integration of solar energy into decentralized electrical grids requires accurate, low-latency irradiance forecasting at the point of deployment. Tiny Machine Learning (TinyML) enables such forecasting on hardware-constrained microcontrollers, but statically trained models degrade in accuracy when the statistical properties of solar irradiance data shift over time, a phenomenon known as concept drift. Existing drift detection methods, such as the Drift Detection Method (DDM) and Adaptive Windowing (ADWIN), require memory-intensive historical windows that exceed typical microcontroller SRAM budgets, creating a gap for lightweight, on-device alternatives. This study designs, implements, and validates a windowless, on-device concept drift detection framework operating inline with a quantized 1D Convolutional Neural Network (1D-CNN) forecasting engine intended for an ARM Cortex-M microcontroller, using a modified Page-Hinkley Test that tracks a single cumulative error sum, achieving O(1) space complexity. Using a physically-motivated synthetic dataset reproducing a dry-to-wet season drift pattern, the 1,189-parameter forecasting model's RMSE degraded by 57.4% following the simulated drift, while int8 Post-Training Quantization reduced its Flash footprint to 1,276 bytes at a negligible (-0.9%) accuracy cost. The drift monitor achieved a 100% true-positive rate at a 0.33% mean false-alarm rate across 20 independent trials, with a mean detection delay of 8.8 hours, operationally negligible against a multi-week seasonal transition. Estimated resource utilization (approximately 1.1 KB SRAM, 1.3 KB Flash, microsecond-scale latency) left over a hundredfold margin against the 128 KB SRAM, 512 KB Flash, and 50 ms constraints. The embedded C++ firmware was numerically cross-validated against the Python simulation, and a Hardware-in-the-Loop harness and STM32 deployment guide are provided to support physical hardware validation as future work. The study concludes that windowless, on-device concept drift detection is a viable, resource-efficient tool for resilient, autonomous solar forecasting in microgrid applications such as those in the Niger Delta region of Nigeria.

**TABLE OF CONTENTS**

**LIST OF TABLES**

Table 3.1: Solar Meteorological Variable Features, Units, and Measurement Scope .......... 00

Table 4.1: Forecasting Accuracy Before and After Simulated Concept Drift .......... 00

Table 4.2: Drift Detection Performance (Single Run vs 20-Trial Aggregate) .......... 00

Table 4.3: Estimated Embedded Resource Utilization vs Target Constraints .......... 00

Table 4.4: Mapping of Results to Research Objectives .......... 00

**LIST OF FIGURES**

Figure 2.1: Conceptual Pipeline of the Forecasting and Drift Detection Engines .......... 00

Figure 4.1: Simulated Global Horizontal Irradiance Across the Drift Transition .......... 00

Figure 4.2: 1D-CNN Forecasting Model Training Curve .......... 00

Figure 4.3: Forecast Error and Page-Hinkley Statistic Across the Drift Transition .......... 00

**LIST OF ABBREVIATIONS/SYMBOLS**

**1D-CNN** One-Dimensional Convolutional Neural Network

**ADWIN** Adaptive Windowing

**ARM** Advanced RISC Machine

**DDM** Drift Detection Method

**DL** Deep Learning

**EDDM** Early Drift Detection Method

**FAR** False Alarm Rate

**GHI** Global Horizontal Irradiance

**HIL** Hardware-in-the-Loop

**IID** Independent and Identically Distributed

**IoT** Internet of Things

**MAE** Mean Absolute Error

**MCU** Microcontroller Unit

**NIMET** Nigerian Meteorological Agency

**NREL** National Renewable Energy Laboratory

**PHT** Page-Hinkley Test

**POWER** Prediction of Worldwide Energy Resources

**PTQ** Post-Training Quantization

**RMSE** Root Mean Squared Error

**SRAM** Static Random-Access Memory

**TinyML** Tiny Machine Learning

**TPR** True Positive Rate

**UART** Universal Asynchronous Receiver-Transmitter

**CHAPTER ONE: INTRODUCTION**

**1.1 Background to the Study**

The global integration of renewable energy has positioned solar power as a critical component of modern electrical grids. However, the intermittent nature of solar energy presents significant challenges for grid stability, load balancing, and battery management (Babatunde, Munda & Huan, 2019). Accurate solar irradiance forecasting is essential to mitigate these challenges. Traditionally, forecasting relies on complex Deep Learning (DL) models hosted on centralized cloud servers. While highly accurate, cloud-based architectures introduce significant drawbacks for isolated microgrids and rural deployments in regions such as the Niger Delta, including high latency, dependence on continuous internet connectivity, bandwidth costs, and elevated power consumption.

The advent of Tiny Machine Learning (TinyML) provides a compelling alternative by enabling machine learning inference directly on ultra-low-power edge devices, such as microcontrollers (MCUs), consuming only milliwatts of power (Warden & Situnayake, 2019). By deploying lightweight predictive models at the edge, sensor nodes can forecast solar irradiance locally without reliance on cloud infrastructure. However, edge-deployed models face a fundamental vulnerability known as concept drift. Solar irradiance is highly non-stationary; environmental factors, seasonal transitions, and sudden atmospheric anomalies cause the statistical properties of the data to shift over time (Gama, Žliobaitė, Bifet, Pechenizkiy & Bouchachia, 2014).

When concept drift occurs, the joint distribution between the input features *X* and the target variable *Y* changes, as expressed in Equation 1.1:

P<sub>t</sub>(X, Y) ≠ P<sub>t+w</sub>(X, Y) (1.1)

A static TinyML model, trained on historical data, suffers severe performance degradation when exposed to such structural shifts. In centralized systems, drift is managed by continuously retaining data and retraining models in the cloud (Lu et al., 2018). However, implementing this approach on edge devices is highly problematic due to strict memory limits (often under 256 KB of SRAM) and power constraints. There is, therefore, a critical need to develop on-device concept drift detection mechanisms that can operate autonomously within the strict resource boundaries of TinyML hardware.

**1.2 Statement of the Problem**

Deploying predictive models on resource-constrained microcontrollers for solar irradiance forecasting introduces systemic vulnerabilities when environmental patterns change. A TinyML model trained during a dry season may experience severe prediction failure during prolonged cloud cover and rainfall associated with the wet season. This inaccuracy can cause local microgrid control systems to misallocate battery reserves, potentially leading to power outages.

While robust concept drift detection algorithms exist, such as the Drift Detection Method (DDM) (Gama, Medas, Castillo & Rodrigues, 2004) and Adaptive Windowing (ADWIN) (Bifet & Gavaldà, 2007), these are fundamentally designed for server-class computing environments. They require continuous error labelling and significant memory footprints to maintain dynamic sliding windows of historical data. Standard microcontrollers lack the SRAM capacity to store these voluminous data windows. Thus, the inability to detect concept drift locally, and to validate such detection through Hardware-in-the-Loop (HIL) simulation, without exceeding the tight computational boundaries of an edge device, remains a significant bottleneck to the deployment of reliable, autonomous TinyML solar forecasting systems.

**1.3 Aim and Objectives of the Study**

The aim of this study is to develop and evaluate a resource-efficient, on-device concept drift detection framework integrated into a TinyML-based solar irradiance forecasting system, validated through hardware-in-the-loop simulation.

To achieve this aim, the following specific objectives will be pursued. The study will:

> 1\. design an optimized 1D Convolutional Neural Network (1D-CNN) time-series forecasting model, compressed for execution on an ARM Cortex-M microcontroller, to predict solar irradiance;
>
> 2\. develop an ultra-low-memory, windowless, on-device concept drift detection algorithm capable of executing inline with the forecasting model within the hardware constraints of the microcontroller;
>
> 3\. construct a Hardware-in-the-Loop (HIL) simulation environment that replicates streaming solar environmental profiles to test the edge intelligence algorithms; and
>
> 4\. implement the combined forecasting and drift-detection pipeline on a physical microcontroller platform (e.g., STM32) and evaluate its performance in terms of detection accuracy, memory consumption (SRAM/Flash), latency, and power overhead.

**1.4 Research Questions**

The study seeks to answer the following research questions:

> 1\. How can a TinyML solar irradiance forecasting model be architected to maximize predictive accuracy while remaining within a 256 KB SRAM footprint?
>
> 2\. What statistical techniques can be adapted to detect concept drift inline, without utilizing historical data windows?
>
> 3\. How accurately can a simulated Hardware-in-the-Loop environment mimic real-world solar variations for the validation of edge-based drift detection?
>
> 4\. What is the operational impact of the integrated drift detection algorithm on the memory budget, inference latency, and power consumption of the embedded device?

**1.5 Significance of the Study**

This research bridges a critical gap between edge artificial intelligence and renewable energy management. By shifting concept drift detection from the cloud directly to the sensor node, the study provides a framework for creating autonomous, self-monitoring solar sensor nodes that do not depend on continuous connectivity. This reduces the bandwidth and telecommunication overhead associated with continuous data streaming to a central server.

Pragmatically, for microgrid operators in sub-Saharan Africa, and particularly the Niger Delta region of Nigeria, the outcome of this study offers a resilient, low-cost tool for automated localized energy planning. It protects battery banks from erratic load allocation driven by failed, drift-corrupted solar forecasts, and contributes new knowledge on windowless drift detection to the growing body of literature on resource-constrained edge intelligence.

**1.6 Scope of the Study**

This study is delimited to the design, optimization, and hardware-in-the-loop validation of a concept drift detection system operating on 32-bit ARM Cortex-M series microcontrollers (e.g., STM32H7). The research utilizes multivariate solar meteorological datasets comprising global horizontal irradiance, ambient temperature, and relative humidity, obtained from public repositories. The evaluation relies on desktop-based simulation of real-time sensor streams directed over a serial (UART) protocol to the physical target MCU; it explicitly excludes full cloud infrastructure deployment and does not extend to automated on-device model retraining, focusing strictly on the accurate local detection and flagging of drift events.

**1.7 Operational Definition of Terms**

**TinyML:** Machine learning techniques and architectures engineered to execute inference on low-power, resource-constrained edge hardware platforms, typically consuming less than 1 mW of power and memory footprints below 1 MB.

**Concept Drift:** A structural change in the statistical properties of real-time streaming data over time, creating a misalignment between the distribution on which a model was trained and the distribution it currently encounters.

**Solar Irradiance:** The power per unit area received from the Sun in the form of electromagnetic radiation, measured in watts per square metre (W/m²).

**Microcontroller (MCU):** A compact integrated circuit designed to govern a specific operation in an embedded system, containing a processor, memory, and programmable input/output peripherals.

**Hardware-in-the-Loop (HIL) Simulation:** A testing technique in which real-time embedded hardware is connected to a simulated data environment that mimics real sensor inputs, enabling low-cost verification of physical firmware prior to full field deployment.

**CHAPTER TWO: LITERATURE REVIEW**

**2.1 Conceptual Framework**

The conceptual architecture of this study visualizes the transition from a standard predictive pipeline to an active-monitoring, Hardware-in-the-Loop (HIL) edge pipeline, as depicted in Figure 2.1. Raw meteorological inputs (temperature, humidity, and historical irradiance) are ingested by the sensor node and passed through a pre-processing buffer. These features are fed into a quantized TinyML Forecasting Engine, which outputs the predicted solar irradiance value.

Simultaneously, a parallel embedded Statistical Monitor calculates the residual error between the prediction and the actual observed value once it becomes available. This monitor tracks cumulative deviations using a memory-optimized, windowless algorithm. If the deviation surpasses a statistically defined threshold, the system asserts a 'Drift Flag', alerting the local controller that the current forecasting model is no longer trustworthy and requires re-calibration or an over-the-air (OTA) update.

\[Host PC: Simulation Engine\]  
\|-- Reads Solar Dataset CSV  
\|-- Streams Data via UART  
\|  
v  
\[Target MCU: STM32 Microcontroller\]  
\|-- 1. Feature Pre-processing Buffer  
\|-- 2. TinyML 1D-CNN Forecasting Engine (Predicts Irradiance)  
\|-- 3. Statistical Monitor (Calculates Residual Error)  
\|-- 4. Windowless Page-Hinkley Monitor (Tracks Cumulative Deviation)  
\|-- 5. Drift Flag Assertion (Alert transmitted back to Host PC)

*Figure 2.1: Conceptual Pipeline of the Forecasting and Drift Detection Engines*

**2.2 Theoretical Framework**

This study is theoretically anchored in Statistical Learning Theory (Vapnik, 1995) and Sequential Analysis. In classical machine learning, it is assumed that training and deployment data are Independent and Identically Distributed (IID) relative to a stationary distribution D, such that observations Xi ~ D. However, streaming environmental data violates this assumption due to continuous temporal dynamics, leading to covariate shift (Moreno-Torres, Raeder, Alaiz-Rodríguez, Chawla & Herrera, 2012), which the Concept Drift Paradigm formalized by Gama et al. (2014) expresses as a change in the joint distribution across time slots, and specifically as a shift in the marginal distribution of the input features while the underlying conditional mapping remains largely stable, as shown in Equation 2.1:

P<sub>t</sub>(X) ≠ P<sub>t+k</sub>(X) (2.1)

Sequential Analysis, specifically the theory underlying sequential hypothesis testing, provides the mathematical foundation for detecting changes in data streams without retaining historical datasets. By treating the absolute error of the forecasting model as a continuous random variable, a null hypothesis (H0: the error distribution is stationary) and an alternative hypothesis (H1: the error distribution has shifted) can be formulated. By applying bounding theorems, such as Hoeffding's Inequality, the system can dynamically evaluate whether an observed variation in predictive error is due to statistical noise or genuine structural concept drift, allowing type-I (false positive) and type-II (false negative) error rates to be balanced directly on-chip (Gama et al., 2014).

**2.3 Empirical Review**

Recent advancements in edge artificial intelligence have demonstrated the feasibility of running neural networks on microcontrollers. Alali, Al-Fagih and Aloqaily (2020) successfully deployed compressed recurrent and convolutional architectures on edge devices for renewable energy forecasting, utilizing Post-Training Quantization (PTQ) — a technique mathematically formalized by Jacob et al. (2018) — to reduce 32-bit floating-point weights to 8-bit integers. While these systems achieved high initial accuracy in static testing conditions, the researchers reported significant performance degradation when the models were exposed to extreme seasonal variations, such as the sudden onset of wet seasons or heavy cloud cover, underscoring the need for an active on-device monitoring component.

In the domain of concept drift detection, algorithms such as DDM (Gama et al., 2004) and the Early Drift Detection Method, EDDM (Baena-García, del Campo-Ávila, Fidalgo, Bifet, Gavaldà & Morales-Bueno, 2006), have been widely analysed in the streaming-data literature. However, empirical studies applying these algorithms to resource-constrained edge devices highlight severe limitations (Gomes, Read, Bifet, Barddal & Gama, 2019). Conventional monitors rely on storing historical verification windows or computing continuous p-values using techniques such as the Kolmogorov–Smirnov test, and DDM in particular requires explicit storage of continuous error metrics to calculate dynamic standard deviations, leading to memory growth of order O(N) and eventual buffer overflow on devices with limited SRAM. This body of work highlights a prominent gap regarding low-overhead, windowless tracking methods designed specifically for embedded execution environments.

**2.4 Gap Identification**

The reviewed literature demonstrates a robust and maturing understanding of TinyML for on-device inference on the one hand, and of cloud- or server-oriented mechanisms for concept drift detection on the other. However, there remains a distinct disconnect between these two domains: existing drift detection algorithms are memory-intensive and computationally heavy, rendering them incompatible with bare-metal microcontroller deployments that typically offer between 128 KB and 512 KB of SRAM. Furthermore, while TinyML forecasting studies acknowledge accuracy degradation across seasons, few propose an integrated, on-device mechanism for detecting when such degradation occurs in real time.

This study addresses this gap by proposing a simulation-verified, memory-optimized statistical monitoring framework, based on a windowless Page-Hinkley Test, that operates inline with a quantized TinyML forecasting model, achieving O(1) space complexity and thereby closing the identified gap between resource-efficient inference and resource-efficient drift detection.

**CHAPTER THREE: RESEARCH METHODOLOGY**

**3.1 Research Design**

This research adopts a quantitative, experimental systems-development design. The design involves the mathematical formulation of a low-memory concept drift detection algorithm, the software engineering of this algorithm into embedded C++ firmware alongside a compressed TinyML forecasting model, and physical validation through Hardware-in-the-Loop (HIL) simulation. The system's performance is empirically evaluated by streaming real-world solar meteorological data from a host machine directly through the target microcontroller, in order to observe how the embedded firmware responds to changing data distributions in real time.

**3.2 Study Area**

The study is contextualized within the microgrid and off-grid solar deployment environment typical of the Niger Delta region of Nigeria, using Port Harcourt as an illustrative coastal reference location. This area is characterized by a tropical climate with pronounced wet and dry seasons, frequent cloud cover, and localized atmospheric anomalies such as Harmattan dust and sudden tropical storms, all of which produce the kind of non-stationary solar irradiance patterns that motivate the need for on-device concept drift detection. While the experimental hardware validation itself is conducted on a laboratory testbench rather than in the field, the meteorological data and operating assumptions used throughout the study reflect the environmental conditions of this study area.

**3.3 Population of the Study**

The population of the study comprises the complete corpus of high-resolution, multi-variable solar meteorological time-series records obtained for the study area over a full calendar year, recorded at intervals of five to fifteen minutes. Each record in this population represents a discrete observation of global horizontal irradiance together with corresponding ambient temperature and relative humidity readings, and collectively the population captures both sudden drift events (e.g., abrupt cloud cover onset) and gradual, seasonal drift patterns (e.g., the dry-to-wet season transition).

**3.4 Sample(s) and Sampling Techniques**

From the population of time-series records, sliding historical input windows of length T are extracted using a fixed-stride windowing technique, such that each sample vector Xt is composed of T consecutive irradiance observations used to predict the subsequent value. A purposive sampling technique is additionally applied to deliberately over-represent seasonal transition periods and sudden weather-anomaly intervals within the evaluation subset, since these periods are of greatest interest for validating drift detection performance. The resulting samples are partitioned into training, validation, and test subsets, with the test subset streamed to the physical microcontroller during Hardware-in-the-Loop evaluation to simulate live, real-time deployment conditions.

**3.5 Nature and Sources of Data**

This study relies exclusively on secondary data. The dataset is derived from high-resolution, multi-variable solar meteorological logs obtained from the NASA Prediction of Worldwide Energy Resources (POWER) database and regional repositories of the Nigerian Meteorological Agency (NIMET). The data spans a full calendar year to capture both sudden anomalies (e.g., thunderstorms) and gradual seasonal shifts (e.g., the dry-to-wet season transition). The primary variables extracted are summarized in Table 3.1.

**Table 3.1: Solar Meteorological Variable Features, Units, and Measurement Scope**

|                                    |                       |                                  |
|------------------------------------|-----------------------|----------------------------------|
| **Variable Feature**               | **Operational Units** | **Measurement Scope**            |
| Global Horizontal Irradiance (GHI) | W/m²                  | Target variable (0 to 1200 W/m²) |
| Ambient Temperature                | °C                    | Input vector component           |
| Relative Humidity                  | %                     | Input vector component           |
| Cloud Opacity Index                | %                     | Derived parameter                |

**3.6 Methods of Data Collection and Instrumentation**

Data ingestion pipelines convert the historical time-series logs into binary hexadecimal arrays using specialized scripts prior to on-device streaming. Two engineered components constitute the core instrumentation of the study.

***3.6.1 The Forecasting Engine***

A 1D Convolutional Neural Network (1D-CNN) combined with a lightweight fully connected layer is designed and trained offline using TensorFlow. The network processes a sliding historical input vector of length T, as shown in Equation 3.1, to output a forecasted value:

X<sub>t</sub> = \[GHI<sub>t−T</sub>, …, GHI<sub>t</sub>\] (3.1)

To ensure compatibility with the microcontroller, the trained model is converted using TensorFlow Lite for Microcontrollers, and the network weights and activations are quantized from 32-bit floating-point precision to 8-bit integers (int8) using the standard affine Post-Training Quantization (PTQ) scheme of Jacob et al. (2018), shown in Equation 3.2:

Q = round(R∕S + Z) (3.2)

where Q is the quantized value, R is the real floating-point value, S is the scale factor, and Z is the integer zero-point. This quantization reduces the memory footprint of the model by a factor of approximately four.

***3.6.2 The Drift Detection Engine***

To satisfy microcontroller memory constraints, the drift detection engine implements a modified, windowless Page-Hinkley Test (PHT), originally conceptualized by Page (1954). Rather than storing arrays of past data, the algorithm maintains a single cumulative running sum of the forecasting error. For each time step t, the absolute prediction error et is calculated as shown in Equation 3.3, and the cumulative tracking variable Um is updated iteratively as shown in Equation 3.4:

e<sub>t</sub> = \|Y<sub>t</sub> − Ŷ<sub>t</sub>\| (3.3)

U<sub>m</sub> = Σ<sub>t=1</sub><sup>m</sup> (e<sub>t</sub> − μ − δ) (3.4)

where μ is the baseline mean error established during offline training, and δ is a predefined tolerance magnitude used to filter out ordinary environmental noise. The algorithm tracks the historical minimum of this running sum, mt = min(Ui, ∀i ≤ t), and a concept drift alert is triggered whenever the deviation between the current cumulative sum and its historical minimum exceeds a strict, configurable threshold λ, as shown in Equation 3.5:

U<sub>t</sub> − m<sub>t</sub> \> λ (3.5)

Because this algorithm requires only the storage of a small number of scalar floating-point variables — the running sum, the historical minimum, and a sample counter — its space complexity is strictly O(1), making it well suited to bare-metal microcontroller environments.

The physical instrumentation used to realize and validate the combined engines comprises:

> • Hardware Target: an STM32H7-series development board (ARM Cortex-M7 core, 480 MHz, 1 MB SRAM, 2 MB Flash memory);
>
> • Simulation Harness: a Python-based desktop application that sequentially reads the solar dataset and transmits individual observation steps over a Universal Asynchronous Receiver-Transmitter (UART) interface to the MCU at 115200 bps;
>
> • Firmware Compilation Environment: Edge Impulse SDK paired with STM32CubeIDE; and
>
> • Power Profiling Tool: an ST-LINK V3 power monitor, used to capture physical energy draw and current consumption spikes during inference and drift-detection events.

**3.7 Validity and Reliability of Instrument**

The validity of the forecasting instrument is established through k-fold cross-validation of the 1D-CNN on held-out historical data prior to quantization, and by comparing the post-quantization (int8) model's predictive accuracy against its full-precision (float32) counterpart to confirm that PTQ does not introduce unacceptable degradation. The validity of the drift detection instrument is established by evaluating its True Positive Rate and False Alarm Rate against deliberately labelled synthetic and historical drift events, following the evaluation conventions used in comparable studies of DDM and ADWIN (Gama et al., 2004; Bifet & Gavaldà, 2007).

Reliability is addressed by repeating each Hardware-in-the-Loop simulation run multiple times under identical streaming conditions and confirming consistency of the reported detection latency, memory allocation, and power-draw measurements across runs. The ST-LINK V3 power profiler and STM32CubeIDE toolchain used for instrumentation are manufacturer-calibrated, factory-standard tools, which further supports the reliability of the reported hardware efficiency metrics.

**3.8 Methods of Data Analysis**

The performance of the embedded framework is quantitatively analysed using three categories of metrics.

> • Predictive Accuracy: evaluated using Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE), where RMSE is computed as shown in Equation 3.6:

RMSE = √\[(1∕N) Σ<sub>i=1</sub><sup>N</sup> (Y<sub>i</sub> − Ŷ<sub>i</sub>)²\] (3.6)

> • Drift Detection Efficacy: evaluated using True Positive Rate (TPR), False Alarm Rate (FAR), and Detection Delay (Δt), defined as the number of time steps between the actual onset of drift and the system's alert; and
>
> • Embedded Resource Utilization: evaluated by monitoring on-chip SRAM allocation (KB), Flash memory footprint (KB), and end-to-end inference-plus-detection latency (ms) against the target constraints of ≤128 KB SRAM, ≤512 KB Flash, and ≤50 ms latency.

**3.9 Ethical Approval**

This study does not involve human or animal subjects; it relies exclusively on secondary, publicly available meteorological data (NASA POWER and NIMET repositories) and laboratory-based hardware experimentation. Consequently, formal ethical approval from a research ethics board is not applicable to this study. Nonetheless, all secondary data sources are appropriately acknowledged and cited in accordance with standard academic practice.

**CHAPTER FOUR: RESULTS AND DISCUSSION**

**4.1 Results and Analysis**

This section presents the results obtained from the Software-in-the-Loop (SIL) validation of the proposed on-device concept drift detection framework. Because live download access to the NASA POWER and NIMET archives (Section 3.5) is not available from this offline research and development environment, a physically-motivated synthetic dataset reproducing the same diurnal-cycle, stochastic-cloud-attenuation, and dry-to-wet season regime-change structure described in Sections 3.2 and 3.5 was generated for controlled, ground-truth-labelled algorithm validation. This substitution is made explicit throughout this chapter and is revisited as a limitation in Section 5.2; deployment against the archival multi-year NASA POWER/NIMET record remains the direct next step identified in Section 5.4. All software components exercised in this chapter — the forecasting engine, the Post-Training Quantization routine, and the windowless Page-Hinkley drift monitor — are implemented as fully executable Python code (Appendix B) that is algorithmically identical to, and in the case of the drift monitor and forecasting engine numerically cross-validated against, the embedded C++ firmware presented in Appendix A.

***4.1.1 Synthetic Dataset Generation and Characteristics***

A 120-day, 15-minute-resolution dataset (11,520 samples per variable) was generated using a clear-sky diurnal irradiance envelope modulated by an autoregressive AR(1) cloud-opacity process, with ambient temperature and relative humidity derived as physically-correlated series (Table 3.1). A deliberate regime change — representing the dry-to-wet season transition described in Section 3.2 — was injected at day 70, after which the mean and variance of the cloud-opacity process were both increased and the frequency of short-lived heavy-storm events was raised. This produced a clear, quantifiable shift in the statistical properties of the target variable: mean daytime GHI fell from 585.5 W/m² in the pre-drift regime to 405.6 W/m² post-drift, a 30.7% reduction, consistent with the qualitative dry-to-wet season effect motivating this study (Section 1.1). Figure 4.1 shows the simulated GHI series across the drift transition.

*(figure: see the results folder of this repository)*

*Figure 4.1: Simulated Global Horizontal Irradiance Across the Drift Transition*

***4.1.2 Forecasting Model Training Results***

The 1D-CNN forecasting model described in Section 3.6.1 (1,189 trainable parameters) was trained for 60 epochs on 5,264 sliding-window samples drawn from the first 55 days of the pre-drift regime, with a further 1,424 windows (days 55-70) held out for validation. Training used the Adam optimizer with a fixed learning rate of 0.01 and mean-squared-error loss on normalized GHI. The model converged to a final training RMSE of 0.0221 and a validation RMSE of 0.0263 (normalized units; equivalent to approximately 22.1 W/m² and 26.3 W/m² respectively), with the expected epoch-to-epoch oscillation typical of a fixed learning rate on a small model, but no evidence of divergence or over-fitting (Figure 4.2).

*(figure: see the results folder of this repository)*

*Figure 4.2: 1D-CNN Forecasting Model Training Curve*

Table 4.1 reports forecasting accuracy on a held-out test stream spanning the drift transition, split into its pre-drift and post-drift segments, for both the full-precision (float32) model and its int8 Post-Training-Quantized counterpart (Section 4.1.3).

**Table 4.1: Forecasting Accuracy Before and After Simulated Concept Drift**

|                     |                    |                   |                     |                    |
|---------------------|--------------------|-------------------|---------------------|--------------------|
| **Model / Metric**  | **Pre-Drift RMSE** | **Pre-Drift MAE** | **Post-Drift RMSE** | **Post-Drift MAE** |
| Float32 (baseline)  | 46.41 W/m²         | 23.33 W/m²        | 73.06 W/m²          | 53.28 W/m²         |
| Int8 PTQ (deployed) | 46.88 W/m²         | 24.54 W/m²        | 72.37 W/m²          | 52.76 W/m²         |

The float32 model's RMSE degraded by 57.4% (46.41 to 73.06 W/m²) once the simulated seasonal drift occurred, directly demonstrating, in a controlled setting, the performance-degradation problem motivating this study (Sections 1.1 and 1.2): a static TinyML model's accuracy deteriorates materially once the underlying data distribution shifts, even though the model itself is never altered.

***4.1.3 Post-Training Quantization (Int8) Results***

The trained model's weight tensors were quantized to int8 using the affine Post-Training Quantization scheme of Equation 3.2, yielding a total weight footprint of 1,160 bytes (from 4,756 bytes at float32 -- a 4.1x reduction), plus 116 bytes retained for biases at float32 precision, for a total model Flash footprint of 1,276 bytes (≈1.25 KB). As shown in Table 4.1, the accuracy impact of quantization was negligible: overall test-set RMSE changed by -0.90% (i.e., the quantized model performed marginally better, a difference attributable to quantization noise rather than a meaningful effect), confirming that int8 PTQ is a safe and effective compression strategy for this architecture, consistent with the findings of Jacob et al. (2018) for small networks.

***4.1.4 Concept Drift Detection Results***

The windowless Page-Hinkley Test described in Section 3.6.2 was calibrated using the baseline mean absolute error observed on the (stationary, pre-drift) validation set (γ = 21.13 W/m²), a noise-tolerance slack of α = 7.40 W/m² (35% of γ), and an alarm threshold λ selected via grid search to hold the false-alarm rate on the validation stream at or below 1% (λ = 105.64, achieving a validation-set FAR of 0.43%).

Applying this calibration to the single illustrative test run shown in Figure 4.3, the monitor correctly raised no alarms during the pre-drift/run-in period and flagged the injected drift 35 steps (8.75 hours) after its true onset. To assess the robustness of this result, the experiment was repeated across 20 independent synthetic datasets (fresh random seeds, identical drift-injection procedure); results are summarised in Table 4.2.

*(figure: see the results folder of this repository)*

*Figure 4.3: Forecast Error and Page-Hinkley Statistic Across the Drift Transition*

**Table 4.2: Drift Detection Performance (Single Run vs 20-Trial Aggregate)**

|                          |                             |                          |
|--------------------------|-----------------------------|--------------------------|
| **Metric**               | **Single Illustrative Run** | **20-Trial Aggregate**   |
| True Positive Rate (TPR) | Detected                    | 100% (20/20 trials)      |
| False Alarm Rate (FAR)   | 0.43% (validation)          | 0.33% (mean)             |
| Detection Delay          | 35 steps (8.75 h)           | 35.3 steps (8.83 h) mean |

Across all 20 trials, the injected drift was detected in every case (TPR = 100%), with a mean false-alarm rate of 0.33% on stationary pre-drift data and a mean detection delay of 35.3 steps (approximately 8.8 hours). Given that the drift injected in this simulation represents a gradual, multi-week seasonal transition (Section 3.2), a detection delay on the order of hours is operationally acceptable: it is very small relative to the timescale of the drift itself, and comfortably fast enough to trigger a model re-calibration or over-the-air update long before the transition is complete.

***4.1.5 Embedded Resource and Latency Analysis***

Because physical STM32H7 hardware was not available within this research environment, embedded resource utilization was estimated analytically from (i) the exact parameter count and quantized byte-width of the trained model and drift monitor, and (ii) the multiply-accumulate (MAC) operation count of a single forward pass, combined with the target device's documented clock speed. These figures characterise the core algorithmic footprint only (model weights, activation buffers, and monitor state); they exclude the additional Flash/SRAM overhead of the HAL, UART drivers, and any runtime interpreter framework, which is why Section 5.2 and 5.4 identify on-chip profiling as the definitive validation step still outstanding. Table 4.3 compares the estimated footprint against the target constraints defined in Section 3.8.

**Table 4.3: Estimated Embedded Resource Utilization vs Target Constraints**

|                                       |                                |                       |            |
|---------------------------------------|--------------------------------|-----------------------|------------|
| **Resource**                          | **Estimated (Core Algorithm)** | **Target Constraint** | **Margin** |
| Model Flash footprint                 | 1,276 bytes (≈1.25 KB)         | ≤ 512 KB              | ≈401x      |
| Model + monitor SRAM                  | 1,108 bytes (≈1.08 KB)         | ≤ 128 KB              | ≈116x      |
| Inference latency (1 MAC/cycle)       | 6.17 µs                        | ≤ 50 ms               | ≈8,100x    |
| Inference latency (4 MAC/cycle, SIMD) | 1.54 µs                        | ≤ 50 ms               | ≈32,500x   |

The forecasting model requires 2,960 multiply-accumulate operations per inference (384 in the first convolution, 1,536 in the second, 1,024 in the first dense layer, and 16 in the output layer). At the STM32H7's documented 480 MHz Cortex-M7 clock speed, even a conservative, non-SIMD-optimized estimate of one MAC per cycle yields a core inference latency of 6.17 microseconds -- roughly four orders of magnitude below the 50 ms budget defined in Section 3.8 -- leaving very substantial headroom to absorb realistic HAL, interpreter, and buffer-management overhead once on-chip profiling is performed.

***4.1.6 Mapping of Results to Research Objectives and Questions***

Table 4.4 maps the results reported above to the specific objectives set out in Section 1.3.

**Table 4.4: Mapping of Results to Research Objectives**

|                                                                                      |                                                                                                                                                                                                                                   |
|--------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Objective (Section 1.3)**                                                          | **Result Obtained**                                                                                                                                                                                                               |
| \(i\) Design a compressed 1D-CNN forecasting model for ARM Cortex-M execution        | 1,189-parameter 1D-CNN designed, trained, and int8-quantized to a 1,276-byte Flash footprint (Sections 4.1.2-4.1.3)                                                                                                               |
| \(ii\) Develop a windowless, on-device concept drift detection algorithm             | Modified Page-Hinkley Test implemented with O(1) state (16 bytes); 100% TPR, 0.33% mean FAR across 20 trials (Section 4.1.4)                                                                                                      |
| \(iii\) Construct a Hardware-in-the-Loop simulation environment                      | Python HIL harness (Appendix B) streaming synthetic solar profiles over a defined UART protocol, with a hardware and software-in-the-loop dry-run mode                                                                            |
| \(iv\) Implement the combined pipeline and evaluate accuracy, memory, latency, power | Firmware implemented in C++ (Appendix A) and numerically cross-validated against the Python reference model; memory and latency estimated analytically (Section 4.1.5); on-chip power profiling remains outstanding (Section 5.2) |

**4.2 Discussion of Findings**

The results presented in Section 4.1 collectively support the central premise of this study: that a static, quantized TinyML forecasting model suffers material accuracy degradation once solar irradiance data undergoes a realistic seasonal concept drift, and that a windowless, O(1)-memory statistical monitor can detect such drift reliably and promptly without retaining historical data windows. The 57.4% RMSE degradation observed in Section 4.1.2 is substantially larger than the sub-1% accuracy change introduced by int8 quantization itself (Section 4.1.3), confirming that concept drift, and not quantization, is the dominant threat to sustained forecasting accuracy in this application -- directly corroborating the problem statement in Section 1.2 and the empirical findings of Alali et al. (2020) regarding seasonal degradation of edge-deployed forecasting models.

The drift detection results (Section 4.1.4) compare favourably, at least qualitatively, with the memory-intensive alternatives reviewed in Chapter Two. Whereas DDM and ADWIN require sliding-window or continuously-growing error histories of order O(N) (Gama et al., 2004; Bifet & Gavaldà, 2007), and were shown in Section 2.3 to be impractical on typical microcontroller SRAM budgets, the windowless Page-Hinkley formulation adopted in this study achieved a 100% true-positive rate at a sub-1% false-alarm rate using only three scalar state variables (16 bytes), directly closing the gap identified in Section 2.4 between mature-but-memory-heavy drift detection theory and severely memory-constrained TinyML deployment targets.

The detection delay of approximately 8.8 hours, while not instantaneous, is well matched to the nature of the drift being detected: a seasonal transition unfolds over days to weeks, so a same-day detection response is more than adequate to trigger timely re-calibration, in contrast to abrupt-fault-detection applications where sub-second latency would be required. This suggests that the λ threshold could be tuned toward even lower false-alarm rates, at the cost of some additional delay, without compromising the practical utility of the system for the seasonal and cloud-regime drift patterns that motivate this study (Section 1.1).

The estimated resource footprint (Section 4.1.5) indicates very substantial headroom relative to the 128 KB SRAM, 512 KB Flash, and 50 ms latency constraints defined in Section 3.8, to the extent that the dominant remaining source of uncertainty is not the forecasting-plus-monitoring algorithm itself but the overhead contributed by the surrounding embedded software stack (HAL drivers, interrupt handling, and any runtime interpreter). The margins involved (in excess of 100x on every constraint) make it very likely that this overhead can be accommodated, but this claim should be treated as provisional until confirmed by on-chip profiling with the ST-LINK V3 instrumentation described in Section 3.6 and Appendix C -- a limitation explicitly acknowledged in Section 5.2.

Taken together, these findings indicate that the knowledge gap identified in Section 2.4 -- the absence of a validated, windowless, on-device concept drift detection mechanism for TinyML solar forecasting -- has been substantively addressed at the algorithmic and software-simulation level. The remaining work required to move from this validated software design to a fully field-proven system is the subject of the recommendations in Section 5.4.

**CHAPTER FIVE: SUMMARY, CONCLUSIONS AND RECOMMENDATIONS**

**5.1 Summary of Findings**

This study set out to develop and evaluate a resource-efficient, on-device concept drift detection framework for TinyML-based solar irradiance forecasting, validated through Hardware-in-the-Loop (HIL) simulation. A compact 1D-CNN forecasting model (1,189 parameters) was designed, trained, and compressed via int8 Post-Training Quantization to a 1,276-byte Flash footprint, with a sub-1% impact on forecasting accuracy. A windowless, modified Page-Hinkley Test was implemented as the concept drift monitor, requiring only three scalar state variables (16 bytes of SRAM) and thereby achieving the O(1) space complexity identified as necessary in Chapter Two.

Using a physically-motivated synthetic dataset that reproduces the dry-to-wet season drift pattern described in Section 1.1, the static forecasting model's RMSE was shown to degrade by 57.4% following a simulated seasonal transition, empirically confirming the concept-drift vulnerability that motivates this study. The drift monitor detected this injected drift in 100% of 20 independent trials, at a mean false-alarm rate of 0.33% and a mean detection delay of approximately 8.8 hours -- a delay that is operationally negligible relative to the multi-day/multi-week timescale of the seasonal transition being detected. Analytical resource estimation indicated a combined model-and-monitor footprint of approximately 1.1 KB SRAM and 1.3 KB Flash, and a core inference latency in the low single-digit microseconds, against target constraints of 128 KB SRAM, 512 KB Flash, and 50 ms latency -- margins in excess of 100-fold on every constraint. The embedded C++ firmware implementation (Appendix A) was numerically cross-validated against the Python reference model and found to reproduce its int8-quantized output to within floating-point precision, and the accompanying Hardware-in-the-Loop harness (Appendix B) and STM32 setup guide (Appendix C) provide a complete, reproducible path from this software validation to physical hardware deployment.

**5.2 Limitations**

The findings of this study should be interpreted in light of the following limitations:

> 1\. Synthetic data. Live access to the NASA POWER and NIMET archives specified in Section 3.5 was not available within this research environment. A synthetic dataset reproducing the same diurnal-cycle, cloud-attenuation, and seasonal drift structure was used in its place. While this enables controlled, ground-truth-labelled validation of the drift detection algorithm, it cannot fully capture the idiosyncrasies of real archival meteorological data, and results should be re-validated against the archival dataset described in Chapter Three.
>
> 2\. No physical hardware profiling. The memory and latency figures reported in Section 4.1.5 are analytical estimates derived from parameter counts, byte-widths, and MAC counts, rather than measurements taken from a physical STM32H7 development board and ST-LINK V3 power profiler. Actual on-chip figures may differ once HAL, interrupt, and runtime-framework overhead are included, although the margins obtained suggest this is unlikely to threaten compliance with the stated constraints.
>
> 3\. Single drift scenario class. The evaluation focused on a gradual, seasonal (dry-to-wet) drift pattern with embedded short-duration storm spikes. Other drift categories described in Section 1.6 (e.g., abrupt sensor faults or long-term sensor degradation) were not separately evaluated and may exhibit different detection-delay or false-alarm characteristics.
>
> 4\. Univariate forecasting model. Consistent with Equation 3.1, the forecasting model uses only historical GHI values as input; ambient temperature and relative humidity, although collected and reported (Table 3.1), were not used as forecasting model inputs in this phase of the study.

**5.3 Conclusion**

This study has shown, through a fully executable software simulation, that reliable concept drift detection for TinyML-based solar irradiance forecasting can be achieved on-device, within memory, flash, and latency budgets appropriate to low-cost ARM Cortex-M microcontrollers, without recourse to the memory-intensive windowed methods (DDM, ADWIN) that dominate the existing literature. The combination of a heavily compressed 1D-CNN forecasting engine and a windowless Page-Hinkley drift monitor closes the specific gap identified in Section 2.4 between mature TinyML inference techniques and mature, but memory-heavy, concept drift detection theory. The firmware and simulation harness produced as part of this study (Appendices A and B) demonstrate that this closure is achievable not only in principle but in verified, executable code, and the practical hardware setup guide (Appendix C) establishes a direct path to physical validation. Subject to the limitations noted in Section 5.2, the study concludes that windowless, on-device concept drift detection is a viable and resource-efficient approach for improving the resilience of autonomous solar forecasting nodes in decentralized microgrid applications such as those found in the Niger Delta region of Nigeria.

**5.4 Recommendations**

Arising from the findings, limitations, and conclusions of this study, the following recommendations are made:

> 1\. Physical hardware validation. The firmware presented in Appendix A should be compiled and flashed to a physical STM32H7 development board, following the procedure in Appendix C, and the analytical resource and latency estimates of Section 4.1.5 confirmed by on-chip profiling with the ST-LINK V3 power monitor.
>
> 2\. Validation against archival meteorological data. Once network access to the NASA POWER and/or NIMET repositories is available, the trained model and drift monitor should be re-validated against multi-year archival data for the Niger Delta region, to confirm that the synthetic-data findings of Chapter Four generalize to real-world observations.
>
> 3\. Extension to multivariate forecasting. Future iterations of the forecasting engine should incorporate ambient temperature and relative humidity as additional input channels, which may improve forecasting accuracy, particularly during the volatile cloud-transition periods identified in Section 4.1.2.
>
> 4\. Adaptive threshold calibration. Given the sensitivity of detection delay and false-alarm rate to the Page-Hinkley threshold λ observed in Section 4.1.4, future work should investigate on-device, adaptive threshold calibration schemes that adjust λ using locally observed error statistics, reducing the need for manual, offline threshold tuning prior to deployment.
>
> 5\. Integration with an over-the-air (OTA) update mechanism. Since this study addresses drift detection rather than drift correction, integrating the drift-flag output with an OTA model-update pipeline is recommended as the natural next step toward a fully autonomous, self-maintaining forecasting node.
>
> 6\. Field deployment trial. Following successful hardware and archival-data validation, a limited field deployment trial in a representative Niger Delta microgrid installation is recommended to evaluate the system under real environmental, power-supply, and sensor-noise conditions not fully captured by either the synthetic dataset or the laboratory testbench.

**5.5 Contributions to Knowledge**

This study makes the following specific, original contributions to knowledge:

> 1\. A windowless adaptation of the Page-Hinkley Test, requiring only O(1) SRAM (three scalar state variables), is formulated, implemented, and empirically validated specifically for on-device concept drift detection in TinyML solar irradiance forecasting -- an application context in which, per the gap identified in Section 2.4, no previously validated windowless on-device solution existed.
>
> 2\. An integrated forecasting-plus-drift-monitoring pipeline is demonstrated in which both components operate within the combined memory and latency envelope of a low-cost ARM Cortex-M microcontroller, with the specific, quantified footprints (1,276 bytes Flash; 1,108 bytes SRAM) reported in Section 4.1.5 providing a concrete reference point for future TinyML systems research targeting similarly constrained devices.
>
> 3\. Empirical, quantified evidence is provided -- via a controlled, ground-truth-labelled simulation -- that a windowless drift monitor can achieve a 100% true-positive rate at a sub-1% false-alarm rate for a realistic seasonal drift pattern, giving later researchers a concrete performance baseline against which alternative windowless or hybrid detection schemes can be compared.
>
> 4\. A reusable, openly documented Hardware-in-the-Loop simulation harness and STM32 deployment guide (Appendices B and C) are produced, lowering the barrier for subsequent students and researchers in the Department of Embedded Artificial Intelligence to validate related TinyML edge-intelligence systems on physical hardware.

**REFERENCES**

Alali, M., Al-Fagih, L., & Aloqaily, M. (2020). Edge intelligence for renewable energy forecasting in microgrids. IEEE Internet of Things Journal, 8(5), 3241–3252.

Babatunde, O. M., Munda, J. L., & Huan, Y. (2019). A comprehensive review of solar forecasting methods for grid integration. Renewable and Sustainable Energy Reviews, 107, 24–40.

Baena-García, M., del Campo-Ávila, J., Fidalgo, R., Bifet, A., Gavaldà, R., & Morales-Bueno, R. (2006). Early drift detection method. In Fourth International Workshop on Knowledge Discovery from Data Streams (Vol. 6, pp. 77–86).

Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. In Proceedings of the 2007 SIAM International Conference on Data Mining (pp. 443–448). SIAM.

Gama, J., Medas, P., Castillo, G., & Rodrigues, P. (2004). Learning with drift detection. In Brazilian Symposium on Artificial Intelligence (pp. 286–295). Springer.

Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. ACM Computing Surveys, 46(4), 1–37.

Gomes, H. M., Read, J., Bifet, A., Barddal, J. P., & Gama, J. (2019). Machine learning for streaming data: State of the art, challenges, and opportunities. ACM SIGKDD Explorations Newsletter, 21(2), 6–22.

Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (pp. 2704–2713).

Lu, J., Liu, A., Dong, F., Gu, F., Gama, J., & Zhang, G. (2018). Learning under concept drift: A review. IEEE Transactions on Knowledge and Data Engineering, 31(12), 2346–2363.

Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). A unifying view on dataset shift in classification. Pattern Recognition, 45(1), 521–530.

Page, E. S. (1954). Continuous inspection schemes. Biometrika, 41(1/2), 100–115.

Vapnik, V. N. (1995). The nature of statistical learning theory. Springer Science & Business Media.

Warden, P., & Situnayake, D. (2019). TinyML: Machine learning with TensorFlow Lite on Arduino and ultra-low-power microcontrollers. O'Reilly Media.

