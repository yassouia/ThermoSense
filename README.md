# Thermal Touch Lab

A Python desktop application to monitor real-time computer temperature statistics and test whether touching your laptop/PC with your hand causes measurable temperature changes.

## Features
- **Multi-Backend Sensor Auto-Detection (Windows)**:
  - **Windows NVMe Storage Sensors** (`IOCTL_STORAGE_QUERY_PROPERTY`, reads live SSD Composite and Controller sensors without Administrator privileges).
  - **Windows PDH High-Precision Thermal Zones** (`\Thermal Zone Information(*)\High Precision Temperature`) and **CPU Load %**.
  - **LibreHardwareMonitor / OpenHardwareMonitor** auto-support (via WMI or HTTP JSON `http://localhost:8085/data.json`) for CPU cores, SSD/NVMe, motherboard, and GPU sensors.
  - **Windows ACPI WMI** (`MSAcpi_ThermalZoneTemperature`) and **NVIDIA GPU** (`nvidia-smi`) when available.
- **Test Touching (Sound Alert) Mode (AI Model or Threshold)**:
  - **`Detector: AI Model`** (default when `models/touch_detector_model.joblib` exists): Uses your trained model from `train_model.py` on live engineered features and chimes when touch probability crosses `55%` for 2 consecutive readings. Use **`Load Model`** to load any `.joblib` model file.
  - **`Detector: Threshold`**: Monitors temperature shifts against your chosen `Alert Δ` threshold (`±0.8 °C`) with `Scope: All Sensors` (tests all detected temperature sensors simultaneously) or `Primary Only`.
  - Includes a **`Test Sound`** button to verify speaker output.
- **Touch Experiment Workflow & AI/ML Excel Export**:
  1. **Record Baseline (15s)**: Measures untouched resting mean & noise ($\sigma$).
  2. **Select Location, Position & Contact Type**: Choose location (`Palm Rest`, `Bottom Chassis`, etc.), spatial position (`Center`, `Top Left`, `Top Right`, `Bottom Left`, `Bottom Right`, etc. — selecting `Bottom Chassis` reveals a quick-click zone bar), and contact (`1 Finger`, `2 Fingers`, `3 Fingers`, `All Hand`, `Palm`), then click **`2. Start Touching`** (`Space`). You can switch `Primary Sensor` between tests (Test #1 on Sensor 1, Test #2 on Sensor 2, etc.) and keep all tests in one session.
  3. **Export Excel (`.xlsx`)**: Generates a formatted 4-sheet workbook containing **all tests**:
     - `ML_Dataset`: Wide-format synchronized rows (`1 row = 1 timestamp`) with `label_is_touching` (`0`/`1`), `touch_position`, `touch_pos_x`, `touch_pos_y`, `touch_type`, `touch_contact_level` (`0..4`), `tested_sensor`, per-sensor engineered features (`_c`, `_delta_base`, `_zscore_base`, `_ema`, `_diff_1`, `_roll5_mean`, `_roll5_std`, `_roll10_slope_c_min`, `_lag5s_delta`, `_lag15s_delta`), CPU load context, and cross-sensor aggregates.
     - `Touch_Trials`: Summary of every test (#1, #2, ...) with contact type, tested sensor, and statistical verdict.
     - `All_Tests_By_Sensor`: Per-sensor breakdown for every test across all sensors.
     - `Sensor_&_Feature_Guide`: Sensor metadata and AI train/test split tips (`GroupKFold` by `trial_id`).

## Run the App

```powershell
python app.py
```

To test the UI with simulated sensor readings:

```powershell
python app.py --demo
```

## Tips for Detecting Hand Contact
- Human skin is typically **32–35 °C**, while an idle palm rest or chassis is often **26–30 °C**.
- Internal sensors respond slowly through plastic/aluminum (usually **15–45 seconds** of steady contact).
- Placing your hand near an **air intake/exhaust vent** or over the **SSD/battery area** produces larger, faster changes than touching thick plastic far from a sensor.
- For the most sensitive internal sensors (SSD, motherboard, individual cores), open **LibreHardwareMonitor** in the background and enable *Options → Remote Web Server* (or run it with WMI enabled); Thermal Touch Lab will automatically list those sensors.
