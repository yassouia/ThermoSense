"""Unit and smoke tests for sensors and stats_engine."""

import os
import tempfile
import unittest

from sensors import SensorManager, SensorReading
from stats_engine import ExperimentTracker, compute_welch_z_and_p


class TestStatsEngine(unittest.TestCase):
    def test_baseline_and_touch_detection(self) -> None:
        tracker = ExperimentTracker()
        t0 = 1000.0

        tracker.start_baseline(duration_sec=10.0, now=t0)
        for i in range(10):
            readings = {
                "s1": SensorReading("s1", "Chassis", "Test", 27.85 + (0.05 if i % 2 else 0.0)),
                "cpu": SensorReading("cpu", "CPU Load", "Test", 10.0, unit="%", kind="cpu_load"),
            }
            tracker.record_snapshot(readings, now=t0 + i)

        # Auto-finishes at t0 + 10.0
        tracker.record_snapshot(
            {
                "s1": SensorReading("s1", "Chassis", "Test", 27.85),
                "cpu": SensorReading("cpu", "CPU Load", "Test", 10.0, unit="%", kind="cpu_load"),
            },
            now=t0 + 10.0,
        )
        self.assertEqual(tracker.phase, "idle")
        self.assertEqual(len(tracker.baseline_samples["s1"]), 10)

        # Start touch trial with +0.50 C warming
        tracker.start_touch("Palm Rest", "s1", now=t0 + 12.0)
        for i in range(8):
            readings = {
                "s1": SensorReading("s1", "Chassis", "Test", 28.35 + (0.05 if i % 2 else 0.0)),
                "cpu": SensorReading("cpu", "CPU Load", "Test", 11.0, unit="%", kind="cpu_load"),
            }
            tracker.record_snapshot(readings, now=t0 + 13.0 + i)

        tracker.stop_touch(now=t0 + 21.0)
        self.assertEqual(len(tracker.trials), 1)
        trial = tracker.trials[0]
        self.assertAlmostEqual(trial.delta_mean, 0.50, places=2)
        verdict, detail = tracker.evaluate_trial(trial)
        self.assertIn("Significant", verdict)
        self.assertIn("warmed", detail)

        st = tracker.get_sensor_stats("s1")
        self.assertIsNotNone(st)
        assert st is not None
        self.assertEqual(st.count, 19)
        self.assertAlmostEqual(st.minimum, 27.85, places=2)
        self.assertAlmostEqual(st.maximum, 28.40, places=2)

    def test_zero_variance_quantized_sensor(self) -> None:
        z, p = compute_welch_z_and_p([27.85, 27.85, 27.85], [27.95, 27.95, 27.95])
        self.assertIsNotNone(z)
        self.assertGreater(z, 0)
        self.assertEqual(p, 0.0)

        z2, p2 = compute_welch_z_and_p([27.85, 27.85, 27.85], [27.85, 27.85, 27.85])
        self.assertEqual(z2, 0.0)
        self.assertEqual(p2, 1.0)

    def test_csv_export(self) -> None:
        tracker = ExperimentTracker()
        tracker.record_snapshot(
            {"s1": SensorReading("s1", "Zone 0", "PDH", 29.15)},
            now=2000.0,
        )
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tf:
            path = tf.name
        try:
            tracker.export_csv(path)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("Zone 0", content)
            self.assertIn("29.15", content)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_demo_sensor_manager(self) -> None:
        mgr = SensorManager(demo=True)
        snap1 = mgr.poll()
        self.assertIn("demo:chassis", snap1)
        mgr.set_demo_touch(True)
        snap2 = mgr.poll()
        self.assertGreater(snap2["demo:chassis"].value, snap1["demo:chassis"].value)
        mgr.close()

    def test_all_sensors_trial_evaluation(self) -> None:
        tracker = ExperimentTracker()
        t0 = 3000.0
        tracker.start_baseline(duration_sec=5.0, now=t0)
        for i in range(5):
            tracker.record_snapshot(
                {
                    "s1": SensorReading("s1", "Static Zone", "PDH", 27.85),
                    "s2": SensorReading("s2", "NVMe Composite", "NVMe", 45.0),
                },
                now=t0 + i,
            )
        tracker.finish_baseline(now=t0 + 5.0)
        tracker.start_touch("Palm Rest", "s1", now=t0 + 6.0)
        for i in range(5):
            tracker.record_snapshot(
                {
                    "s1": SensorReading("s1", "Static Zone", "PDH", 27.85),
                    "s2": SensorReading("s2", "NVMe Composite", "NVMe", 44.0),
                },
                now=t0 + 6.0 + i,
            )
        tracker.stop_touch(now=t0 + 11.0)
        results = tracker.evaluate_trial_all_sensors(tracker.trials[0])
        self.assertEqual(results[0][0], "s2")
        self.assertAlmostEqual(results[0][2], -1.0, places=2)
        self.assertEqual(results[0][4], "Significant!")

    def test_excel_ml_export(self) -> None:
        from openpyxl import load_workbook

        tracker = ExperimentTracker()
        t0 = 4000.0
        tracker.start_baseline(duration_sec=5.0, now=t0)
        for i in range(6):
            tracker.record_snapshot(
                {
                    "nvme:0:0": SensorReading("nvme:0:0", "NVMe Drive 0 Composite", "NVMe", 45.0),
                    "nvme:0:1": SensorReading("nvme:0:1", "NVMe Drive 0 Sensor 1", "NVMe", 68.0 + (i % 2)),
                    "pdh:cpu_total": SensorReading("pdh:cpu_total", "CPU Load", "PDH", 20.0 + i, unit="%", kind="cpu_load"),
                },
                now=t0 + i,
            )
        tracker.finish_baseline(now=t0 + 6.0)
        tracker.start_touch("Palm Rest", "nvme:0:0", touch_type="1 Finger", touch_position="Center", now=t0 + 7.0)
        for i in range(4):
            tracker.record_snapshot(
                {
                    "nvme:0:0": SensorReading("nvme:0:0", "NVMe Drive 0 Composite", "NVMe", 44.0),
                    "nvme:0:1": SensorReading("nvme:0:1", "NVMe Drive 0 Sensor 1", "NVMe", 65.0),
                    "pdh:cpu_total": SensorReading("pdh:cpu_total", "CPU Load", "PDH", 22.0, unit="%", kind="cpu_load"),
                },
                now=t0 + 7.0 + i,
            )
        tracker.stop_touch(now=t0 + 11.0)

        tracker.start_touch("Bottom Chassis", "nvme:0:1", touch_type="All Hand", touch_position="Bottom Left", now=t0 + 12.0)
        for i in range(4):
            tracker.record_snapshot(
                {
                    "nvme:0:0": SensorReading("nvme:0:0", "NVMe Drive 0 Composite", "NVMe", 43.5),
                    "nvme:0:1": SensorReading("nvme:0:1", "NVMe Drive 0 Sensor 1", "NVMe", 63.0),
                    "pdh:cpu_total": SensorReading("pdh:cpu_total", "CPU Load", "PDH", 21.0, unit="%", kind="cpu_load"),
                },
                now=t0 + 12.0 + i,
            )
        tracker.stop_touch(now=t0 + 16.0)

        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tf:
            path = tf.name
        try:
            tracker.export_excel(path)
            wb = load_workbook(path)
            self.assertEqual(
                wb.sheetnames,
                ["ML_Dataset", "Touch_Trials", "All_Tests_By_Sensor", "Sensor_&_Feature_Guide"],
            )

            ws = wb["ML_Dataset"]
            headers = [cell.value for cell in ws[1]]
            self.assertIn("label_is_touching", headers)
            self.assertIn("touch_position", headers)
            self.assertIn("touch_pos_x", headers)
            self.assertIn("touch_pos_y", headers)
            self.assertIn("touch_type", headers)
            self.assertIn("touch_contact_level", headers)
            self.assertIn("tested_sensor", headers)
            self.assertIn("nvme_drive_0_composite_c", headers)
            self.assertIn("nvme_drive_0_composite_delta_base", headers)
            self.assertIn("nvme_drive_0_composite_roll10_slope_c_min", headers)
            self.assertIn("nvme_drive_0_composite_lag5s_delta", headers)
            self.assertIn("cpu_load_pct", headers)
            self.assertIn("all_temps_abs_delta_max", headers)

            self.assertEqual(ws.max_row, 15)  # 1 header + 6 baseline + 4 trial1 + 4 trial2
            lbl_idx = headers.index("label_is_touching") + 1
            lvl_idx = headers.index("touch_contact_level") + 1
            px_idx = headers.index("touch_pos_x") + 1
            py_idx = headers.index("touch_pos_y") + 1
            labels = [ws.cell(row=r, column=lbl_idx).value for r in range(2, ws.max_row + 1)]
            levels = [ws.cell(row=r, column=lvl_idx).value for r in range(2, ws.max_row + 1)]
            pxs = [ws.cell(row=r, column=px_idx).value for r in range(2, ws.max_row + 1)]
            pys = [ws.cell(row=r, column=py_idx).value for r in range(2, ws.max_row + 1)]
            self.assertEqual(labels, [0] * 6 + [1] * 8)
            self.assertEqual(levels, [0] * 6 + [1] * 4 + [4] * 4)
            self.assertEqual(pxs, [0.0] * 10 + [-1.0] * 4)
            self.assertEqual(pys, [0.0] * 10 + [-1.0] * 4)

            # Ensure no None/NaN values in numeric feature columns
            for r in range(2, ws.max_row + 1):
                for c in range(1, len(headers) + 1):
                    self.assertIsNotNone(ws.cell(row=r, column=c).value)

            ws_tr = wb["Touch_Trials"]
            self.assertEqual(ws_tr.max_row, 3)  # 1 header + 2 trials

            ws_all = wb["All_Tests_By_Sensor"]
            self.assertEqual(ws_all.max_row, 5)  # 1 header + (2 trials * 2 temp sensors)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_live_feature_vector_matches_ml_dataset(self) -> None:
        tracker = ExperimentTracker()
        t0 = 5000.0
        tracker.start_baseline(duration_sec=4.0, now=t0)
        for i in range(5):
            tracker.record_snapshot(
                {
                    "nvme:0:0": SensorReading("nvme:0:0", "NVMe Drive 0 Composite", "NVMe", 45.0),
                    "pdh:cpu_total": SensorReading("pdh:cpu_total", "CPU Load", "PDH", 20.0 + i, unit="%", kind="cpu_load"),
                },
                now=t0 + i,
            )
        tracker.finish_baseline(now=t0 + 5.0)
        tracker.record_snapshot(
            {
                "nvme:0:0": SensorReading("nvme:0:0", "NVMe Drive 0 Composite", "NVMe", 44.0),
                "pdh:cpu_total": SensorReading("pdh:cpu_total", "CPU Load", "PDH", 25.0, unit="%", kind="cpu_load"),
            },
            now=t0 + 6.0,
        )

        headers, rows, _ = tracker.build_ml_dataset()
        last_row = dict(zip(headers, rows[-1]))
        live = tracker.get_latest_feature_vector()
        for k, v in live.items():
            self.assertIn(k, last_row)
            self.assertAlmostEqual(v, float(last_row[k]), places=2)


if __name__ == "__main__":
    unittest.main()
