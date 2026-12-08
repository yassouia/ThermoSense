"""Thermal Touch Lab — Interactive Laptop Temperature & Touch Statistics App."""

from __future__ import annotations

import argparse
import os
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

try:
    import joblib
except ImportError:
    joblib = None  # type: ignore

try:
    import winsound
except ImportError:
    winsound = None  # type: ignore

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from sensors import SensorManager, SensorReading
from stats_engine import ExperimentTracker, TouchTrial


BG_DARK = "#0f172a"
BG_CARD = "#1e293b"
BG_PANEL = "#162033"
BORDER_COLOR = "#334155"
FG_TEXT = "#f8fafc"
FG_MUTED = "#94a3b8"
ACCENT_BLUE = "#38bdf8"
ACCENT_AMBER = "#f59e0b"
ACCENT_GREEN = "#22c55e"
ACCENT_RED = "#ef4444"
ACCENT_PURPLE = "#a78bfa"
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "touch_detector_model.joblib",
)


class ThermalTouchApp:
    """Main Tkinter GUI application."""

    def __init__(self, root: tk.Tk, demo: bool = False) -> None:
        self.root = root
        self.demo = demo
        self.root.title(
            "Thermal Touch Lab — Temperature Statistics"
            + (" [DEMO MODE]" if demo else "")
        )
        self.root.geometry("1180x820")
        self.root.minsize(980, 700)
        self.root.configure(bg=BG_DARK)

        self.sensor_manager = SensorManager(demo=demo)
        self.tracker = ExperimentTracker(max_points=36000)
        self.selected_sensor_id: Optional[str] = None
        self.sample_interval_sec: float = 1.0

        # Test Touching (auto sound alert) state
        self.test_touch_mode: bool = False
        self.test_all_sensors: bool = True
        self.alert_threshold_c: float = 0.8
        self.ai_prob_threshold: float = 0.55
        self.model_path: str = DEFAULT_MODEL_PATH
        self.model_artifact: Optional[Dict[str, Any]] = None
        self.detector_mode: str = "Threshold"
        self._ai_consecutive_hits: int = 0
        self._last_ai_prob: Optional[float] = None
        self._consecutive_hits_by_sensor: Dict[str, int] = {}
        self._triggered_sensors: set[str] = set()
        self._touch_alert_active: bool = False
        self._was_baseline_for_alert: bool = False
        self._last_sound_ts: float = 0.0
        self._sound_enabled: bool = True

        self._load_model(self.model_path, silent=True)
        if self.model_artifact is not None:
            self.detector_mode = "AI Model"

        self._poll_queue: queue.Queue[Dict[str, SensorReading]] = queue.Queue(maxsize=4)
        self._stop_event = threading.Event()
        self._poll_trigger = threading.Event()

        self._configure_styles()
        self._build_ui()
        self._bind_shortcuts()

        self._worker = threading.Thread(target=self._poll_loop, daemon=True)
        self._worker.start()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(120, self._process_queue)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background=BG_DARK)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("TLabel", background=BG_DARK, foreground=FG_TEXT, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=BG_DARK, foreground=FG_MUTED, font=("Segoe UI", 9))
        style.configure("CardTitle.TLabel", background=BG_CARD, foreground=FG_MUTED, font=("Segoe UI", 9, "bold"))
        style.configure("CardValue.TLabel", background=BG_CARD, foreground=FG_TEXT, font=("Segoe UI", 20, "bold"))
        style.configure("CardSub.TLabel", background=BG_CARD, foreground=FG_MUTED, font=("Segoe UI", 9))

        style.configure(
            "Treeview",
            background=BG_CARD,
            foreground=FG_TEXT,
            fieldbackground=BG_CARD,
            borderwidth=0,
            rowheight=26,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Treeview.Heading",
            background=BG_PANEL,
            foreground=FG_TEXT,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Treeview", background=[("selected", "#334155")])

        style.configure("TNotebook", background=BG_DARK, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=BG_PANEL,
            foreground=FG_MUTED,
            padding=(14, 6),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", BG_CARD)],
            foreground=[("selected", FG_TEXT)],
        )

    def _build_ui(self) -> None:
        # 1. Header bar
        header = tk.Frame(self.root, bg=BG_PANEL, padx=16, pady=10, highlightbackground=BORDER_COLOR, highlightthickness=1)
        header.pack(fill=tk.X)

        left_hdr = tk.Frame(header, bg=BG_PANEL)
        left_hdr.pack(side=tk.LEFT)
        title_txt = "Thermal Touch Lab" + ("  [DEMO]" if self.demo else "")
        tk.Label(
            left_hdr,
            text=title_txt,
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        self.status_label = tk.Label(
            left_hdr,
            text="Detecting thermal sensors...",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        )
        self.status_label.pack(anchor="w")

        right_hdr = tk.Frame(header, bg=BG_PANEL)
        right_hdr.pack(side=tk.RIGHT)

        tk.Label(right_hdr, text="Primary Sensor:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 6))
        self.sensor_var = tk.StringVar()
        self.sensor_combo = ttk.Combobox(right_hdr, textvariable=self.sensor_var, state="readonly", width=30)
        self.sensor_combo.pack(side=tk.LEFT, padx=(0, 12))
        self.sensor_combo.bind("<<ComboboxSelected>>", self._on_sensor_selected)

        tk.Label(right_hdr, text="Rate:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 4))
        self.rate_var = tk.StringVar(value="1.0s")
        rate_combo = ttk.Combobox(right_hdr, textvariable=self.rate_var, values=["0.5s", "1.0s", "2.0s"], state="readonly", width=6)
        rate_combo.pack(side=tk.LEFT, padx=(0, 12))
        rate_combo.bind("<<ComboboxSelected>>", self._on_rate_changed)

        self._make_button(right_hdr, "Export Excel", self._export_data, bg="#0284c7").pack(side=tk.LEFT, padx=(0, 8))
        self._make_button(right_hdr, "Sensor Tips", self._show_tips, bg="#334155").pack(side=tk.LEFT)

        # 2. KPI Cards
        cards_row = tk.Frame(self.root, bg=BG_DARK, padx=16, pady=10)
        cards_row.pack(fill=tk.X)
        for i in range(5):
            cards_row.columnconfigure(i, weight=1, uniform="kpi")

        self.card_current = self._create_kpi_card(cards_row, 0, "CURRENT TEMP", "-- °C", "EMA: --")
        self.card_delta = self._create_kpi_card(cards_row, 1, "Δ VS BASELINE", "--", "Record baseline first")
        self.card_minmax = self._create_kpi_card(cards_row, 2, "MIN / MAX", "-- / --", "Session range")
        self.card_mean = self._create_kpi_card(cards_row, 3, "MEAN / STD DEV", "-- °C", "σ = --")
        self.card_rate = self._create_kpi_card(cards_row, 4, "RATE & CPU LOAD", "-- °C/min", "CPU: -- %")

        # 3. Touch Experiment Controls + Verdict Banner
        ctrl_frame = tk.Frame(self.root, bg=BG_CARD, padx=14, pady=10, highlightbackground=BORDER_COLOR, highlightthickness=1)
        ctrl_frame.pack(fill=tk.X, padx=16, pady=(0, 10))

        top_ctrl = tk.Frame(ctrl_frame, bg=BG_CARD)
        top_ctrl.pack(fill=tk.X)

        tk.Label(top_ctrl, text="Location:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.location_var = tk.StringVar(value="Palm Rest")
        self.location_combo = ttk.Combobox(
            top_ctrl,
            textvariable=self.location_var,
            values=[
                "Palm Rest",
                "Keyboard",
                "Touchpad",
                "Bottom Chassis",
                "Air Intake / Vent",
                "Exhaust Side",
            ],
            width=14,
        )
        self.location_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.location_combo.bind("<<ComboboxSelected>>", self._on_location_changed)
        self.location_var.trace_add("write", lambda *_: self._sync_chassis_position_bar())

        tk.Label(top_ctrl, text="Position:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.position_var = tk.StringVar(value="Center")
        self.position_combo = ttk.Combobox(
            top_ctrl,
            textvariable=self.position_var,
            values=[
                "Center",
                "Top Left",
                "Top Center",
                "Top Right",
                "Middle Left",
                "Middle Right",
                "Bottom Left",
                "Bottom Center",
                "Bottom Right",
                "Whole Area",
            ],
            state="readonly",
            width=12,
        )
        self.position_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.position_combo.bind("<<ComboboxSelected>>", lambda _e=None: self._highlight_chassis_buttons())

        tk.Label(top_ctrl, text="Contact:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.touch_type_var = tk.StringVar(value="All Hand")
        self.touch_type_combo = ttk.Combobox(
            top_ctrl,
            textvariable=self.touch_type_var,
            values=["1 Finger", "2 Fingers", "3 Fingers", "All Hand", "Palm"],
            state="readonly",
            width=9,
        )
        self.touch_type_combo.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_baseline = self._make_button(
            top_ctrl,
            "1. Record Baseline (15s)",
            self._start_baseline,
            bg="#0284c7",
        )
        self.btn_baseline.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_touch = self._make_button(
            top_ctrl,
            "2. Start Touching  [Space]",
            self._toggle_touch,
            bg="#d97706",
        )
        self.btn_touch.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_reset = self._make_button(
            top_ctrl,
            "Reset Stats",
            self._reset_experiment,
            bg="#475569",
        )
        self.btn_reset.pack(side=tk.LEFT)

        self.phase_badge = tk.Label(
            top_ctrl,
            text="IDLE",
            bg="#334155",
            fg=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        )
        self.phase_badge.pack(side=tk.RIGHT)

        # Dynamic Bottom Chassis quick-click position bar (shown when Bottom Chassis selected)
        self.chassis_pos_frame = tk.Frame(ctrl_frame, bg=BG_CARD)
        tk.Label(
            self.chassis_pos_frame,
            text="Bottom Chassis Position:",
            bg=BG_CARD,
            fg=ACCENT_BLUE,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))
        self._chassis_pos_buttons: Dict[str, tk.Button] = {}
        for pos_name in [
            "Top Left",
            "Top Center",
            "Top Right",
            "Middle Left",
            "Center",
            "Middle Right",
            "Bottom Left",
            "Bottom Center",
            "Bottom Right",
        ]:
            btn = tk.Button(
                self.chassis_pos_frame,
                text=pos_name,
                command=lambda p=pos_name: self._select_chassis_position(p),
                bg="#334155",
                fg=FG_TEXT,
                activebackground="#0284c7",
                activeforeground=FG_TEXT,
                relief=tk.FLAT,
                padx=8,
                pady=3,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
            )
            btn.pack(side=tk.LEFT, padx=2)
            self._chassis_pos_buttons[pos_name] = btn

        self.alert_ctrl = tk.Frame(ctrl_frame, bg=BG_CARD)
        self.alert_ctrl.pack(fill=tk.X, pady=(8, 0))
        alert_ctrl = self.alert_ctrl

        self.btn_test_touch = self._make_button(
            alert_ctrl,
            "Test Touching (Sound): OFF",
            self._toggle_test_touch_mode,
            bg="#7c3aed",
        )
        self.btn_test_touch.pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(alert_ctrl, text="Detector:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 4))
        self.detector_var = tk.StringVar(value=self.detector_mode)
        self.detector_combo = ttk.Combobox(
            alert_ctrl,
            textvariable=self.detector_var,
            values=["AI Model", "Threshold"],
            state="readonly",
            width=10,
        )
        self.detector_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.detector_combo.bind("<<ComboboxSelected>>", self._on_detector_changed)

        tk.Label(alert_ctrl, text="Scope:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 4))
        self.scope_var = tk.StringVar(value="All Sensors")
        self.scope_combo = ttk.Combobox(
            alert_ctrl,
            textvariable=self.scope_var,
            values=["All Sensors", "Primary Only"],
            state="readonly",
            width=11,
        )
        self.scope_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.scope_combo.bind("<<ComboboxSelected>>", self._on_scope_changed)

        tk.Label(alert_ctrl, text="Alert Δ:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 4))
        self.threshold_var = tk.StringVar(value="±0.8°C")
        self.threshold_combo = ttk.Combobox(
            alert_ctrl,
            textvariable=self.threshold_var,
            values=["±0.3°C", "±0.5°C", "±0.8°C", "±1.0°C", "±1.5°C", "±2.0°C"],
            state="readonly",
            width=7,
        )
        self.threshold_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.threshold_combo.bind("<<ComboboxSelected>>", self._on_threshold_changed)

        self._make_button(
            alert_ctrl,
            "Load Model",
            self._browse_model,
            bg="#334155",
        ).pack(side=tk.LEFT, padx=(0, 6))

        self._make_button(
            alert_ctrl,
            "Test Sound",
            lambda: self._play_sound("touch", force=True),
            bg="#334155",
        ).pack(side=tk.LEFT, padx=(0, 10))

        init_alert_txt = (
            f"AI Model ready: {self.model_artifact['model_name']} — click 'Test Touching' to detect hand touch."
            if self.model_artifact is not None
            else "Enable 'Test Touching' to make your PC beep when touching shifts the temperature."
        )
        self.alert_status_label = tk.Label(
            alert_ctrl,
            text=init_alert_txt,
            bg=BG_CARD,
            fg=ACCENT_GREEN if self.model_artifact is not None else FG_MUTED,
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.alert_status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.verdict_label = tk.Label(
            ctrl_frame,
            text="Step 1: Leave your hands off the computer and click 'Record Baseline (15s)'. Step 2: Touch the computer and click 'Start Touching'.",
            bg=BG_CARD,
            fg=ACCENT_BLUE,
            font=("Segoe UI", 10),
            anchor="w",
            justify="left",
        )
        self.verdict_label.pack(fill=tk.X, pady=(8, 0))

        # 4. Live Chart
        chart_frame = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        chart_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 10))

        self.fig = Figure(figsize=(10, 4.0), dpi=100, facecolor=BG_CARD)
        self.ax_temp = self.fig.add_subplot(211)
        self.ax_delta = self.fig.add_subplot(212, sharex=self.ax_temp)
        self.ax_cpu = self.ax_delta.twinx()
        self.fig.subplots_adjust(left=0.06, right=0.93, top=0.93, bottom=0.12, hspace=0.22)

        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 5. Bottom Tabs (Sensors + Trials)
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=False, padx=16, pady=(0, 12))

        # Tab 1: All sensors
        tab_sensors = tk.Frame(notebook, bg=BG_CARD)
        notebook.add(tab_sensors, text="All Detected Sensors")

        cols_s = ("name", "source", "status", "current", "baseline", "delta", "min", "max", "mean", "std", "rate")
        self.sensor_tree = ttk.Treeview(tab_sensors, columns=cols_s, show="headings", height=5)
        headings_s = {
            "name": ("Sensor", 190),
            "source": ("Backend Source", 160),
            "status": ("Status", 80),
            "current": ("Current", 75),
            "baseline": ("Baseline", 75),
            "delta": ("Δ Base", 75),
            "min": ("Min", 65),
            "max": ("Max", 65),
            "mean": ("Mean", 70),
            "std": ("Std Dev", 70),
            "rate": ("Rate/min", 80),
        }
        for col, (txt, w) in headings_s.items():
            self.sensor_tree.heading(col, text=txt)
            self.sensor_tree.column(col, width=w, anchor="center" if col not in ("name", "source") else "w")
        self.sensor_tree.tag_configure("alert", background="#14532d", foreground="#86efac")
        self.sensor_tree.tag_configure("static", foreground="#64748b")
        self.sensor_tree.pack(fill=tk.BOTH, expand=True)
        self.sensor_tree.bind("<<TreeviewSelect>>", self._on_tree_sensor_click)

        # Tab 2: Touch trials
        tab_trials = tk.Frame(notebook, bg=BG_CARD)
        notebook.add(tab_trials, text="Touch Trials History")

        cols_t = ("id", "time", "location", "position", "touch_type", "sensor", "duration", "base", "touch_mean", "peak_delta", "cpu_delta", "verdict")
        self.trial_tree = ttk.Treeview(tab_trials, columns=cols_t, show="headings", height=5)
        headings_t = {
            "id": ("#", 36),
            "time": ("Time", 70),
            "location": ("Location", 105),
            "position": ("Position", 95),
            "touch_type": ("Contact", 80),
            "sensor": ("Tested Sensor", 140),
            "duration": ("Dur (s)", 56),
            "base": ("Base °C", 68),
            "touch_mean": ("Touch °C", 70),
            "peak_delta": ("Peak ΔT", 72),
            "cpu_delta": ("CPU Δ%", 62),
            "verdict": ("Statistical Verdict", 230),
        }
        for col, (txt, w) in headings_t.items():
            self.trial_tree.heading(col, text=txt)
            self.trial_tree.column(col, width=w, anchor="center" if col not in ("location", "position", "sensor", "verdict") else "w")
        self.trial_tree.pack(fill=tk.BOTH, expand=True)

        self._sensor_display_map: Dict[str, str] = {}

    def _make_button(self, parent: tk.Widget, text: str, cmd, bg: str) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=FG_TEXT,
            activebackground="#475569",
            activeforeground=FG_TEXT,
            relief=tk.FLAT,
            padx=12,
            pady=5,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )

    def _create_kpi_card(
        self, parent: tk.Widget, col: int, title: str, value: str, sub: str
    ) -> Dict[str, tk.Label]:
        frame = tk.Frame(
            parent,
            bg=BG_CARD,
            padx=12,
            pady=10,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
        )
        frame.grid(row=0, column=col, sticky="nsew", padx=5)
        lbl_title = ttk.Label(frame, text=title, style="CardTitle.TLabel")
        lbl_title.pack(anchor="w")
        lbl_val = ttk.Label(frame, text=value, style="CardValue.TLabel")
        lbl_val.pack(anchor="w", pady=(4, 2))
        lbl_sub = ttk.Label(frame, text=sub, style="CardSub.TLabel")
        lbl_sub.pack(anchor="w")
        return {"value": lbl_val, "sub": lbl_sub}

    def _bind_shortcuts(self) -> None:
        self.root.bind("<space>", self._on_space_key)

    def _on_space_key(self, event: tk.Event) -> None:
        # Don't intercept space if user is typing in location combobox
        if isinstance(event.widget, ttk.Combobox):
            return
        self._toggle_touch()

    def _poll_loop(self) -> None:
        com_initialized = False
        try:
            import pythoncom  # type: ignore

            pythoncom.CoInitialize()
            com_initialized = True
        except Exception:
            pass

        try:
            while not self._stop_event.is_set():
                t_start = time.monotonic()
                try:
                    snapshot = self.sensor_manager.poll()
                    if self._poll_queue.full():
                        try:
                            self._poll_queue.get_nowait()
                        except queue.Empty:
                            pass
                    self._poll_queue.put_nowait(snapshot)
                except Exception:
                    pass

                elapsed = time.monotonic() - t_start
                wait_sec = max(0.05, self.sample_interval_sec - elapsed)
                self._poll_trigger.wait(timeout=wait_sec)
                self._poll_trigger.clear()
        finally:
            if com_initialized:
                try:
                    import pythoncom  # type: ignore

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def _process_queue(self) -> None:
        updated = False
        while True:
            try:
                readings = self._poll_queue.get_nowait()
            except queue.Empty:
                break
            self.tracker.record_snapshot(readings)
            self._sync_sensor_choices(readings)
            updated = True

        if updated:
            self._evaluate_test_touch_alert(new_sample=True)
            self._refresh_ui()

        if not self._stop_event.is_set():
            self.root.after(150, self._process_queue)

    def _sync_sensor_choices(self, readings: Dict[str, SensorReading]) -> None:
        temp_sensors = [r for r in readings.values() if r.kind == "temperature"]
        if not temp_sensors:
            return

        display_items: List[str] = []
        self._sensor_display_map.clear()
        for r in temp_sensors:
            label = f"{r.name} ({r.source})"
            display_items.append(label)
            self._sensor_display_map[label] = r.sensor_id

        self.sensor_combo["values"] = display_items
        if self.selected_sensor_id is None or self.selected_sensor_id not in readings:
            self.selected_sensor_id = temp_sensors[0].sensor_id
            self.sensor_var.set(display_items[0])

    def _on_sensor_selected(self, _event=None) -> None:
        sid = self._sensor_display_map.get(self.sensor_var.get())
        if sid:
            self.selected_sensor_id = sid
            self._refresh_ui()

    def _on_tree_sensor_click(self, _event=None) -> None:
        sel = self.sensor_tree.selection()
        if not sel:
            return
        sid = sel[0]
        meta = self.tracker.sensor_meta.get(sid)
        if meta and meta.kind == "temperature":
            self.selected_sensor_id = sid
            label = f"{meta.name} ({meta.source})"
            if label in self._sensor_display_map:
                self.sensor_var.set(label)
            self._refresh_ui()

    def _on_rate_changed(self, _event=None) -> None:
        val = self.rate_var.get().replace("s", "")
        try:
            self.sample_interval_sec = float(val)
            self._poll_trigger.set()
        except ValueError:
            pass

    def _start_baseline(self) -> None:
        self.sensor_manager.set_demo_touch(False)
        self.tracker.start_baseline(duration_sec=15.0)
        self._refresh_ui()

    def _on_location_changed(self, _event=None) -> None:
        self._sync_chassis_position_bar()

    def _sync_chassis_position_bar(self) -> None:
        loc = self.location_var.get().strip().lower()
        if loc == "bottom chassis":
            if not self.chassis_pos_frame.winfo_ismapped():
                self.chassis_pos_frame.pack(fill=tk.X, pady=(8, 0), before=self.alert_ctrl)
            self._highlight_chassis_buttons()
        else:
            if self.chassis_pos_frame.winfo_ismapped():
                self.chassis_pos_frame.pack_forget()

    def _select_chassis_position(self, pos_name: str) -> None:
        self.position_var.set(pos_name)
        self._highlight_chassis_buttons()

    def _highlight_chassis_buttons(self) -> None:
        current = self.position_var.get().strip()
        for name, btn in self._chassis_pos_buttons.items():
            btn.configure(bg="#0284c7" if name == current else "#334155")

    def _toggle_touch(self) -> None:
        if self.selected_sensor_id is None:
            messagebox.showwarning("No Sensor", "No temperature sensor detected yet.")
            return

        if self.tracker.phase == "touching":
            self.tracker.stop_touch()
            self.sensor_manager.set_demo_touch(False)
        else:
            loc = self.location_var.get().strip() or "Chassis"
            pos = self.position_var.get().strip() or "Center"
            ttype = self.touch_type_var.get().strip() or "All Hand"
            self.tracker.start_touch(loc, self.selected_sensor_id, touch_type=ttype, touch_position=pos)
            self.sensor_manager.set_demo_touch(True)
        self._refresh_ui()

    def _load_model(self, path: str, silent: bool = False) -> bool:
        if joblib is None:
            if not silent:
                messagebox.showerror("Missing Package", "Please install scikit-learn and joblib:\npip install scikit-learn joblib")
            return False
        if not os.path.exists(path):
            if not silent:
                messagebox.showwarning("Model Not Found", f"No model file found at:\n{path}\n\nRun 'python train_model.py' first.")
            return False
        try:
            artifact = joblib.load(path)
            if not isinstance(artifact, dict) or "model" not in artifact or "feature_columns" not in artifact:
                raise ValueError("Invalid model artifact format.")
            self.model_artifact = artifact
            self.model_path = path
            thresh = artifact.get("decision_threshold")
            if isinstance(thresh, (int, float)) and 0.1 <= float(thresh) <= 0.95:
                self.ai_prob_threshold = float(thresh)
            return True
        except Exception as exc:
            if not silent:
                messagebox.showerror("Load Model Failed", f"Could not load model:\n{exc}")
            return False

    def _browse_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Trained Touch Detector Model",
            initialdir=os.path.dirname(self.model_path) if os.path.exists(os.path.dirname(self.model_path)) else ".",
            filetypes=[("Joblib Model (*.joblib)", "*.joblib"), ("All files", "*.*")],
        )
        if not path:
            return
        if self._load_model(path, silent=False):
            self.detector_mode = "AI Model"
            self.detector_var.set("AI Model")
            self._ai_consecutive_hits = 0
            self._last_ai_prob = None
            mname = self.model_artifact.get("model_name", "Model") if self.model_artifact else "Model"
            self.alert_status_label.configure(
                text=f"Loaded AI model: {mname} ({os.path.basename(path)})",
                fg=ACCENT_GREEN,
            )
            self._refresh_ui()

    def _on_detector_changed(self, _event=None) -> None:
        chosen = self.detector_var.get()
        if chosen == "AI Model" and self.model_artifact is None:
            if not self._load_model(self.model_path, silent=False):
                self.detector_var.set("Threshold")
                self.detector_mode = "Threshold"
                return
        self.detector_mode = chosen
        self._ai_consecutive_hits = 0
        self._last_ai_prob = None
        self._consecutive_hits_by_sensor.clear()
        self._triggered_sensors.clear()
        self._touch_alert_active = False
        self._refresh_ui()

    def _predict_with_model(self, feats: Dict[str, float]) -> Optional[Tuple[int, float]]:
        if self.model_artifact is None or not feats:
            return None
        feature_cols: List[str] = self.model_artifact["feature_columns"]
        model = self.model_artifact["model"]
        row = pd.DataFrame([{col: float(feats.get(col, 0.0)) for col in feature_cols}])
        pred = int(model.predict(row)[0])
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(row)[0, 1])
        else:
            prob = float(pred)
        return pred, prob

    def _reset_experiment(self) -> None:
        self.sensor_manager.set_demo_touch(False)
        self.tracker.reset()
        self._ai_consecutive_hits = 0
        self._last_ai_prob = None
        self._consecutive_hits_by_sensor.clear()
        self._triggered_sensors.clear()
        self._touch_alert_active = False
        self._refresh_ui()

    def _on_scope_changed(self, _event=None) -> None:
        self.test_all_sensors = self.scope_var.get() == "All Sensors"
        self._consecutive_hits_by_sensor.clear()
        self._triggered_sensors.clear()
        self._touch_alert_active = False
        self._refresh_ui()

    def _on_threshold_changed(self, _event=None) -> None:
        raw = self.threshold_var.get().replace("±", "").replace("°C", "").strip()
        try:
            self.alert_threshold_c = float(raw)
        except ValueError:
            pass
        self._refresh_ui()

    def _toggle_test_touch_mode(self) -> None:
        if self.selected_sensor_id is None:
            messagebox.showwarning("No Sensor", "No temperature sensor detected yet.")
            return

        self.test_touch_mode = not self.test_touch_mode
        self._ai_consecutive_hits = 0
        self._last_ai_prob = None
        self._consecutive_hits_by_sensor.clear()
        self._triggered_sensors.clear()
        self._touch_alert_active = False

        if self.test_touch_mode:
            if self.detector_mode == "AI Model" and self.model_artifact is None:
                if not self._load_model(self.model_path, silent=True):
                    self.detector_mode = "Threshold"
                    self.detector_var.set("Threshold")
                    messagebox.showinfo(
                        "AI Model Not Found",
                        f"No saved model at:\n{self.model_path}\n\nSwitched to Threshold mode. Run 'python train_model.py' to enable AI detection.",
                    )

            self.btn_test_touch.configure(text="Test Touching (Sound): ON", bg=ACCENT_GREEN)
            has_base = bool(self.tracker.baseline_samples.get(self.selected_sensor_id))
            if not has_base and self.tracker.phase != "baseline":
                self.sensor_manager.set_demo_touch(False)
                self.tracker.start_baseline(duration_sec=6.0)
                self._was_baseline_for_alert = True
            else:
                self._was_baseline_for_alert = False
                self._play_sound("armed", force=True)
        else:
            self._was_baseline_for_alert = False
            self.btn_test_touch.configure(text="Test Touching (Sound): OFF", bg="#7c3aed")
            idle_txt = (
                f"AI Model ready: {self.model_artifact['model_name']} — click 'Test Touching' to detect hand touch."
                if (self.detector_mode == "AI Model" and self.model_artifact is not None)
                else "Enable 'Test Touching' to make your PC beep when touching shifts the temperature."
            )
            self.alert_status_label.configure(
                text=idle_txt,
                fg=ACCENT_GREEN if (self.detector_mode == "AI Model" and self.model_artifact is not None) else FG_MUTED,
            )

        self._refresh_ui()

    def _play_sound(self, kind: str = "touch", force: bool = False) -> None:
        if not self._sound_enabled:
            return
        now = time.monotonic()
        if not force and (now - self._last_sound_ts) < 4.0:
            return
        self._last_sound_ts = now

        def _worker() -> None:
            if winsound is not None:
                try:
                    if kind == "armed":
                        winsound.Beep(660, 90)
                    else:
                        winsound.Beep(880, 130)
                        winsound.Beep(1175, 180)
                    return
                except Exception:
                    try:
                        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                        return
                    except Exception:
                        pass
            try:
                self.root.after(0, self.root.bell)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _evaluate_test_touch_alert(self, new_sample: bool = False) -> None:
        if not self.test_touch_mode or not self.selected_sensor_id:
            return

        if self.tracker.phase == "baseline":
            self._was_baseline_for_alert = True
            self.alert_status_label.configure(
                text="Calibrating quick baseline across sensors... keep hands off the computer.",
                fg=ACCENT_BLUE,
            )
            return

        if self._was_baseline_for_alert:
            self._was_baseline_for_alert = False
            self._play_sound("armed", force=True)

        if self.detector_mode == "AI Model" and self.model_artifact is not None:
            self._evaluate_ai_touch_alert(new_sample=new_sample)
            return

        if self.test_all_sensors:
            target_ids = [
                sid for sid, meta in self.tracker.sensor_meta.items() if meta.kind == "temperature"
            ]
        else:
            target_ids = [self.selected_sensor_id]

        thresh = self.alert_threshold_c
        evaluated = []
        pending = []
        confirmed = []

        for sid in target_ids:
            st = self.tracker.get_sensor_stats(sid)
            if st is None or st.delta_baseline is None:
                continue
            evaluated.append(st)
            if abs(st.delta_baseline) >= thresh:
                if new_sample:
                    self._consecutive_hits_by_sensor[sid] = self._consecutive_hits_by_sensor.get(sid, 0) + 1
                hits = self._consecutive_hits_by_sensor.get(sid, 0)
                if hits >= 2:
                    confirmed.append(st)
                else:
                    pending.append(st)
            else:
                if new_sample:
                    self._consecutive_hits_by_sensor[sid] = 0

        if not evaluated:
            self.alert_status_label.configure(
                text="Waiting for baseline before arming touch sound alert.",
                fg=FG_MUTED,
            )
            return

        if new_sample:
            self._triggered_sensors = {st.sensor_id for st in confirmed}

        if confirmed:
            confirmed.sort(key=lambda s: abs(s.delta_baseline or 0.0), reverse=True)
            if not self._touch_alert_active:
                self._touch_alert_active = True
                self._play_sound("touch", force=False)
            self.phase_badge.configure(text="TOUCH DETECTED!", bg=ACCENT_GREEN)
            summary = ", ".join(
                f"{st.name} ({st.delta_baseline:+.2f}°C)" for st in confirmed[:3]
            )
            extra = f" +{len(confirmed) - 3} more" if len(confirmed) > 3 else ""
            self.alert_status_label.configure(
                text=f"SOUND ALERT! {len(confirmed)} sensor(s): {summary}{extra}",
                fg=ACCENT_GREEN,
            )
        elif pending:
            top = max(pending, key=lambda s: abs(s.delta_baseline or 0.0))
            self.alert_status_label.configure(
                text=f"{top.name} shifted {top.delta_baseline:+.2f}°C — confirming next sample...",
                fg=ACCENT_AMBER,
            )
        else:
            if new_sample:
                max_abs = max(abs(s.delta_baseline or 0.0) for s in evaluated)
                if max_abs < (thresh * 0.6):
                    self._touch_alert_active = False
            scope_txt = f"ALL {len(evaluated)} sensors" if self.test_all_sensors else evaluated[0].name
            top = max(evaluated, key=lambda s: abs(s.delta_baseline or 0.0))
            self.alert_status_label.configure(
                text=f"ARMED ({scope_txt}, ±{thresh:.1f}°C) — max Δ: {top.name} {top.delta_baseline:+.2f}°C",
                fg=ACCENT_BLUE,
            )

    def _evaluate_ai_touch_alert(self, new_sample: bool = False) -> None:
        if self.model_artifact is None:
            return
        model_name = str(self.model_artifact.get("model_name", "AI Model"))

        if new_sample or self._last_ai_prob is None:
            feats = self.tracker.get_latest_feature_vector()
            res = self._predict_with_model(feats)
            if res is None:
                self.alert_status_label.configure(
                    text=f"AI ({model_name}): waiting for sensor samples...",
                    fg=FG_MUTED,
                )
                return
            _pred, prob = res
            self._last_ai_prob = prob
            if prob >= self.ai_prob_threshold:
                self._ai_consecutive_hits += 1
            else:
                self._ai_consecutive_hits = 0
                if prob < (self.ai_prob_threshold - 0.10):
                    self._touch_alert_active = False
                    self._triggered_sensors.clear()

        prob = self._last_ai_prob if self._last_ai_prob is not None else 0.0
        pct = prob * 100.0

        if prob >= self.ai_prob_threshold:
            if self._ai_consecutive_hits >= 2:
                if not self._touch_alert_active:
                    self._touch_alert_active = True
                    self._play_sound("touch", force=False)
                # Highlight active shifting sensors in table
                self._triggered_sensors = {
                    sid
                    for sid, meta in self.tracker.sensor_meta.items()
                    if meta.kind == "temperature"
                    and (st := self.tracker.get_sensor_stats(sid)) is not None
                    and st.delta_baseline is not None
                    and abs(st.delta_baseline) >= 0.4
                }
                self.phase_badge.configure(text="TOUCH DETECTED! (AI)", bg=ACCENT_GREEN)
                self.alert_status_label.configure(
                    text=f"AI SOUND ALERT! {model_name} detected touch ({pct:.0f}% confidence)",
                    fg=ACCENT_GREEN,
                )
            else:
                self.alert_status_label.configure(
                    text=f"AI ({model_name}): {pct:.0f}% touch probability — confirming next sample...",
                    fg=ACCENT_AMBER,
                )
        else:
            self.alert_status_label.configure(
                text=f"AI ARMED ({model_name}) — Touch probability: {pct:.0f}% (triggers ≥{self.ai_prob_threshold * 100:.0f}% ×2)",
                fg=ACCENT_BLUE,
            )

    def _refresh_ui(self) -> None:
        temp_metas = [m for m in self.tracker.sensor_meta.values() if m.kind == "temperature"]
        if temp_metas:
            sources = sorted({m.source for m in temp_metas})
            self.status_label.configure(
                text=f"{len(temp_metas)} temperature sensor(s) active  •  Sources: {', '.join(sources)}",
                fg=ACCENT_GREEN if not self.demo else ACCENT_AMBER,
            )
        else:
            self.status_label.configure(
                text="No hardware temperature sensor found. Click 'Sensor Tips' or run as Administrator / LibreHardwareMonitor.",
                fg=ACCENT_RED,
            )

        self._update_phase_banner()
        self._evaluate_test_touch_alert(new_sample=False)
        self._update_cards()
        self._update_tables()
        self._update_chart()

    def _update_phase_banner(self) -> None:
        phase = self.tracker.phase
        if phase == "baseline":
            rem = 0.0
            if self.tracker.baseline_end_rel is not None and self.selected_sensor_id:
                buf = self.tracker.history.get(self.selected_sensor_id)
                cur_rel = buf[-1].rel_sec if buf else 0.0
                rem = max(0.0, self.tracker.baseline_end_rel - cur_rel)
            self.phase_badge.configure(text=f"BASELINE ({rem:.0f}s)", bg="#0284c7")
            self.btn_touch.configure(text="2. Start Touching  [Space]", bg="#d97706")
            self.verdict_label.configure(
                text=f"Recording untouched baseline... Keep hands away from the computer ({rem:.0f}s left).",
                fg=ACCENT_BLUE,
            )
        elif phase == "touching":
            self.phase_badge.configure(text="TOUCHING", bg="#d97706")
            self.btn_touch.configure(text="Stop Touching  [Space]", bg=ACCENT_RED)
            active = self.tracker.trials[-1] if self.tracker.trials else None
            if active is not None:
                verdict, detail = self.tracker.evaluate_trial(active)
                dur = 0.0
                buf = self.tracker.history.get(active.sensor_id)
                if buf:
                    dur = max(0.0, buf[-1].rel_sec - active.start_rel)
                color = ACCENT_GREEN if "Significant" in verdict else (ACCENT_AMBER if "slight" in verdict.lower() else FG_TEXT)
                extra_all = ""
                if self.test_all_sensors:
                    all_eval = self.tracker.evaluate_trial_all_sensors(active)
                    if all_eval:
                        best_sid, best_name, best_delta, _bp, best_v = all_eval[0]
                        extra_all = f"  |  Top sensor: {best_name} ({best_delta:+.2f}°C, {best_v})"
                self.verdict_label.configure(
                    text=f"TOUCH ACTIVE ({dur:.0f}s | {active.touch_type} @ {active.location} [{active.touch_position}]) — {verdict}: {detail}{extra_all}",
                    fg=color,
                )
        else:
            self.phase_badge.configure(text="MONITORING", bg="#334155")
            self.btn_touch.configure(text="2. Start Touching  [Space]", bg="#d97706")
            if self.tracker.trials:
                last = self.tracker.trials[-1]
                verdict, detail = self.tracker.evaluate_trial(last)
                extra_all = ""
                if self.test_all_sensors:
                    all_eval = self.tracker.evaluate_trial_all_sensors(last)
                    if all_eval:
                        _, best_name, best_delta, _, best_v = all_eval[0]
                        extra_all = f"  |  Most responsive: {best_name} ({best_delta:+.2f}°C, {best_v})"
                self.verdict_label.configure(
                    text=f"Last trial (#{last.trial_id}, {last.touch_type} @ {last.location} [{last.touch_position}], {last.duration_sec:.0f}s): {verdict} — {detail}{extra_all}",
                    fg=ACCENT_GREEN if "Significant" in verdict else FG_TEXT,
                )
            elif self.selected_sensor_id and self.tracker.baseline_samples.get(self.selected_sensor_id):
                b_stats = self.tracker.get_sensor_stats(self.selected_sensor_id)
                if b_stats and b_stats.baseline_mean is not None:
                    self.verdict_label.configure(
                        text=f"Baseline ready: {b_stats.baseline_mean:.2f}°C (±{b_stats.baseline_std or 0.0:.2f}°C). Place your hand on the computer and press Space or 'Start Touching'!",
                        fg=ACCENT_GREEN,
                    )

    def _update_cards(self) -> None:
        if not self.selected_sensor_id:
            return
        st = self.tracker.get_sensor_stats(self.selected_sensor_id)
        if st is None:
            return

        self.card_current["value"].configure(text=f"{st.current:.2f} °C")
        self.card_current["sub"].configure(text=f"Smoothed EMA: {st.ema:.2f} °C  ({st.count} samples)")

        if st.delta_baseline is not None:
            sign_color = FG_MUTED
            if st.delta_baseline >= 0.15:
                sign_color = ACCENT_AMBER
            elif st.delta_baseline <= -0.15:
                sign_color = ACCENT_BLUE
            self.card_delta["value"].configure(text=f"{st.delta_baseline:+.2f} °C", foreground=sign_color)
            z_txt = f"z = {st.z_score:+.2f}" if st.z_score is not None else ""
            self.card_delta["sub"].configure(text=f"Base: {st.baseline_mean:.2f}°C  {z_txt}")
        else:
            self.card_delta["value"].configure(text="--", foreground=FG_TEXT)
            self.card_delta["sub"].configure(text="Record baseline first")

        self.card_minmax["value"].configure(text=f"{st.minimum:.2f} / {st.maximum:.2f}")
        spread = st.maximum - st.minimum
        spread_note = (
            "Static sensor (no changes yet — try another sensor)"
            if (st.count >= 15 and spread < 1e-6)
            else f"Spread: {spread:.2f} °C"
        )
        self.card_minmax["sub"].configure(text=spread_note)

        self.card_mean["value"].configure(text=f"{st.mean:.2f} °C")
        self.card_mean["sub"].configure(text=f"Median: {st.median:.2f} °C  |  σ = {st.std_dev:.3f}")

        cpu_txt = "CPU: --"
        for sid, meta in self.tracker.sensor_meta.items():
            if meta.kind == "cpu_load":
                cpu_st = self.tracker.get_sensor_stats(sid)
                if cpu_st is not None:
                    cpu_txt = f"CPU Load: {cpu_st.current:.1f}% (avg {cpu_st.mean:.1f}%)"
                break
        self.card_rate["value"].configure(text=f"{st.rate_per_min:+.2f} °C/m")
        self.card_rate["sub"].configure(text=cpu_txt)

    def _update_tables(self) -> None:
        # Sensors table
        for item in self.sensor_tree.get_children():
            self.sensor_tree.delete(item)

        for sid, meta in self.tracker.sensor_meta.items():
            if meta.kind != "temperature":
                continue
            st = self.tracker.get_sensor_stats(sid)
            if st is None:
                continue
            is_static = st.count >= 15 and (st.maximum - st.minimum) < 1e-6
            if sid in self._triggered_sensors:
                status_txt, row_tags = "ALERT!", ("alert",)
            elif is_static:
                status_txt, row_tags = "STATIC", ("static",)
            else:
                status_txt, row_tags = "ACTIVE", ()

            self.sensor_tree.insert(
                "",
                tk.END,
                iid=sid,
                tags=row_tags,
                values=(
                    st.name,
                    st.source,
                    status_txt,
                    f"{st.current:.2f}°C",
                    f"{st.baseline_mean:.2f}°C" if st.baseline_mean is not None else "--",
                    f"{st.delta_baseline:+.2f}°C" if st.delta_baseline is not None else "--",
                    f"{st.minimum:.2f}",
                    f"{st.maximum:.2f}",
                    f"{st.mean:.2f}",
                    f"{st.std_dev:.3f}",
                    f"{st.rate_per_min:+.2f}",
                ),
            )

        # Trials table
        for item in self.trial_tree.get_children():
            self.trial_tree.delete(item)

        for tr in reversed(self.tracker.trials):
            verdict, _ = self.tracker.evaluate_trial(tr)
            dur = tr.duration_sec
            if tr.end_rel is None:
                buf = self.tracker.history.get(tr.sensor_id)
                if buf:
                    dur = max(0.0, buf[-1].rel_sec - tr.start_rel)
            self.trial_tree.insert(
                "",
                tk.END,
                values=(
                    tr.trial_id,
                    tr.start_wall,
                    tr.location,
                    tr.touch_position,
                    tr.touch_type,
                    tr.sensor_name,
                    f"{dur:.1f}",
                    f"{tr.baseline_mean:.2f}" if tr.baseline_mean is not None else "--",
                    f"{tr.touch_mean:.2f}" if tr.touch_mean is not None else "--",
                    f"{tr.delta_peak:+.2f}°C" if tr.delta_peak is not None else "--",
                    f"{tr.cpu_delta:+.1f}%" if tr.cpu_delta is not None else "--",
                    verdict,
                ),
            )

    def _update_chart(self) -> None:
        self.ax_temp.clear()
        self.ax_delta.clear()
        self.ax_cpu.clear()

        for ax in (self.ax_temp, self.ax_delta):
            ax.set_facecolor(BG_DARK)
            ax.tick_params(colors=FG_MUTED, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color(BORDER_COLOR)
            ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.7)

        self.ax_cpu.tick_params(colors=ACCENT_PURPLE, labelsize=8)
        for spine in self.ax_cpu.spines.values():
            spine.set_color(BORDER_COLOR)

        if not self.selected_sensor_id or self.selected_sensor_id not in self.tracker.history:
            self.ax_temp.set_title("Waiting for sensor data...", color=FG_MUTED, fontsize=10)
            self.canvas.draw_idle()
            return

        points = list(self.tracker.history[self.selected_sensor_id])
        if not points:
            self.canvas.draw_idle()
            return

        xs = [p.rel_sec for p in points]
        ys = [p.value for p in points]
        st = self.tracker.get_sensor_stats(self.selected_sensor_id)

        # Rolling smoothed line (5-point window)
        smoothed: List[float] = []
        for i in range(len(ys)):
            win = ys[max(0, i - 4): i + 1]
            smoothed.append(sum(win) / len(win))

        self.ax_temp.plot(xs, ys, color=ACCENT_BLUE, linewidth=1.6, alpha=0.85, label="Raw Temp (°C)")
        self.ax_temp.plot(xs, smoothed, color="#e2e8f0", linewidth=1.4, linestyle="-", label="5-pt Moving Avg")

        # Baseline band & mean line
        if self.tracker.baseline_span is not None:
            b0, b1 = self.tracker.baseline_span
            if b1 > b0:
                self.ax_temp.axvspan(b0, b1, color=ACCENT_BLUE, alpha=0.12, label="Baseline Window")
                self.ax_delta.axvspan(b0, b1, color=ACCENT_BLUE, alpha=0.12)

        if st and st.baseline_mean is not None:
            self.ax_temp.axhline(st.baseline_mean, color=ACCENT_GREEN, linestyle="--", linewidth=1.1, label=f"Baseline ({st.baseline_mean:.2f}°C)")

        # Touch windows
        max_x = xs[-1]
        for idx, (t0, t1, loc) in enumerate(self.tracker.touch_spans):
            end_x = t1 if t1 is not None else max_x
            lbl = "Touching" if idx == 0 else None
            self.ax_temp.axvspan(t0, end_x, color=ACCENT_AMBER, alpha=0.20, label=lbl)
            self.ax_delta.axvspan(t0, end_x, color=ACCENT_AMBER, alpha=0.20)
            y_top = max(ys)
            self.ax_temp.text(t0, y_top, f" {loc}", color=ACCENT_AMBER, fontsize=8, va="top")

        self.ax_temp.set_ylabel("Temp (°C)", color=FG_TEXT, fontsize=9)
        self.ax_temp.set_title(
            f"{st.name if st else self.selected_sensor_id} — Live Temperature & Touch Intervals",
            color=FG_TEXT,
            fontsize=10,
            pad=6,
        )
        self.ax_temp.legend(loc="upper left", facecolor=BG_CARD, edgecolor=BORDER_COLOR, labelcolor=FG_TEXT, fontsize=8, ncol=3)

        # Bottom subplot: ΔT vs Baseline (all sensors or primary) + CPU Load
        plotted_any_delta = False
        if self.test_all_sensors:
            palette = [ACCENT_AMBER, ACCENT_BLUE, ACCENT_GREEN, "#f472b6", "#2dd4bf", "#fb7185"]
            temp_ids = [sid for sid, m in self.tracker.sensor_meta.items() if m.kind == "temperature"]
            for idx, sid in enumerate(temp_ids):
                s_stats = self.tracker.get_sensor_stats(sid)
                if s_stats is None or s_stats.baseline_mean is None:
                    continue
                s_pts = list(self.tracker.history.get(sid, []))
                if not s_pts:
                    continue
                self.ax_delta.plot(
                    [p.rel_sec for p in s_pts],
                    [p.value - s_stats.baseline_mean for p in s_pts],
                    color=palette[idx % len(palette)],
                    linewidth=1.6 if sid == self.selected_sensor_id else 1.2,
                    alpha=0.95 if sid == self.selected_sensor_id else 0.75,
                    label=s_stats.name,
                )
                plotted_any_delta = True
        elif st and st.baseline_mean is not None:
            deltas = [y - st.baseline_mean for y in ys]
            self.ax_delta.plot(xs, deltas, color=ACCENT_AMBER, linewidth=1.5, label=f"{st.name} ΔT (°C)")
            plotted_any_delta = True

        if plotted_any_delta:
            self.ax_delta.axhline(0.0, color=FG_MUTED, linestyle=":", linewidth=0.9)
            if self.test_touch_mode:
                self.ax_delta.axhline(self.alert_threshold_c, color=ACCENT_GREEN, linestyle="--", linewidth=0.9, alpha=0.7)
                self.ax_delta.axhline(-self.alert_threshold_c, color=ACCENT_GREEN, linestyle="--", linewidth=0.9, alpha=0.7)
            self.ax_delta.set_ylabel("ΔT (°C)", color=ACCENT_AMBER, fontsize=9)
            self.ax_delta.legend(loc="upper left", facecolor=BG_CARD, edgecolor=BORDER_COLOR, labelcolor=FG_TEXT, fontsize=7.5, ncol=3)
        else:
            self.ax_delta.text(
                0.5,
                0.5,
                "Record a Baseline (15s) to plot ΔT sensitivity",
                transform=self.ax_delta.transAxes,
                ha="center",
                va="center",
                color=FG_MUTED,
                fontsize=9,
            )
            self.ax_delta.set_ylabel("ΔT (°C)", color=FG_MUTED, fontsize=9)

        self.ax_delta.set_xlabel("Elapsed Time (seconds)", color=FG_MUTED, fontsize=9)

        # Overlay CPU load on twin axis
        for sid, meta in self.tracker.sensor_meta.items():
            if meta.kind == "cpu_load" and sid in self.tracker.history:
                cpu_pts = list(self.tracker.history[sid])
                if cpu_pts:
                    self.ax_cpu.plot(
                        [p.rel_sec for p in cpu_pts],
                        [p.value for p in cpu_pts],
                        color=ACCENT_PURPLE,
                        linewidth=1.1,
                        alpha=0.7,
                        label="CPU Load (%)",
                    )
                    self.ax_cpu.set_ylim(0, 105)
                    self.ax_cpu.set_ylabel("CPU %", color=ACCENT_PURPLE, fontsize=9)
                break

        self.canvas.draw_idle()

    def _export_data(self) -> None:
        if not self.tracker.history:
            messagebox.showinfo("Export Data", "No samples collected yet.")
            return
        default_name = f"thermal_touch_ml_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            initialfile=default_name,
            filetypes=[
                ("Excel ML Dataset (*.xlsx)", "*.xlsx"),
                ("CSV raw log (*.csv)", "*.csv"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        if path.lower().endswith(".csv"):
            self.tracker.export_csv(path)
            messagebox.showinfo("Export CSV", f"Saved raw temperature CSV to:\n{path}")
        else:
            self.tracker.export_excel(path)
            messagebox.showinfo(
                "Export Excel",
                f"Saved AI/ML-ready Excel workbook ({len(self.tracker.trials)} test(s)) to:\n{path}\n\n"
                "Sheets included:\n"
                "• ML_Dataset (wide features + label_is_touching + touch_type)\n"
                "• Touch_Trials (all tests #1, #2, ... summary)\n"
                "• All_Tests_By_Sensor (every sensor across every test)\n"
                "• Sensor_&_Feature_Guide (ML training tips)",
            )

    def _show_tips(self) -> None:
        msg = (
            "How to test if touching your computer changes its temperature:\n\n"
            "1. Leave your hands off the computer and click '1. Record Baseline (15s)'.\n"
            "2. Place your palm or fingers firmly on one spot (e.g. Palm Rest, Bottom Chassis, or Air Vent) "
            "and click '2. Start Touching' (or press Space).\n"
            "3. Hold for 20-45 seconds and watch Δ vs Baseline and the Statistical Verdict.\n"
            "4. Check CPU Load % on the bottom chart: if CPU jumps during your touch, CPU heat—not your hand—may explain the rise.\n\n"
            "About Windows Sensors:\n"
            "• By default, Windows exposes ACPI Thermal Zones (often 0.1°C or 1.0°C steps near the motherboard/CPU).\n"
            "• Your hand (~32–35°C skin) warms a cool chassis (~26–29°C) slowly through plastic/metal, OR blocks cooling airflow if placed over a vent.\n"
            "• Want MORE sensors (SSD/NVMe right under the palm rest, individual CPU cores, Motherboard, Fans)? "
            "Run LibreHardwareMonitor in the background (with WMI or Web Server on port 8085 enabled) — this app will auto-detect all of them!"
        )
        messagebox.showinfo("Experiment & Sensor Tips", msg)

    def _on_close(self) -> None:
        self._stop_event.set()
        self._poll_trigger.set()
        self.sensor_manager.close()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Thermal Touch Lab — Windows Temperature Statistics App")
    parser.add_argument("--demo", action="store_true", help="Run with simulated sensors for testing")
    args = parser.parse_args()

    root = tk.Tk()
    ThermalTouchApp(root, demo=args.demo)
    root.mainloop()


if __name__ == "__main__":
    main()
