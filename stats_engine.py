"""Real-time statistics and touch-experiment analysis engine."""

from __future__ import annotations

import csv
import math
import re
import statistics
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional, Tuple

from sensors import SensorReading


TOUCH_CONTACT_LEVELS: Dict[str, int] = {
    "no_touch": 0,
    "1 finger": 1,
    "2 fingers": 2,
    "3 fingers": 3,
    "all hand": 4,
    "palm": 4,
}


def contact_level_for(touch_type: str) -> int:
    key = touch_type.strip().lower()
    if key in TOUCH_CONTACT_LEVELS:
        return TOUCH_CONTACT_LEVELS[key]
    return 1 if key and key != "no_touch" else 0


TOUCH_POSITIONS_XY: Dict[str, Tuple[float, float]] = {
    "no_touch": (0.0, 0.0),
    "whole area": (0.0, 0.0),
    "center": (0.0, 0.0),
    "top left": (-1.0, 1.0),
    "top center": (0.0, 1.0),
    "top right": (1.0, 1.0),
    "middle left": (-1.0, 0.0),
    "left": (-1.0, 0.0),
    "middle right": (1.0, 0.0),
    "right": (1.0, 0.0),
    "bottom left": (-1.0, -1.0),
    "bottom center": (0.0, -1.0),
    "bottom right": (1.0, -1.0),
}


def position_xy_for(position: str) -> Tuple[float, float]:
    return TOUCH_POSITIONS_XY.get(position.strip().lower(), (0.0, 0.0))


@dataclass
class SamplePoint:
    timestamp: float  # epoch seconds
    rel_sec: float    # seconds since experiment start
    value: float
    phase: str        # "idle", "baseline", "touching"
    location: str = ""
    trial_id: int = 0
    touch_type: str = ""
    touch_position: str = ""


@dataclass
class TouchTrial:
    trial_id: int
    location: str
    sensor_id: str
    sensor_name: str
    start_rel: float
    end_rel: Optional[float]
    start_wall: str
    baseline_mean: Optional[float]
    baseline_std: Optional[float]
    baseline_cpu: Optional[float]
    touch_type: str = "All Hand"
    touch_position: str = "Center"
    samples: List[float] = field(default_factory=list)
    cpu_samples: List[float] = field(default_factory=list)
    per_sensor_samples: Dict[str, List[float]] = field(default_factory=dict)

    @property
    def contact_level(self) -> int:
        return contact_level_for(self.touch_type)

    @property
    def pos_xy(self) -> Tuple[float, float]:
        return position_xy_for(self.touch_position)

    @property
    def duration_sec(self) -> float:
        if self.end_rel is None:
            return 0.0
        return max(0.0, self.end_rel - self.start_rel)

    @property
    def touch_mean(self) -> Optional[float]:
        return statistics.fmean(self.samples) if self.samples else None

    @property
    def touch_max(self) -> Optional[float]:
        return max(self.samples) if self.samples else None

    @property
    def touch_min(self) -> Optional[float]:
        return min(self.samples) if self.samples else None

    @property
    def delta_mean(self) -> Optional[float]:
        if self.baseline_mean is None or not self.samples:
            return None
        return statistics.fmean(self.samples) - self.baseline_mean

    @property
    def delta_peak(self) -> Optional[float]:
        if self.baseline_mean is None or not self.samples:
            return None
        # Signed deviation of largest magnitude from baseline
        diffs = [x - self.baseline_mean for x in self.samples]
        return max(diffs, key=abs)

    @property
    def cpu_delta(self) -> Optional[float]:
        if self.baseline_cpu is None or not self.cpu_samples:
            return None
        return statistics.fmean(self.cpu_samples) - self.baseline_cpu


@dataclass
class SensorStats:
    sensor_id: str
    name: str
    source: str
    unit: str
    count: int
    current: float
    minimum: float
    maximum: float
    mean: float
    median: float
    std_dev: float
    ema: float
    rate_per_min: float
    baseline_mean: Optional[float]
    baseline_std: Optional[float]
    delta_baseline: Optional[float]
    z_score: Optional[float]


def compute_welch_z_and_p(
    baseline: List[float],
    treatment: List[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Compute Welch-like z/t statistic and approximate two-sided p-value."""
    if len(baseline) < 2 or len(treatment) < 2:
        return None, None

    mean_a = statistics.fmean(baseline)
    mean_b = statistics.fmean(treatment)
    var_a = statistics.variance(baseline)
    var_b = statistics.variance(treatment)

    # Guard against zero-variance quantized sensors (e.g. constant 27.85°C baseline)
    se = math.sqrt((var_a / len(baseline)) + (var_b / len(treatment)))
    diff = mean_b - mean_a
    if se < 1e-6:
        if abs(diff) < 1e-6:
            return 0.0, 1.0
        # Difference exists despite flat baseline & flat treatment (quantized step)
        return (10.0 if diff > 0 else -10.0), 0.0

    stat = diff / se
    # Normal tail approximation (accurate enough for n>=5 live indicators)
    p_val = math.erfc(abs(stat) / math.sqrt(2.0))
    return stat, p_val


class ExperimentTracker:
    """Manages time-series buffers, baseline, touch intervals, and statistics."""

    def __init__(self, max_points: int = 3600) -> None:
        self.max_points = max_points
        self.start_time: Optional[float] = None
        self.phase: str = "idle"  # "idle", "baseline", "touching"
        self.baseline_end_rel: Optional[float] = None

        self.sensor_meta: Dict[str, SensorReading] = {}
        self.history: Dict[str, Deque[SamplePoint]] = {}
        self.ema_values: Dict[str, float] = {}

        # Baseline samples collected during "baseline" phase
        self.baseline_samples: Dict[str, List[float]] = {}
        self.baseline_cpu_samples: List[float] = []
        self.baseline_span: Optional[Tuple[float, float]] = None
        self._baseline_start_rel: Optional[float] = None

        # Touch intervals [(start_rel, end_rel, location)]
        self.touch_spans: List[Tuple[float, Optional[float], str]] = []
        self.trials: List[TouchTrial] = []
        self._active_trial: Optional[TouchTrial] = None

    def reset(self) -> None:
        self.start_time = None
        self.phase = "idle"
        self.baseline_end_rel = None
        self.history.clear()
        self.ema_values.clear()
        self.baseline_samples.clear()
        self.baseline_cpu_samples.clear()
        self.baseline_span = None
        self._baseline_start_rel = None
        self.touch_spans.clear()
        self.trials.clear()
        self._active_trial = None

    def _current_rel(self, now: float) -> float:
        if self.start_time is None:
            self.start_time = now
        return now - self.start_time

    def start_baseline(self, duration_sec: float = 15.0, now: Optional[float] = None) -> None:
        now = now if now is not None else datetime.now().timestamp()
        rel = self._current_rel(now)
        if self.phase == "touching":
            self.stop_touch(now=now)
        self.phase = "baseline"
        self._baseline_start_rel = rel
        self.baseline_end_rel = rel + duration_sec
        self.baseline_samples.clear()
        self.baseline_cpu_samples.clear()
        self.baseline_span = (rel, rel)

    def finish_baseline(self, now: Optional[float] = None) -> None:
        now = now if now is not None else datetime.now().timestamp()
        rel = self._current_rel(now)
        if self.phase == "baseline":
            start = self._baseline_start_rel if self._baseline_start_rel is not None else rel
            self.baseline_span = (start, rel)
            self.phase = "idle"
            self.baseline_end_rel = None

    def start_touch(
        self,
        location: str,
        primary_sensor_id: str,
        touch_type: str = "All Hand",
        touch_position: str = "Center",
        now: Optional[float] = None,
    ) -> None:
        now = now if now is not None else datetime.now().timestamp()
        rel = self._current_rel(now)
        if self.phase == "baseline":
            self.finish_baseline(now=now)
        if self.phase == "touching":
            self.stop_touch(now=now)

        self.phase = "touching"
        self.touch_spans.append((rel, None, f"{location} [{touch_position}] ({touch_type})"))

        b_samples = self.baseline_samples.get(primary_sensor_id, [])
        b_mean = statistics.fmean(b_samples) if b_samples else None
        b_std = statistics.stdev(b_samples) if len(b_samples) >= 2 else (0.0 if b_samples else None)
        b_cpu = statistics.fmean(self.baseline_cpu_samples) if self.baseline_cpu_samples else None

        meta = self.sensor_meta.get(primary_sensor_id)
        sensor_name = meta.name if meta else primary_sensor_id

        trial = TouchTrial(
            trial_id=len(self.trials) + 1,
            location=location,
            sensor_id=primary_sensor_id,
            sensor_name=sensor_name,
            start_rel=rel,
            end_rel=None,
            start_wall=datetime.fromtimestamp(now).strftime("%H:%M:%S"),
            baseline_mean=b_mean,
            baseline_std=b_std,
            baseline_cpu=b_cpu,
            touch_type=touch_type,
            touch_position=touch_position,
        )
        self._active_trial = trial
        self.trials.append(trial)

    def stop_touch(self, now: Optional[float] = None) -> None:
        now = now if now is not None else datetime.now().timestamp()
        rel = self._current_rel(now)
        if self.phase == "touching":
            self.phase = "idle"
            if self.touch_spans and self.touch_spans[-1][1] is None:
                s, _, loc = self.touch_spans[-1]
                self.touch_spans[-1] = (s, rel, loc)
            if self._active_trial is not None:
                self._active_trial.end_rel = rel
                self._active_trial = None

    def record_snapshot(
        self,
        readings: Dict[str, SensorReading],
        now: Optional[float] = None,
    ) -> float:
        now = now if now is not None else datetime.now().timestamp()
        rel = self._current_rel(now)

        # Auto-complete timed baseline
        if (
            self.phase == "baseline"
            and self.baseline_end_rel is not None
            and rel >= self.baseline_end_rel
        ):
            self.finish_baseline(now=now)

        if self.phase == "baseline" and self._baseline_start_rel is not None:
            self.baseline_span = (self._baseline_start_rel, rel)

        active_loc = (
            self._active_trial.location
            if (self.phase == "touching" and self._active_trial is not None)
            else ""
        )
        active_tid = (
            self._active_trial.trial_id
            if (self.phase == "touching" and self._active_trial is not None)
            else 0
        )
        active_ttype = (
            self._active_trial.touch_type
            if (self.phase == "touching" and self._active_trial is not None)
            else ""
        )
        active_tpos = (
            self._active_trial.touch_position
            if (self.phase == "touching" and self._active_trial is not None)
            else ""
        )

        for sid, reading in readings.items():
            self.sensor_meta[sid] = reading
            if sid not in self.history:
                self.history[sid] = deque(maxlen=self.max_points)

            self.history[sid].append(
                SamplePoint(
                    timestamp=now,
                    rel_sec=rel,
                    value=reading.value,
                    phase=self.phase,
                    location=active_loc,
                    trial_id=active_tid,
                    touch_type=active_ttype,
                    touch_position=active_tpos,
                )
            )

            prev_ema = self.ema_values.get(sid)
            alpha = 0.25
            self.ema_values[sid] = (
                reading.value if prev_ema is None else (alpha * reading.value + (1.0 - alpha) * prev_ema)
            )

            if self.phase == "baseline":
                if reading.kind == "cpu_load":
                    self.baseline_cpu_samples.append(reading.value)
                else:
                    self.baseline_samples.setdefault(sid, []).append(reading.value)

        # Update active trial
        if self.phase == "touching" and self._active_trial is not None:
            target = readings.get(self._active_trial.sensor_id)
            if target is not None:
                self._active_trial.samples.append(target.value)
            for sid, reading in readings.items():
                if reading.kind == "cpu_load":
                    self._active_trial.cpu_samples.append(reading.value)
                else:
                    self._active_trial.per_sensor_samples.setdefault(sid, []).append(reading.value)

        return rel

    def _rate_per_min(self, points: List[SamplePoint], window_sec: float = 20.0) -> float:
        if len(points) < 2:
            return 0.0
        t_latest = points[-1].rel_sec
        recent = [p for p in points if (t_latest - p.rel_sec) <= window_sec]
        if len(recent) < 2:
            recent = points[-2:]
        xs = [p.rel_sec for p in recent]
        ys = [p.value for p in recent]
        mx = statistics.fmean(xs)
        my = statistics.fmean(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        if denom < 1e-9:
            return 0.0
        slope_per_sec = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
        return slope_per_sec * 60.0

    def get_sensor_stats(self, sensor_id: str) -> Optional[SensorStats]:
        buf = self.history.get(sensor_id)
        meta = self.sensor_meta.get(sensor_id)
        if not buf or meta is None:
            return None

        points = list(buf)
        vals = [p.value for p in points]
        current = vals[-1]
        mean_val = statistics.fmean(vals)
        med_val = statistics.median(vals)
        std_val = statistics.stdev(vals) if len(vals) >= 2 else 0.0
        ema_val = self.ema_values.get(sensor_id, current)
        rate = self._rate_per_min(points)

        b_vals = self.baseline_samples.get(sensor_id, [])
        b_mean = statistics.fmean(b_vals) if b_vals else None
        b_std = statistics.stdev(b_vals) if len(b_vals) >= 2 else (0.0 if b_vals else None)
        delta = (current - b_mean) if b_mean is not None else None

        z_score: Optional[float] = None
        if b_mean is not None and delta is not None:
            if b_std is not None and b_std > 1e-6:
                z_score = delta / b_std
            elif abs(delta) > 1e-6:
                z_score = 10.0 if delta > 0 else -10.0
            else:
                z_score = 0.0

        return SensorStats(
            sensor_id=sensor_id,
            name=meta.name,
            source=meta.source,
            unit=meta.unit,
            count=len(vals),
            current=current,
            minimum=min(vals),
            maximum=max(vals),
            mean=mean_val,
            median=med_val,
            std_dev=std_val,
            ema=ema_val,
            rate_per_min=rate,
            baseline_mean=b_mean,
            baseline_std=b_std,
            delta_baseline=delta,
            z_score=z_score,
        )

    def evaluate_trial(self, trial: TouchTrial) -> Tuple[str, str]:
        """Return (verdict_label, detail_message) for a touch trial."""
        b_samples = self.baseline_samples.get(trial.sensor_id, [])
        if not b_samples:
            return "No baseline", "Record a baseline first to test significance."
        if len(trial.samples) < 3:
            return "Collecting...", "Keep touching for at least a few seconds."

        stat, p_val = compute_welch_z_and_p(b_samples, trial.samples)
        delta = trial.delta_mean or 0.0
        cpu_note = ""
        if trial.cpu_delta is not None and trial.cpu_delta > 8.0:
            cpu_note = f" (Caution: CPU load rose +{trial.cpu_delta:.1f}% during touch)"

        if stat is None or p_val is None:
            return "Insufficient data", "Need more samples."

        if abs(delta) < 0.05 and p_val >= 0.05:
            return "No change detected", f"Δ {delta:+.2f}°C (within baseline noise){cpu_note}"

        if p_val < 0.01 and abs(delta) >= 0.08:
            direction = "warmed" if delta > 0 else "cooled"
            return (
                "Significant change!",
                f"Sensor {direction} {delta:+.2f}°C (p={p_val:.4f}){cpu_note}",
            )

        if p_val < 0.05:
            return (
                "Possible slight change",
                f"Δ {delta:+.2f}°C (p={p_val:.3f}){cpu_note}",
            )

        return (
            "Not significant",
            f"Δ {delta:+.2f}°C (p={p_val:.2f}, likely normal drift){cpu_note}",
        )

    def evaluate_trial_all_sensors(
        self, trial: TouchTrial
    ) -> List[Tuple[str, str, float, Optional[float], str]]:
        """Evaluate every temperature sensor captured during a touch trial.

        Returns list of (sensor_id, sensor_name, delta_mean, p_value, verdict)
        sorted by largest absolute mean delta descending.
        """
        results: List[Tuple[str, str, float, Optional[float], str]] = []
        for sid, t_samples in trial.per_sensor_samples.items():
            b_samples = self.baseline_samples.get(sid, [])
            if not b_samples or not t_samples:
                continue
            delta = statistics.fmean(t_samples) - statistics.fmean(b_samples)
            stat, p_val = compute_welch_z_and_p(b_samples, t_samples)
            meta = self.sensor_meta.get(sid)
            name = meta.name if meta else sid
            if stat is None or p_val is None:
                verdict = "Insufficient data"
            elif abs(delta) < 0.05 and p_val >= 0.05:
                verdict = "No change"
            elif p_val < 0.01 and abs(delta) >= 0.08:
                verdict = "Significant!"
            elif p_val < 0.05:
                verdict = "Slight change"
            else:
                verdict = "Not significant"
            results.append((sid, name, delta, p_val, verdict))

        results.sort(key=lambda r: abs(r[2]), reverse=True)
        return results

    def export_csv(self, filepath: str) -> None:
        """Write full sensor time-series samples to a CSV file."""
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "timestamp_iso",
                    "elapsed_sec",
                    "phase",
                    "sensor_id",
                    "sensor_name",
                    "source",
                    "value",
                    "unit",
                ]
            )
            rows = []
            for sid, buf in self.history.items():
                meta = self.sensor_meta[sid]
                for pt in buf:
                    rows.append(
                        (
                            pt.rel_sec,
                            datetime.fromtimestamp(pt.timestamp).isoformat(timespec="milliseconds"),
                            round(pt.rel_sec, 3),
                            pt.phase,
                            sid,
                            meta.name,
                            meta.source,
                            pt.value,
                            meta.unit,
                        )
                    )
            rows.sort(key=lambda r: (r[0], r[4]))
            for r in rows:
                writer.writerow(r[1:])

    @staticmethod
    def _slugify_sensor(name: str, used: set[str]) -> str:
        base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        if not base:
            base = "sensor"
        slug = base
        idx = 2
        while slug in used:
            slug = f"{base}_{idx}"
            idx += 1
        used.add(slug)
        return slug

    @staticmethod
    def _slope_c_per_min(xs: List[float], ys: List[float]) -> float:
        if len(xs) < 2:
            return 0.0
        mx = statistics.fmean(xs)
        my = statistics.fmean(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        if denom < 1e-9:
            return 0.0
        return (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom) * 60.0

    def _prepare_ml_context(self, max_tail: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Align snapshots and precompute reference stats for ML feature extraction."""
        if not self.history:
            return None

        snapshots: Dict[float, Dict[str, Any]] = {}
        for sid, buf in self.history.items():
            pts = list(buf)[-max_tail:] if max_tail is not None else list(buf)
            for pt in pts:
                key = round(pt.rel_sec, 4)
                entry = snapshots.get(key)
                if entry is None:
                    entry = {
                        "timestamp": pt.timestamp,
                        "rel_sec": pt.rel_sec,
                        "phase": pt.phase,
                        "location": pt.location,
                        "trial_id": pt.trial_id,
                        "touch_type": pt.touch_type,
                        "touch_position": pt.touch_position,
                        "values": {},
                    }
                    snapshots[key] = entry
                entry["values"][sid] = pt.value

        ordered = [snapshots[k] for k in sorted(snapshots.keys())]
        if not ordered:
            return None

        temp_sids = [
            sid for sid, meta in self.sensor_meta.items()
            if meta.kind == "temperature" and sid in self.history
        ]
        cpu_sids = [
            sid for sid, meta in self.sensor_meta.items()
            if meta.kind == "cpu_load" and sid in self.history
        ]

        used_slugs: set[str] = set()
        slug_map: Dict[str, str] = {}
        for sid in temp_sids:
            slug_map[sid] = self._slugify_sensor(self.sensor_meta[sid].name, used_slugs)

        rel_secs = [float(s["rel_sec"]) for s in ordered]
        aligned: Dict[str, List[float]] = {}
        for sid in temp_sids + cpu_sids:
            series: List[Optional[float]] = [s["values"].get(sid) for s in ordered]
            first_valid = next((v for v in series if v is not None), 0.0)
            filled: List[float] = []
            last_val = first_valid
            for v in series:
                if v is not None:
                    last_val = float(v)
                filled.append(last_val)
            aligned[sid] = filled

        ref_mean: Dict[str, float] = {}
        ref_std: Dict[str, float] = {}
        for sid in temp_sids:
            b = self.baseline_samples.get(sid, [])
            if b:
                src = b
            else:
                full_buf = list(self.history[sid])[:10]
                src = [p.value for p in full_buf] if full_buf else aligned[sid][:10]
            ref_mean[sid] = statistics.fmean(src) if src else 0.0
            ref_std[sid] = statistics.stdev(src) if len(src) >= 2 else 0.0

        cpu_ref_mean = 0.0
        if cpu_sids:
            csid = cpu_sids[0]
            cb = self.baseline_cpu_samples
            if cb:
                csrc = cb
            else:
                full_cbuf = list(self.history[csid])[:10]
                csrc = [p.value for p in full_cbuf] if full_cbuf else aligned[csid][:10]
            cpu_ref_mean = statistics.fmean(csrc) if csrc else 0.0

        ema_series: Dict[str, List[float]] = {}
        for sid in temp_sids:
            vals = aligned[sid]
            emas: List[float] = []
            prev = vals[0]
            for v in vals:
                prev = 0.25 * v + 0.75 * prev
                emas.append(prev)
            if max_tail is not None and sid in self.ema_values and emas:
                emas[-1] = self.ema_values[sid]
            ema_series[sid] = emas

        return {
            "ordered": ordered,
            "temp_sids": temp_sids,
            "cpu_sids": cpu_sids,
            "slug_map": slug_map,
            "rel_secs": rel_secs,
            "aligned": aligned,
            "ref_mean": ref_mean,
            "ref_std": ref_std,
            "cpu_ref_mean": cpu_ref_mean,
            "ema_series": ema_series,
        }

    def _compute_step_features(self, ctx: Dict[str, Any], i: int) -> Dict[str, float]:
        """Compute all numeric ML features for aligned snapshot index i."""
        temp_sids: List[str] = ctx["temp_sids"]
        cpu_sids: List[str] = ctx["cpu_sids"]
        slug_map: Dict[str, str] = ctx["slug_map"]
        rel_secs: List[float] = ctx["rel_secs"]
        aligned: Dict[str, List[float]] = ctx["aligned"]
        ref_mean: Dict[str, float] = ctx["ref_mean"]
        ref_std: Dict[str, float] = ctx["ref_std"]
        cpu_ref_mean: float = ctx["cpu_ref_mean"]
        ema_series: Dict[str, List[float]] = ctx["ema_series"]

        def lag_value(series: List[float], idx: int, lag_sec: float) -> float:
            target_t = rel_secs[idx] - lag_sec
            j = idx
            while j > 0 and rel_secs[j] > target_t:
                j -= 1
            return series[idx] - series[j]

        feats: Dict[str, float] = {}
        step_temps: List[float] = []
        step_deltas: List[float] = []

        for sid in temp_sids:
            sl = slug_map[sid]
            vals = aligned[sid]
            cur = vals[i]
            delta = cur - ref_mean[sid]
            z = delta / max(ref_std[sid], 0.1)
            ema_v = ema_series[sid][i]
            diff1 = (cur - vals[i - 1]) if i > 0 else 0.0
            w5 = vals[max(0, i - 4): i + 1]
            r5_mean = statistics.fmean(w5)
            r5_std = statistics.stdev(w5) if len(w5) >= 2 else 0.0
            xs10 = rel_secs[max(0, i - 9): i + 1]
            ys10 = vals[max(0, i - 9): i + 1]
            slope10 = self._slope_c_per_min(xs10, ys10)
            lag5 = lag_value(vals, i, 5.0)
            lag15 = lag_value(vals, i, 15.0)

            step_temps.append(cur)
            step_deltas.append(delta)

            feats[f"{sl}_c"] = round(cur, 3)
            feats[f"{sl}_delta_base"] = round(delta, 3)
            feats[f"{sl}_zscore_base"] = round(z, 3)
            feats[f"{sl}_ema"] = round(ema_v, 3)
            feats[f"{sl}_diff_1"] = round(diff1, 3)
            feats[f"{sl}_roll5_mean"] = round(r5_mean, 3)
            feats[f"{sl}_roll5_std"] = round(r5_std, 4)
            feats[f"{sl}_roll10_slope_c_min"] = round(slope10, 3)
            feats[f"{sl}_lag5s_delta"] = round(lag5, 3)
            feats[f"{sl}_lag15s_delta"] = round(lag15, 3)

        if cpu_sids:
            cvals = aligned[cpu_sids[0]]
            ccur = cvals[i]
            cw5 = cvals[max(0, i - 4): i + 1]
            cw10 = cvals[max(0, i - 9): i + 1]
            feats["cpu_load_pct"] = round(ccur, 2)
            feats["cpu_load_delta_base"] = round(ccur - cpu_ref_mean, 2)
            feats["cpu_load_roll5_mean"] = round(statistics.fmean(cw5), 2)
            feats["cpu_load_roll10_mean"] = round(statistics.fmean(cw10), 2)

        if step_temps:
            d_mean = statistics.fmean(step_deltas)
            d_abs_max = max(abs(d) for d in step_deltas)
            spread = max(step_temps) - min(step_temps)
        else:
            d_mean = d_abs_max = spread = 0.0

        feats["all_temps_delta_mean"] = round(d_mean, 3)
        feats["all_temps_abs_delta_max"] = round(d_abs_max, 3)
        feats["all_temps_spread_c"] = round(spread, 3)
        feats["active_temp_sensors"] = float(len(step_temps))
        return feats

    def get_latest_feature_vector(self) -> Dict[str, float]:
        """Compute the latest live numeric feature vector for ML model inference."""
        ctx = self._prepare_ml_context(max_tail=80)
        if ctx is None:
            return {}
        last_idx = len(ctx["ordered"]) - 1
        return self._compute_step_features(ctx, last_idx)

    def build_ml_dataset(self) -> Tuple[List[str], List[List[Any]], Dict[str, str]]:
        """Build wide-format ML-ready feature rows (1 row = 1 timestamp snapshot).

        Returns (headers, rows, sensor_slug_map).
        """
        ctx = self._prepare_ml_context(max_tail=None)
        if ctx is None:
            return [], [], {}

        ordered = ctx["ordered"]
        temp_sids = ctx["temp_sids"]
        cpu_sids = ctx["cpu_sids"]
        slug_map = ctx["slug_map"]
        rel_secs = ctx["rel_secs"]

        headers: List[str] = [
            "sample_idx",
            "timestamp_iso",
            "elapsed_sec",
            "dt_sec",
            "phase",
            "trial_id",
            "tested_sensor",
            "touch_location",
            "touch_position",
            "touch_pos_x",
            "touch_pos_y",
            "touch_type",
            "touch_contact_level",
            "label_is_touching",
        ]
        trial_sensor_map: Dict[int, str] = {
            tr.trial_id: tr.sensor_name for tr in self.trials
        }
        for sid in temp_sids:
            sl = slug_map[sid]
            headers.extend(
                [
                    f"{sl}_c",
                    f"{sl}_delta_base",
                    f"{sl}_zscore_base",
                    f"{sl}_ema",
                    f"{sl}_diff_1",
                    f"{sl}_roll5_mean",
                    f"{sl}_roll5_std",
                    f"{sl}_roll10_slope_c_min",
                    f"{sl}_lag5s_delta",
                    f"{sl}_lag15s_delta",
                ]
            )
        if cpu_sids:
            headers.extend(
                [
                    "cpu_load_pct",
                    "cpu_load_delta_base",
                    "cpu_load_roll5_mean",
                    "cpu_load_roll10_mean",
                ]
            )
        headers.extend(
            [
                "all_temps_delta_mean",
                "all_temps_abs_delta_max",
                "all_temps_spread_c",
                "active_temp_sensors",
            ]
        )

        numeric_cols = headers[14:]
        rows: List[List[Any]] = []
        for i, snap in enumerate(ordered):
            rel = rel_secs[i]
            dt = (rel - rel_secs[i - 1]) if i > 0 else 0.0
            phase = str(snap["phase"])
            is_touch = 1 if phase == "touching" else 0
            tid = int(snap["trial_id"])
            tested_sensor = trial_sensor_map.get(tid, "no_touch") if is_touch else "no_touch"
            loc = str(snap["location"]) if snap["location"] else ("no_touch" if is_touch == 0 else "unknown")
            tpos = str(snap["touch_position"]) if snap["touch_position"] else ("no_touch" if is_touch == 0 else "Center")
            px, py = position_xy_for(tpos) if is_touch else (0.0, 0.0)
            ttype = str(snap["touch_type"]) if snap["touch_type"] else ("no_touch" if is_touch == 0 else "All Hand")
            clevel = contact_level_for(ttype) if is_touch else 0

            row: List[Any] = [
                i,
                datetime.fromtimestamp(snap["timestamp"]).isoformat(timespec="milliseconds"),
                round(rel, 3),
                round(dt, 3),
                phase,
                tid,
                tested_sensor,
                loc,
                tpos,
                px,
                py,
                ttype,
                clevel,
                is_touch,
            ]
            feats = self._compute_step_features(ctx, i)
            for col in numeric_cols:
                val = feats.get(col, 0.0)
                row.append(int(val) if col == "active_temp_sensors" else val)
            rows.append(row)

        return headers, rows, slug_map

    def export_excel(self, filepath: str) -> None:
        """Export a formatted multi-sheet Excel workbook ready for AI/ML training."""
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter

        wb = Workbook()
        thin_side = Side(style="thin", color="CBD5E1")
        cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

        hdr_fill = PatternFill("solid", fgColor="1E293B")
        hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
        zebra_fill = PatternFill("solid", fgColor="F8FAFC")
        touch_fill = PatternFill("solid", fgColor="FEF3C7")
        touch_font = Font(name="Calibri", size=10, bold=True, color="92400E")
        idle_label_fill = PatternFill("solid", fgColor="DCFCE7")
        idle_label_font = Font(name="Calibri", size=10, bold=True, color="166534")
        body_font = Font(name="Calibri", size=10, color="0F172A")

        # --- Sheet 1: ML_Dataset ---
        ws_ml = wb.active
        ws_ml.title = "ML_Dataset"
        headers, rows, slug_map = self.build_ml_dataset()

        if headers:
            ws_ml.append(headers)
            for col_idx in range(1, len(headers) + 1):
                c = ws_ml.cell(row=1, column=col_idx)
                c.fill = hdr_fill
                c.font = hdr_font
                c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                c.border = cell_border
            ws_ml.row_dimensions[1].height = 28

            label_col_idx = headers.index("label_is_touching") + 1
            for r_idx, row_vals in enumerate(rows, start=2):
                ws_ml.append(row_vals)
                is_touch = row_vals[label_col_idx - 1] == 1
                for col_idx in range(1, len(headers) + 1):
                    cell = ws_ml.cell(row=r_idx, column=col_idx)
                    cell.font = body_font
                    cell.border = cell_border
                    if col_idx == label_col_idx:
                        cell.fill = touch_fill if is_touch else idle_label_fill
                        cell.font = touch_font if is_touch else idle_label_font
                        cell.alignment = Alignment(horizontal="center")
                    elif is_touch:
                        cell.fill = touch_fill
                    elif r_idx % 2 == 1:
                        cell.fill = zebra_fill

                    hname = headers[col_idx - 1]
                    if hname in ("sample_idx", "trial_id", "touch_contact_level", "label_is_touching", "active_temp_sensors"):
                        cell.number_format = "0"
                    elif hname in ("elapsed_sec", "dt_sec") or hname.endswith("_std") or "slope" in hname or "zscore" in hname:
                        cell.number_format = "0.000"
                    elif isinstance(cell.value, float):
                        cell.number_format = "0.00"

            ws_ml.freeze_panes = "O2"
            last_col = get_column_letter(len(headers))
            ws_ml.auto_filter.ref = f"A1:{last_col}{len(rows) + 1}"

            for col_idx, hname in enumerate(headers, start=1):
                width = max(len(hname) + 3, 13)
                if hname == "timestamp_iso":
                    width = 24
                elif hname in ("touch_location", "tested_sensor"):
                    width = 22
                elif hname in ("touch_type", "touch_position"):
                    width = 15
                ws_ml.column_dimensions[get_column_letter(col_idx)].width = min(width, 28)

        # --- Sheet 2: Touch_Trials ---
        ws_tr = wb.create_sheet("Touch_Trials")
        tr_headers = [
            "trial_id",
            "start_time",
            "touch_location",
            "touch_position",
            "touch_pos_x",
            "touch_pos_y",
            "touch_type",
            "touch_contact_level",
            "duration_sec",
            "tested_sensor",
            "baseline_mean_c",
            "touch_mean_c",
            "delta_mean_c",
            "delta_peak_c",
            "cpu_delta_pct",
            "most_responsive_sensor",
            "most_responsive_delta_c",
            "verdict",
            "verdict_detail",
        ]
        ws_tr.append(tr_headers)
        for col_idx in range(1, len(tr_headers) + 1):
            c = ws_tr.cell(row=1, column=col_idx)
            c.fill = hdr_fill
            c.font = hdr_font
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = cell_border
        ws_tr.row_dimensions[1].height = 24

        for r_idx, tr in enumerate(self.trials, start=2):
            verdict, detail = self.evaluate_trial(tr)
            all_eval = self.evaluate_trial_all_sensors(tr)
            best_name = all_eval[0][1] if all_eval else tr.sensor_name
            best_delta = round(all_eval[0][2], 3) if all_eval else (round(tr.delta_mean, 3) if tr.delta_mean is not None else None)
            px, py = tr.pos_xy
            ws_tr.append(
                [
                    tr.trial_id,
                    tr.start_wall,
                    tr.location,
                    tr.touch_position,
                    px,
                    py,
                    tr.touch_type,
                    tr.contact_level,
                    round(tr.duration_sec, 2),
                    tr.sensor_name,
                    round(tr.baseline_mean, 3) if tr.baseline_mean is not None else None,
                    round(tr.touch_mean, 3) if tr.touch_mean is not None else None,
                    round(tr.delta_mean, 3) if tr.delta_mean is not None else None,
                    round(tr.delta_peak, 3) if tr.delta_peak is not None else None,
                    round(tr.cpu_delta, 2) if tr.cpu_delta is not None else None,
                    best_name,
                    best_delta,
                    verdict,
                    detail,
                ]
            )
            for col_idx in range(1, len(tr_headers) + 1):
                c = ws_tr.cell(row=r_idx, column=col_idx)
                c.font = body_font
                c.border = cell_border
                if r_idx % 2 == 1:
                    c.fill = zebra_fill

        ws_tr.freeze_panes = "A2"
        for col_idx, hname in enumerate(tr_headers, start=1):
            ws_tr.column_dimensions[get_column_letter(col_idx)].width = max(len(hname) + 4, 15)
        ws_tr.column_dimensions[get_column_letter(len(tr_headers))].width = 44

        # --- Sheet 3: All_Tests_By_Sensor ---
        ws_all = wb.create_sheet("All_Tests_By_Sensor")
        all_headers = [
            "trial_id",
            "start_time",
            "touch_location",
            "touch_position",
            "touch_type",
            "touch_contact_level",
            "duration_sec",
            "selected_test_sensor",
            "sensor_id",
            "sensor_name",
            "baseline_mean_c",
            "touch_mean_c",
            "delta_mean_c",
            "p_value",
            "verdict",
        ]
        ws_all.append(all_headers)
        for col_idx in range(1, len(all_headers) + 1):
            c = ws_all.cell(row=1, column=col_idx)
            c.fill = hdr_fill
            c.font = hdr_font
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = cell_border
        ws_all.row_dimensions[1].height = 24

        all_row = 2
        for tr in self.trials:
            evals = self.evaluate_trial_all_sensors(tr)
            for sid, sname, dmean, pval, sverdict in evals:
                b_vals = self.baseline_samples.get(sid, [])
                t_vals = tr.per_sensor_samples.get(sid, [])
                b_mean = round(statistics.fmean(b_vals), 3) if b_vals else None
                t_mean = round(statistics.fmean(t_vals), 3) if t_vals else None
                ws_all.append(
                    [
                        tr.trial_id,
                        tr.start_wall,
                        tr.location,
                        tr.touch_position,
                        tr.touch_type,
                        tr.contact_level,
                        round(tr.duration_sec, 2),
                        tr.sensor_name,
                        sid,
                        sname,
                        b_mean,
                        t_mean,
                        round(dmean, 3),
                        round(pval, 5) if pval is not None else None,
                        sverdict,
                    ]
                )
                for col_idx in range(1, len(all_headers) + 1):
                    c = ws_all.cell(row=all_row, column=col_idx)
                    c.font = body_font
                    c.border = cell_border
                    if sid == tr.sensor_id:
                        c.fill = touch_fill
                    elif all_row % 2 == 1:
                        c.fill = zebra_fill
                all_row += 1

        ws_all.freeze_panes = "A2"
        if all_row > 2:
            ws_all.auto_filter.ref = f"A1:{get_column_letter(len(all_headers))}{all_row - 1}"
        for col_idx, hname in enumerate(all_headers, start=1):
            ws_all.column_dimensions[get_column_letter(col_idx)].width = max(len(hname) + 4, 15)

        # --- Sheet 4: Sensor_&_Feature_Guide ---
        ws_guide = wb.create_sheet("Sensor_&_Feature_Guide")
        g_headers = [
            "sensor_id",
            "ml_column_prefix",
            "sensor_name",
            "source",
            "baseline_mean_c",
            "baseline_std_c",
            "session_min_c",
            "session_max_c",
            "session_mean_c",
            "session_std_c",
            "is_static",
        ]
        ws_guide.append(g_headers)
        for col_idx in range(1, len(g_headers) + 1):
            c = ws_guide.cell(row=1, column=col_idx)
            c.fill = hdr_fill
            c.font = hdr_font
            c.border = cell_border

        row_ptr = 2
        for sid, meta in self.sensor_meta.items():
            if meta.kind != "temperature":
                continue
            st = self.get_sensor_stats(sid)
            if st is None:
                continue
            is_static = "YES (exclude from AI)" if (st.count >= 15 and (st.maximum - st.minimum) < 1e-6) else "NO"
            ws_guide.append(
                [
                    sid,
                    slug_map.get(sid, ""),
                    st.name,
                    st.source,
                    round(st.baseline_mean, 3) if st.baseline_mean is not None else None,
                    round(st.baseline_std, 4) if st.baseline_std is not None else None,
                    round(st.minimum, 3),
                    round(st.maximum, 3),
                    round(st.mean, 3),
                    round(st.std_dev, 4),
                    is_static,
                ]
            )
            for col_idx in range(1, len(g_headers) + 1):
                c = ws_guide.cell(row=row_ptr, column=col_idx)
                c.font = body_font
                c.border = cell_border
            row_ptr += 1

        row_ptr += 1
        tips = [
            ("AI / ML Training Guide", ""),
            ("Binary Target (y)", "label_is_touching (1 = touching, 0 = not touching)"),
            ("Multi-Class / Contact Targets", "touch_type (1 Finger / 2 Fingers / 3 Fingers / All Hand / no_touch) and touch_contact_level (0..4)"),
            ("Spatial Position Targets", "touch_position (Center, Top Left, Top Right, Bottom Left, Bottom Right, ...) + continuous (touch_pos_x, touch_pos_y) in [-1, 1]"),
            ("Metadata / Do NOT use as X", "sample_idx, timestamp_iso, elapsed_sec, phase, trial_id, tested_sensor, touch_location, touch_position, touch_pos_x, touch_pos_y, touch_type, touch_contact_level (leakage if fed to model!)"),
            ("Recommended Train/Test Split", "Use GroupKFold or split by time/trial_id (avoid random row split so adjacent seconds don't leak)"),
            ("Best Engineered Features", "*_delta_base, *_zscore_base, *_ema, *_roll10_slope_c_min, *_lag5s_delta, *_lag15s_delta, all_temps_delta_mean, cpu_load_*"),
            ("Static Sensors", "Drop any sensor marked is_static = YES (e.g. Thermal Zone \\_TZ.TZ00 if constant 27.85°C)"),
        ]
        for k, v in tips:
            ws_guide.cell(row=row_ptr, column=1, value=k).font = Font(name="Calibri", size=10, bold=True)
            ws_guide.cell(row=row_ptr, column=2, value=v).font = body_font
            row_ptr += 1

        for col_idx in range(1, len(g_headers) + 1):
            ws_guide.column_dimensions[get_column_letter(col_idx)].width = 22
        ws_guide.column_dimensions["A"].width = 28
        ws_guide.column_dimensions["B"].width = 34

        wb.save(filepath)
