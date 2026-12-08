"""Multi-backend Windows temperature and CPU load sensor reader.

Supports:
1. Windows PDH Performance Counters (no Admin required, language-independent via
   PdhAddEnglishCounterW):
   - \\Thermal Zone Information(*)\\High Precision Temperature
   - \\Thermal Zone Information(*)\\Temperature
   - \\Processor Information(_Total)\\% Processor Time
2. LibreHardwareMonitor / OpenHardwareMonitor (if running):
   - HTTP JSON endpoint (http://localhost:8085/data.json)
   - WMI namespaces (root\\LibreHardwareMonitor, root\\OpenHardwareMonitor)
3. Windows ACPI WMI (root\\wmi -> MSAcpi_ThermalZoneTemperature, requires Admin)
4. NVIDIA GPU via nvidia-smi (if installed)
5. Optional simulated mode (--demo) for UI testing when no sensors are accessible.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import math
import struct
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class SensorReading:
    """Single sensor sample."""

    sensor_id: str
    name: str
    source: str
    value: float
    unit: str = "°C"
    kind: str = "temperature"  # "temperature" or "cpu_load"


class _PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
    _fields_ = [
        ("szName", wt.LPWSTR),
        ("CStatus", wt.DWORD),
        ("doubleValue", ctypes.c_double),
    ]


class PdhSensorReader:
    """Reads Windows thermal zones and CPU usage via PDH English counters."""

    PDH_FMT_DOUBLE = 0x00000200
    PDH_MORE_DATA = 0x800007D2

    def __init__(self) -> None:
        self.pdh = ctypes.windll.pdh
        self.query = ctypes.c_void_p()
        self.available = False
        self.hp_counter = ctypes.c_void_p()
        self.std_counter = ctypes.c_void_p()
        self.cpu_counter = ctypes.c_void_p()
        self._has_hp = False
        self._has_std = False
        self._has_cpu = False
        self._init_query()

    def _init_query(self) -> None:
        res = self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query))
        if res != 0:
            return

        res_hp = self.pdh.PdhAddEnglishCounterW(
            self.query,
            r"\Thermal Zone Information(*)\High Precision Temperature",
            0,
            ctypes.byref(self.hp_counter),
        )
        if res_hp == 0:
            self._has_hp = True

        res_std = self.pdh.PdhAddEnglishCounterW(
            self.query,
            r"\Thermal Zone Information(*)\Temperature",
            0,
            ctypes.byref(self.std_counter),
        )
        if res_std == 0:
            self._has_std = True

        res_cpu = self.pdh.PdhAddEnglishCounterW(
            self.query,
            r"\Processor Information(_Total)\% Processor Time",
            0,
            ctypes.byref(self.cpu_counter),
        )
        if res_cpu == 0:
            self._has_cpu = True

        if self._has_hp or self._has_std or self._has_cpu:
            # Prime query (rate counters like CPU% need two collections)
            self.pdh.PdhCollectQueryData(self.query)
            self.available = True

    def _read_array(self, counter: ctypes.c_void_p) -> List[tuple[str, float]]:
        buf_size = wt.DWORD(0)
        count = wt.DWORD(0)
        res = self.pdh.PdhGetFormattedCounterArrayW(
            counter,
            self.PDH_FMT_DOUBLE,
            ctypes.byref(buf_size),
            ctypes.byref(count),
            None,
        )
        if (res & 0xFFFFFFFF) != self.PDH_MORE_DATA or buf_size.value == 0:
            return []

        buf = (ctypes.c_byte * buf_size.value)()
        res = self.pdh.PdhGetFormattedCounterArrayW(
            counter,
            self.PDH_FMT_DOUBLE,
            ctypes.byref(buf_size),
            ctypes.byref(count),
            ctypes.cast(buf, ctypes.POINTER(_PDH_FMT_COUNTERVALUE_ITEM_W)),
        )
        if res != 0:
            return []

        items = ctypes.cast(buf, ctypes.POINTER(_PDH_FMT_COUNTERVALUE_ITEM_W))
        out: List[tuple[str, float]] = []
        for i in range(count.value):
            item = items[i]
            if item.CStatus == 0 and item.szName:
                out.append((item.szName, float(item.doubleValue)))
        return out

    def read(self) -> List[SensorReading]:
        if not self.available:
            return []

        if self.pdh.PdhCollectQueryData(self.query) != 0:
            return []

        readings: List[SensorReading] = []
        seen_zones: set[str] = set()

        if self._has_hp:
            for name, raw_val in self._read_array(self.hp_counter):
                # Tenths of Kelvin -> Celsius
                celsius = (raw_val / 10.0) - 273.15
                if -20.0 <= celsius <= 130.0:
                    seen_zones.add(name)
                    readings.append(
                        SensorReading(
                            sensor_id=f"pdh:{name}",
                            name=f"Thermal Zone {name}",
                            source="Windows PDH (High Precision)",
                            value=round(celsius, 2),
                        )
                    )

        if self._has_std:
            for name, raw_val in self._read_array(self.std_counter):
                if name in seen_zones:
                    continue
                celsius = raw_val - 273.15
                if -20.0 <= celsius <= 130.0:
                    readings.append(
                        SensorReading(
                            sensor_id=f"pdh:{name}",
                            name=f"Thermal Zone {name}",
                            source="Windows PDH",
                            value=round(celsius, 2),
                        )
                    )

        if self._has_cpu:
            for name, raw_val in self._read_array(self.cpu_counter):
                if name == "_Total":
                    readings.append(
                        SensorReading(
                            sensor_id="pdh:cpu_total",
                            name="CPU Load",
                            source="Windows PDH",
                            value=round(max(0.0, min(100.0, raw_val)), 1),
                            unit="%",
                            kind="cpu_load",
                        )
                    )

        return readings

    def close(self) -> None:
        if self.query:
            self.pdh.PdhCloseQuery(self.query)
            self.query = ctypes.c_void_p()
            self.available = False


class HardwareMonitorReader:
    """Reads LibreHardwareMonitor / OpenHardwareMonitor via HTTP JSON or WMI."""

    def __init__(self) -> None:
        self._wmi_services: List[tuple[str, object]] = []
        self._http_url = "http://localhost:8085/data.json"
        self._http_fail_until = 0.0
        self._init_wmi()

    def _init_wmi(self) -> None:
        try:
            import win32com.client  # type: ignore
        except Exception:
            return

        for label, ns in [
            ("LibreHardwareMonitor", r"winmgmts:\\.\root\LibreHardwareMonitor"),
            ("OpenHardwareMonitor", r"winmgmts:\\.\root\OpenHardwareMonitor"),
        ]:
            try:
                svc = win32com.client.GetObject(ns)
                # Touch once to confirm namespace exists
                _ = list(svc.ExecQuery("SELECT Name FROM Sensor WHERE SensorType='Temperature'"))
                self._wmi_services.append((label, svc))
            except Exception:
                pass

    def _read_http(self) -> List[SensorReading]:
        now = time.monotonic()
        if now < self._http_fail_until:
            return []

        try:
            with urllib.request.urlopen(self._http_url, timeout=0.35) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            # Back off 10s before probing localhost:8085 again
            self._http_fail_until = now + 10.0
            return []

        readings: List[SensorReading] = []

        def walk(node: dict, path: List[str]) -> None:
            text = str(node.get("Text", ""))
            node_type = str(node.get("Type", ""))
            val_str = str(node.get("Value", ""))
            sensor_id = str(node.get("SensorId", ""))

            if node_type == "Temperature" and val_str:
                cleaned = val_str.replace("°C", "").replace(",", ".").strip()
                try:
                    val = float(cleaned)
                    if -20.0 <= val <= 130.0:
                        parent_hw = path[-2] if len(path) >= 2 else "System"
                        label = f"{parent_hw} - {text}" if parent_hw else text
                        readings.append(
                            SensorReading(
                                sensor_id=f"lhm_http:{sensor_id or label}",
                                name=label,
                                source="HardwareMonitor HTTP",
                                value=round(val, 2),
                            )
                        )
                except ValueError:
                    pass

            for child in node.get("Children", []) or []:
                walk(child, path + ([text] if text else []))

        walk(data, [])
        return readings

    def _read_wmi(self) -> List[SensorReading]:
        readings: List[SensorReading] = []
        for label, svc in self._wmi_services:
            try:
                rows = svc.ExecQuery(
                    "SELECT Identifier, Name, Parent, Value FROM Sensor WHERE SensorType='Temperature'"
                )
                for row in rows:
                    val = getattr(row, "Value", None)
                    if val is None:
                        continue
                    fval = float(val)
                    if -20.0 <= fval <= 130.0:
                        ident = str(getattr(row, "Identifier", row.Name))
                        readings.append(
                            SensorReading(
                                sensor_id=f"{label.lower()}:{ident}",
                                name=str(row.Name),
                                source=label,
                                value=round(fval, 2),
                            )
                        )
            except Exception:
                pass
        return readings

    def read(self) -> List[SensorReading]:
        wmi_readings = self._read_wmi()
        if wmi_readings:
            return wmi_readings
        return self._read_http()


class WmiAcpiReader:
    """Reads MSAcpi_ThermalZoneTemperature when elevated/available."""

    def __init__(self) -> None:
        self._svc = None
        try:
            import win32com.client  # type: ignore

            svc = win32com.client.GetObject(r"winmgmts:\\.\root\wmi")
            _ = list(svc.InstancesOf("MSAcpi_ThermalZoneTemperature"))
            self._svc = svc
        except Exception:
            self._svc = None

    def read(self) -> List[SensorReading]:
        if self._svc is None:
            return []
        readings: List[SensorReading] = []
        try:
            for item in self._svc.InstancesOf("MSAcpi_ThermalZoneTemperature"):
                raw = getattr(item, "CurrentTemperature", None)
                inst = str(getattr(item, "InstanceName", "ACPI"))
                if raw is None:
                    continue
                celsius = (float(raw) / 10.0) - 273.15
                if -20.0 <= celsius <= 130.0:
                    short_name = inst.split("\\")[-1].replace("_0", "")
                    readings.append(
                        SensorReading(
                            sensor_id=f"acpi:{inst}",
                            name=f"ACPI {short_name}",
                            source="Windows ACPI WMI",
                            value=round(celsius, 2),
                        )
                    )
        except Exception:
            pass
        return readings


class NvidiaSmiReader:
    """Optional NVIDIA GPU temperature reader via nvidia-smi."""

    def __init__(self) -> None:
        self.available = True
        self._checked = False

    def read(self) -> List[SensorReading]:
        if not self.available:
            return []
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                creationflags=flags,
            )
            self._checked = True
            if proc.returncode != 0:
                self.available = False
                return []
            readings: List[SensorReading] = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    idx, name, temp = parts[0], parts[1], float(parts[2])
                    readings.append(
                        SensorReading(
                            sensor_id=f"nvidia:{idx}",
                            name=f"GPU {name}",
                            source="nvidia-smi",
                            value=round(temp, 2),
                        )
                    )
            return readings
        except FileNotFoundError:
            self.available = False
            return []
        except Exception:
            if not self._checked:
                self.available = False
            return []


class StorageTemperatureReader:
    """Reads NVMe/SSD temperature sensors via Windows Storage API without Admin."""

    IOCTL_STORAGE_QUERY_PROPERTY = 0x002D1400
    STORAGE_DEVICE_TEMPERATURE_PROPERTY = 52
    PROPERTY_STANDARD_QUERY = 0
    FILE_SHARE_READ_WRITE = 0x00000003
    OPEN_EXISTING = 3
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    class _STORAGE_PROPERTY_QUERY(ctypes.Structure):
        _fields_ = [
            ("PropertyId", wt.DWORD),
            ("QueryType", wt.DWORD),
            ("AdditionalParameters", wt.BYTE * 1),
        ]

    def __init__(self, max_drives: int = 4) -> None:
        self._k32 = ctypes.windll.kernel32
        self._k32.CreateFileW.restype = wt.HANDLE
        self._k32.CloseHandle.argtypes = [wt.HANDLE]
        self._k32.DeviceIoControl.argtypes = [
            wt.HANDLE,
            wt.DWORD,
            ctypes.c_void_p,
            wt.DWORD,
            ctypes.c_void_p,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
            ctypes.c_void_p,
        ]
        self._max_drives = max_drives
        self._active_drives: Optional[List[int]] = None

    def _query_drive(self, drive_idx: int) -> List[SensorReading]:
        path = rf"\\.\PhysicalDrive{drive_idx}"
        handle = self._k32.CreateFileW(
            path,
            0,
            self.FILE_SHARE_READ_WRITE,
            None,
            self.OPEN_EXISTING,
            0,
            None,
        )
        if handle is None or handle == self.INVALID_HANDLE_VALUE:
            return []

        try:
            query = self._STORAGE_PROPERTY_QUERY(
                self.STORAGE_DEVICE_TEMPERATURE_PROPERTY,
                self.PROPERTY_STANDARD_QUERY,
                (wt.BYTE * 1)(0),
            )
            buf = (ctypes.c_ubyte * 512)()
            returned = wt.DWORD(0)
            ok = self._k32.DeviceIoControl(
                handle,
                self.IOCTL_STORAGE_QUERY_PROPERTY,
                ctypes.byref(query),
                ctypes.sizeof(query),
                buf,
                512,
                ctypes.byref(returned),
                None,
            )
            if not ok or returned.value < 24:
                return []

            raw = bytes(buf[: returned.value])
            _ver, _sz, _crit, _warn, info_count = struct.unpack_from("<IIhhH", raw, 0)
            readings: List[SensorReading] = []
            for i in range(info_count):
                off = 24 + i * 16
                if off + 16 > len(raw):
                    break
                idx, temp_c, _over, _under = struct.unpack_from("<HhHH", raw, off)
                if -20 <= temp_c <= 130:
                    label = (
                        f"NVMe Drive {drive_idx} Composite"
                        if idx == 0
                        else f"NVMe Drive {drive_idx} Sensor {idx}"
                    )
                    readings.append(
                        SensorReading(
                            sensor_id=f"nvme:{drive_idx}:{idx}",
                            name=label,
                            source="Windows NVMe Storage",
                            value=float(temp_c),
                        )
                    )
            return readings
        finally:
            self._k32.CloseHandle(handle)

    def read(self) -> List[SensorReading]:
        if self._active_drives is None:
            found: List[int] = []
            readings: List[SensorReading] = []
            for d in range(self._max_drives):
                r = self._query_drive(d)
                if r:
                    found.append(d)
                    readings.extend(r)
            self._active_drives = found
            return readings

        out: List[SensorReading] = []
        for d in self._active_drives:
            out.extend(self._query_drive(d))
        return out


class DemoSensorReader:
    """Simulated laptop thermal sensors for UI/statistical testing."""

    def __init__(self) -> None:
        self._t0 = time.monotonic()
        self.touch_active = False

    def read(self) -> List[SensorReading]:
        dt = time.monotonic() - self._t0
        touch_boost = 0.65 if self.touch_active else 0.0
        chassis = 31.2 + 0.12 * math.sin(dt / 7.0) + touch_boost
        cpu_pkg = 42.5 + 1.1 * math.sin(dt / 3.5) + (0.4 if self.touch_active else 0.0)
        cpu_load = 12.0 + 6.0 * abs(math.sin(dt / 4.0))
        return [
            SensorReading("demo:chassis", "Demo Chassis / Palm Rest", "Simulated", round(chassis, 2)),
            SensorReading("demo:cpu", "Demo CPU Package", "Simulated", round(cpu_pkg, 2)),
            SensorReading("demo:cpu_load", "CPU Load", "Simulated", round(cpu_load, 1), unit="%", kind="cpu_load"),
        ]


class SensorManager:
    """Combines all available hardware readers into unified snapshots."""

    def __init__(self, demo: bool = False) -> None:
        self.demo = demo
        self._demo_reader = DemoSensorReader() if demo else None
        self._pdh = None if demo else PdhSensorReader()
        self._hwm: Optional[HardwareMonitorReader] = None
        self._storage: Optional[StorageTemperatureReader] = None
        self._acpi: Optional[WmiAcpiReader] = None
        self._nvidia: Optional[NvidiaSmiReader] = None
        self._optional_initialized = demo

    def _ensure_optional_readers(self) -> None:
        if self._optional_initialized:
            return
        self._optional_initialized = True
        self._hwm = HardwareMonitorReader()
        self._storage = StorageTemperatureReader()
        self._acpi = WmiAcpiReader()
        self._nvidia = NvidiaSmiReader()

    def set_demo_touch(self, active: bool) -> None:
        if self._demo_reader is not None:
            self._demo_reader.touch_active = active

    def poll(self) -> Dict[str, SensorReading]:
        readings: List[SensorReading] = []
        if self._demo_reader is not None:
            readings.extend(self._demo_reader.read())
        else:
            self._ensure_optional_readers()
            if self._hwm is not None:
                readings.extend(self._hwm.read())
            if self._storage is not None:
                readings.extend(self._storage.read())
            if self._nvidia is not None:
                readings.extend(self._nvidia.read())
            if self._pdh is not None:
                readings.extend(self._pdh.read())
            if self._acpi is not None:
                # Add ACPI sensors only if not already duplicated by PDH
                pdh_names = {r.name.lower() for r in readings}
                for r in self._acpi.read():
                    if r.name.lower() not in pdh_names:
                        readings.append(r)

        return {r.sensor_id: r for r in readings}

    def close(self) -> None:
        if self._pdh is not None:
            self._pdh.close()
