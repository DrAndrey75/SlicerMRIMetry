from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
import numpy as np

from .version import __version__

QCStatus = Literal["PASS", "WARN", "FAIL"]


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    return str(obj)


@dataclass
class MeasurementResult:
    """Единый формат результата измерения по спецификации (Раздел 1.6).

    Инвариант: при qc == 'FAIL' значение value принудительно устанавливается в None (null),
    и никогда не равно 0.
    """
    param_id: str
    value: Any
    unit: str = ""
    uncertainty: dict[str, Any] = field(default_factory=dict)
    qc: QCStatus = "PASS"
    flags: list[str] = field(default_factory=list)
    series: list[str] = field(default_factory=list)
    version: str = __version__
    priority: str = "P0"
    method: str = ""
    labels_used: list[int] = field(default_factory=list)
    plane: str = ""
    caveat: str | None = None
    reference: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.qc not in ("PASS", "WARN", "FAIL"):
            self.qc = "FAIL"
        if self.qc == "FAIL":
            self.value = None
        if isinstance(self.value, (np.floating, float)):
            if np.isnan(self.value) or np.isinf(self.value):
                self.value = None
                self.qc = "FAIL"
                if "nan_or_inf" not in self.flags:
                    self.flags.append("nan_or_inf")
            else:
                self.value = round(float(self.value), 3)
        elif isinstance(self.value, (np.integer,)):
            self.value = int(self.value)

    @property
    def qc_status(self) -> QCStatus:
        return self.qc

    @property
    def qc_reasons(self) -> list[str]:
        return self.flags

    @property
    def series_used(self) -> list[str]:
        return self.series

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe({
            "param_id": self.param_id,
            "value": self.value,
            "unit": self.unit,
            "uncertainty": self.uncertainty,
            "qc": self.qc,
            "flags": list(self.flags),
            "series": list(self.series),
            "version": self.version,
            "priority": self.priority,
            "method": self.method,
            "labels_used": list(self.labels_used),
            "plane": self.plane,
            "caveat": self.caveat,
            "reference": self.reference,
            "extra": self.extra,
        })


def make_fail(
    param_id: str,
    unit: str,
    flags: list[str],
    series: list[str] | None = None,
    priority: str = "P0",
    method: str = "",
    labels_used: list[int] | None = None,
    plane: str = "",
    caveat: str | None = None,
    reference: str | None = None,
) -> MeasurementResult:
    return MeasurementResult(
        param_id=param_id,
        value=None,
        unit=unit,
        uncertainty={},
        qc="FAIL",
        flags=list(flags),
        series=list(series or []),
        priority=priority,
        method=method,
        labels_used=list(labels_used or []),
        plane=plane,
        caveat=caveat,
        reference=reference,
    )


@dataclass
class SeriesData:
    series_id: str
    visit_id: str
    seq_tag: str               # T1 | T1FS | PD | PDFS | T2 | T2FS | STIR | T2ME2D | OTHER
    plane_tag: str             # Sag | Cor | Ax
    filename_plane_tag: str
    image_ras: np.ndarray      # float32 RAS
    mask_ras: np.ndarray       # uint8 RAS (shoulder_master_v3)
    affine_ras: np.ndarray     # 4x4 RAS affine
    zooms_ras: tuple[float, float, float]
    through_plane_axis: int    # 0=Sag, 1=Cor, 2=Ax
    slice_thickness_mm: float
    inplane_spacing_mm: float
    is_fat_suppressed_meta: bool
    labels_present: list[int] = field(default_factory=list)
    transform_to_ref: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    icp_median_init_mm: float | None = None
    icp_median_final_mm: float | None = None
    icp_applied: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class VisitData:
    visit_id: str
    side: str                  # "R" | "L" | "unknown"
    series: dict[str, SeriesData] = field(default_factory=dict)
    ref_series_id: str | None = None
    has_task11_labels: bool = False
    notes: list[str] = field(default_factory=list)
