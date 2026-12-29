from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
import SimpleITK as sitk

from .types import SeriesData


@dataclass
class SignalReferences:
    series_id: str
    seq_tag: str
    is_fat_suppressed_meta: bool
    is_fat_suppressed_detected: bool
    fat_median: float | None
    muscle_median: float | None
    muscle_iqr: float | None
    fluid_p95: float | None
    fat_muscle_ratio: float | None
    fat_muscle_contrast_iqr: float | None
    fat_source: str = "none"
    muscle_source: str = "none"
    n4_applied: bool = False
    notes: list[str] = field(default_factory=list)


def n4_bias_correct(
    img_ras: np.ndarray,
    zooms_ras: tuple[float, float, float],
    shrink_factor: int = 4,
) -> tuple[np.ndarray, bool]:
    """Быстрая N4ITK-коррекция неоднородности магнитного поля (Раздел 4.6, шаг 81)."""
    try:
        arr = np.maximum(img_ras.astype(np.float32), 0.0)
        if float(arr.max()) <= 0:
            return img_ras, False
        sitk_img = sitk.GetImageFromArray(np.transpose(arr, (2, 1, 0)))
        sitk_img.SetSpacing(tuple(float(z) for z in zooms_ras))
        mask = sitk.OtsuThreshold(sitk_img, 0, 1, 200)
        sf = [max(1, shrink_factor if s > 32 else 1) for s in sitk_img.GetSize()]
        img_small = sitk.Shrink(sitk_img, sf)
        mask_small = sitk.Shrink(mask, sf)
        corrector = sitk.N4BiasFieldCorrectionImageFilter()
        corrector.SetMaximumNumberOfIterations([30, 20, 15])
        corrector.Execute(img_small, mask_small)
        log_bias = corrector.GetLogBiasFieldAsImage(sitk_img)
        corrected = sitk_img / sitk.Exp(log_bias)
        out = np.transpose(sitk.GetArrayFromImage(corrected), (2, 1, 0)).astype(np.float32)
        if not np.all(np.isfinite(out)):
            return img_ras, False
        return out, True
    except Exception:
        return img_ras, False


def estimate_signal_references(
    series: SeriesData,
    min_fat_muscle_contrast: float = 2.2,
    img_override: np.ndarray | None = None,
    n4_applied: bool = False,
) -> SignalReferences:
    """Оценка внутренних референсов сигнала (интактная мышца, подкожный жир) по спецификации (Раздел 1.5)."""
    img = img_override if img_override is not None else series.image_ras
    msk = series.mask_ras
    notes: list[str] = []

    # 1. Референс мышцы: дельтовидная (7), резерв — большая грудная (12) / бицепс (8) / трицепс (15)
    muscle_med: float | None = None
    muscle_iqr: float | None = None
    muscle_source = "none"
    for cand_lbl, cand_name in [(7, "deltoid_7"), (12, "pec_major_12"), (8, "biceps_8"), (15, "triceps_15")]:
        m = msk == cand_lbl
        if m.sum() >= 200:
            er = binary_erosion(m, iterations=1)
            use = er if er.sum() >= 100 else m
            vals = img[use]
            vals = vals[vals > 0]
            if len(vals) >= 80:
                muscle_med = float(np.median(vals))
                muscle_iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
                muscle_source = cand_name
                break
    if muscle_med is None:
        notes.append("no_muscle_reference_mask")

    # 2. Референс жира: подкожно-жировая клетчатка снаружи от дельтовидной мышцы (или верхние перцентили)
    fat_med: float | None = None
    fat_source = "none"
    pos = img > 0
    if pos.any():
        p10 = float(np.percentile(img[pos], 10))
        fg = img > p10
        subcut_shell = binary_dilation(msk == 7, iterations=6) & (~binary_dilation(msk == 7, iterations=1)) & (msk == 0) & fg
        vals_f = img[subcut_shell] if subcut_shell.sum() >= 200 else np.array([], dtype=np.float32)
        if len(vals_f) >= 200:
            fat_source = "subcut_near_deltoid"
        else:
            bg_fg = (msk == 0) & fg
            vals_f = img[bg_fg]
            fat_source = "foreground_bg_top"
        if len(vals_f) >= 100:
            p85 = float(np.percentile(vals_f, 85))
            top = vals_f[vals_f >= p85]
            if len(top) >= 30:
                fat_med = float(np.median(top))
            else:
                fat_med = float(np.percentile(vals_f, 90))
    else:
        notes.append("no_foreground_for_fat_ref")

    # 3. Референс жидкости (на жидкостно-чувствительных сериях)
    fluid_p95: float | None = None
    if muscle_med is not None and muscle_med > 0:
        near_joint = binary_dilation((msk == 16) | (msk == 17), iterations=4) & (msk == 0)
        if near_joint.any():
            jv = img[near_joint]
            jv = jv[jv > 0]
            if len(jv) >= 50:
                fluid_p95 = float(np.percentile(jv, 95))

    # 4. Детектор жироподавления (метаданные + эмпирический контраст жир/мышца)
    fat_muscle_ratio: float | None = None
    fat_muscle_contrast_iqr: float | None = None
    is_fs_signal = False
    if fat_med is not None and muscle_med is not None and muscle_med > 1e-3:
        fat_muscle_ratio = float(fat_med / muscle_med)
        if muscle_iqr is not None and muscle_iqr > 1e-3:
            fat_muscle_contrast_iqr = float((fat_med - muscle_med) / muscle_iqr)
        if fat_muscle_ratio < min_fat_muscle_contrast:
            is_fs_signal = True
            notes.append(f"low_fat_muscle_contrast:{fat_muscle_ratio:.2f}")
    else:
        is_fs_signal = series.is_fat_suppressed_meta

    is_fs_detected = bool(series.is_fat_suppressed_meta or is_fs_signal)
    return SignalReferences(
        series_id=series.series_id,
        seq_tag=series.seq_tag,
        is_fat_suppressed_meta=series.is_fat_suppressed_meta,
        is_fat_suppressed_detected=is_fs_detected,
        fat_median=fat_med,
        muscle_median=muscle_med,
        muscle_iqr=muscle_iqr,
        fluid_p95=fluid_p95,
        fat_muscle_ratio=fat_muscle_ratio,
        fat_muscle_contrast_iqr=fat_muscle_contrast_iqr,
        fat_source=fat_source,
        muscle_source=muscle_source,
        n4_applied=n4_applied,
        notes=notes,
    )


def log_relative_intensity(vals: np.ndarray, ref_median: float) -> np.ndarray:
    eps = max(1e-3, 1e-3 * float(ref_median))
    return np.log((np.maximum(vals, 0.0) + eps) / (max(float(ref_median), 0.0) + eps))
