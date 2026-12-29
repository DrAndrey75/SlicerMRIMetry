from __future__ import annotations

from typing import Any
import nibabel as nib
import numpy as np

from ..coords import (
    ScapularCoordSystem,
    _normalize,
    build_scapular_cs,
    extract_glenoid_articular_face_iso,
    mask_world_points,
)
from ..fusion import select_series
from ..io import resample_mask_iso
from ..types import MeasurementResult, SeriesData, VisitData, make_fail


def _merge_qc(statuses: list[str]) -> str:
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def _slice_qc(series: SeriesData, cfg: dict[str, Any]) -> tuple[str, list[str]]:
    qcfg = cfg.get("qc", {})
    warn_mm = float(qcfg.get("max_slice_thickness_warn_mm", 4.5))
    fail_mm = float(qcfg.get("max_slice_thickness_fail_mm", 7.0))
    if series.slice_thickness_mm > fail_mm:
        return "FAIL", [f"excessive_slice_thickness_{series.slice_thickness_mm:.1f}mm"]
    if series.slice_thickness_mm > warn_mm:
        return "WARN", [f"thick_slices_{series.slice_thickness_mm:.1f}mm"]
    return "PASS", []


def _fit_line_huber_2d(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    if len(xs) < 2:
        return 0.0, float(ys.mean()) if len(ys) else 0.0
    slope, intercept = np.polyfit(xs, ys, 1)
    for _ in range(8):
        resid = ys - (slope * xs + intercept)
        mad = float(np.median(np.abs(resid))) + 1e-3
        thresh = max(0.8, 1.8 * mad)
        w = np.where(np.abs(resid) <= thresh, 1.0, thresh / np.abs(resid))
        if w.sum() < 1e-6:
            break
        slope, intercept = np.polyfit(xs, ys, 1, w=np.sqrt(w))
    return float(slope), float(intercept)


def _build_acromion_iso_mask(visit: VisitData) -> tuple[np.ndarray, np.ndarray, list[str], str, list[str]]:
    """Подготовить 1.0 мм изотропную маску акромиона (19) и ключицы (18).

    Приоритет выбора:
      1) тонкая / 3D-серия (макс. шаг <= 2.0 мм) с меткой 19;
      2) при наличии >= 2 толстосрезовых серий с меткой 19 — многоплоскостное
         взвешенное слияние в нативных координатах DICOM RAS (без ICP по головке/гленоиду,
         так как ICP по головке вносит плечевой поворот на акромионе);
      3) одиночная серия, ресемплированная к 1.0 мм.
    """
    from scipy.ndimage import map_coordinates

    cands = [s for s in visit.series.values() if 19 in s.labels_present]
    if not cands:
        raise ValueError("Нет серий с меткой 19 (acromion)")

    # 1. Предпочитаем тонкую / 3D-серию (<= 2.0 мм)
    thin = [s for s in cands if float(max(s.zooms_ras)) <= 2.0]
    if thin:
        thin.sort(key=lambda s: (float(max(s.zooms_ras)), 0 if s.plane_tag == "Sag" else 1))
        best = thin[0]
        iso_m, iso_a = resample_mask_iso(best.mask_ras, best.affine_ras, spacing_mm=1.0, pad_mm=4.0, keep_labels={18, 19})
        return iso_m, iso_a, [best.series_id], best.plane_tag, ["acromion_thin_or_3d_source"]

    # 2. Многоплоскостное слияние >= 2 серий на общей 1.0 мм RAS-сетке
    if len(cands) >= 2:
        pts_all = []
        for s in cands:
            idx = np.argwhere((s.mask_ras == 19) | (s.mask_ras == 18))
            if len(idx) > 0:
                pts_all.append(nib.affines.apply_affine(s.affine_ras, idx.astype(np.float64)))
        if pts_all:
            pts_cat = np.vstack(pts_all)
            mn = np.floor(pts_cat.min(axis=0)) - 4.0
            mx = np.ceil(pts_cat.max(axis=0)) + 4.0
            shape = tuple(int(round(mx[i] - mn[i])) + 1 for i in range(3))
            if all(4 <= d <= 220 for d in shape):
                iso_aff = np.eye(4, dtype=np.float64)
                iso_aff[:3, 3] = mn
                g = np.indices(shape, dtype=np.float64)
                world = np.stack([mn[0] + g[0], mn[1] + g[1], mn[2] + g[2]], axis=-1)
                acc19 = np.zeros(shape, dtype=np.float32)
                acc18 = np.zeros(shape, dtype=np.float32)
                w_sum = 0.0
                for s in cands:
                    w = 1.0 / max(1.0, float(max(s.zooms_ras)))
                    inv_a = np.linalg.inv(s.affine_ras)
                    vox = np.einsum("ij,abcj->abci", inv_a[:3, :3], world) + inv_a[:3, 3]
                    acc19 += w * map_coordinates(
                        (s.mask_ras == 19).astype(np.float32),
                        [vox[..., 0], vox[..., 1], vox[..., 2]],
                        order=1,
                        mode="constant",
                        cval=0.0,
                    )
                    if 18 in s.labels_present:
                        acc18 += w * map_coordinates(
                            (s.mask_ras == 18).astype(np.float32),
                            [vox[..., 0], vox[..., 1], vox[..., 2]],
                            order=1,
                            mode="constant",
                            cval=0.0,
                        )
                    w_sum += w
                out = np.zeros(shape, dtype=np.uint8)
                out[(acc18 / max(1e-6, w_sum)) >= 0.40] = 18
                out[(acc19 / max(1e-6, w_sum)) >= 0.50] = 19
                if int(np.sum(out == 19)) >= 30:
                    sids = [s.series_id for s in cands]
                    return out, iso_aff, sids, "MPR_fused", ["acromion_multiplane_fused_iso1mm"]

    # 3. Одиночная серия (приоритет Sag, затем наименьший шаг)
    cands.sort(key=lambda s: (0 if s.plane_tag == "Sag" else 1, float(max(s.zooms_ras))))
    best = cands[0]
    if max(best.zooms_ras) > 1.25:
        iso_m, iso_a = resample_mask_iso(best.mask_ras, best.affine_ras, spacing_mm=1.0, pad_mm=4.0, keep_labels={18, 19})
    else:
        iso_m, iso_a = best.mask_ras, best.affine_ras
    extra_f = [] if best.plane_tag == "Sag" else [f"non_sagittal_source_{best.plane_tag}"]
    return iso_m, iso_a, [best.series_id], best.plane_tag, extra_f


def _build_acromion_pca_frame(
    pts19: np.ndarray,
    cs_ref: ScapularCS | None,
    side: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Построить собственную систему координат акромиона:
    u_long (главная ось акромиона по PCA в горизонтальной плоскости, направлена кпереди +Y RAS),
    u_width (ось ширины, направлена латерально), e_sup (верхне-нижняя ось).
    """
    if cs_ref is not None and cs_ref.valid:
        e_sup = cs_ref.e_sup.copy()
        e_lat_ref = cs_ref.e_lat.copy()
    else:
        e_sup = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        e_lat_ref = np.array([1.0 if side != "L" else -1.0, 0.0, 0.0], dtype=np.float64)

    origin = pts19.mean(axis=0)
    d = pts19 - origin
    d_horiz = d - np.outer(d @ e_sup, e_sup)
    cov = (d_horiz.T @ d_horiz) / max(1, len(d_horiz))
    _, evecs = np.linalg.eigh(cov)
    u_long = evecs[:, -1]
    u_long = u_long - float(np.dot(u_long, e_sup)) * e_sup
    nrm = float(np.linalg.norm(u_long))
    if nrm < 1e-6:
        u_long = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        u_long = u_long / nrm
    # Ориентируем u_long кпереди по RAS +Y
    if u_long[1] < 0:
        u_long = -u_long

    u_width = np.cross(u_long, e_sup)
    u_width = u_width / max(1e-9, float(np.linalg.norm(u_width)))
    if float(np.dot(u_width, e_lat_ref)) < 0:
        u_width = -u_width

    return origin, u_long, u_width, e_sup


def _eval_bigliani_reformat_slice(
    m19_smooth: np.ndarray,
    inv_aff: np.ndarray,
    origin: np.ndarray,
    u_long: np.ndarray,
    u_width: np.ndarray,
    e_sup: np.ndarray,
    w0: float,
    l_grid: np.ndarray,
    s_grid: np.ndarray,
    LL: np.ndarray,
    SS: np.ndarray,
) -> dict[str, Any] | None:
    """Анализ нижней поверхности акромиона на одном косо-сагиттальном MPR-срезе вдоль u_long."""
    from scipy.ndimage import map_coordinates

    world = (
        origin[None, None, :]
        + w0 * u_width[None, None, :]
        + LL[:, :, None] * u_long[None, None, :]
        + SS[:, :, None] * e_sup[None, None, :]
    )
    vox = np.einsum("ij,abj->abi", inv_aff[:3, :3], world) + inv_aff[:3, 3]
    sl = map_coordinates(m19_smooth, [vox[..., 0], vox[..., 1], vox[..., 2]], order=1, mode="constant", cval=0.0) >= 0.5

    ly, lz = [], []
    for i in range(sl.shape[0]):
        tr = np.where(sl[i])[0]
        if len(tr) >= 2:
            ly.append(float(l_grid[i]))
            lz.append(float(s_grid[tr[0]]))
    if len(ly) < 10:
        return None

    yc = np.asarray(ly, dtype=np.float64)
    zc = np.asarray(lz, dtype=np.float64)
    # Подрезаем 8% на концах для защиты от краевого PVE и границы A_spine_transition
    kt = max(1, int(round(len(yc) * 0.08)))
    if len(yc) - 2 * kt >= 8:
        yc = yc[kt:-kt]
        zc = zc[kt:-kt]
    if yc[-1] - yc[0] < 8.0:
        return None

    k5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
    zs = np.convolve(np.pad(zc, 2, mode="edge"), k5, mode="valid")

    A_P = np.array([yc[0], zs[0]], dtype=np.float64)
    A_A = np.array([yc[-1], zs[-1]], dtype=np.float64)
    seg = np.hypot(np.diff(yc), np.diff(zs))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < 8.0:
        return None
    mid_i = int(np.argmin(np.abs(cum - 0.5 * cum[-1])))
    A_M = np.array([yc[mid_i], zs[mid_i]], dtype=np.float64)

    # 1. Acromial Slope (п. 3.2 ТЗ): угол между (A_M - A_P) и (A_A - A_M)
    v1 = A_M - A_P
    v2 = A_A - A_M
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-3 or n2 < 1e-3:
        return None
    alpha_slope = float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2)) / (n1 * n2), -1.0, 1.0))))

    # 2. Угол перегиба передней трети (anterior hook angle, п. 3.1 ТЗ)
    i1 = int(np.argmin(np.abs(cum - (1.0 / 3.0) * cum[-1])))
    i2 = int(np.argmin(np.abs(cum - (2.0 / 3.0) * cum[-1])))
    vm = np.array([yc[i2] - yc[i1], zs[i2] - zs[i1]], dtype=np.float64)
    va = np.array([yc[-1] - yc[i2], zs[-1] - zs[i2]], dtype=np.float64)
    hook_deg = 0.0
    if float(np.linalg.norm(vm)) > 1.0 and float(np.linalg.norm(va)) > 1.0:
        cross = float(vm[0] * va[1] - vm[1] * va[0])
        ang = float(np.degrees(np.arccos(np.clip(
            float(np.dot(vm, va)) / (float(np.linalg.norm(vm)) * float(np.linalg.norm(va))), -1.0, 1.0
        ))))
        if cross < 0:
            hook_deg = ang

    # 3. Знаковая глубина вогнутости относительно хорды A_P A_A
    # (+ вогнутость кверху / свод Тип II–III, - выпуклость книзу / Тип IV)
    chord = A_A - A_P
    clen = float(np.linalg.norm(chord))
    if clen < 1e-3:
        return None
    n_up = np.array([-chord[1], chord[0]], dtype=np.float64) / clen
    if n_up[1] < 0:
        n_up = -n_up
    sdev = (np.column_stack([yc, zs]) - A_P) @ n_up
    c_neg = float(np.min(sdev))
    c_pos = float(np.max(sdev))
    is_convex_iv = (c_neg < -1.0) and (float(np.median(sdev)) < -0.2)
    concavity_depth_mm = c_neg if is_convex_iv else c_pos
    h_max_abs = float(np.max(np.abs(sdev)))

    # 4. Кривизна нижней поверхности (1/м) и радиус кривизны (мм) по квадратичной аппроксимации
    u = yc - float(np.mean(yc))
    c2, c1, _ = np.polyfit(u, zs - float(np.mean(zs)), 2)
    kappa_per_mm = float(-2.0 * c2 / ((1.0 + c1 * c1) ** 1.5))
    kappa_1_per_m = kappa_per_mm * 1000.0
    radius_mm = float(min(500.0, 1.0 / abs(kappa_per_mm))) if abs(kappa_per_mm) > 2e-3 else 500.0

    # 5. Классификация по критериям п. 3.1 ТЗ
    if is_convex_iv:
        btype = "IV"
    elif alpha_slope < 12.0 and h_max_abs < 1.5:
        btype = "I"
    elif alpha_slope > 28.0 or hook_deg > 35.0:
        btype = "III"
    else:
        btype = "II"

    def _to3d(pt2: np.ndarray) -> list[float]:
        return (origin + w0 * u_width + pt2[0] * u_long + pt2[1] * e_sup).tolist()

    return {
        "type": btype,
        "alpha_slope_deg": alpha_slope,
        "concavity_depth_mm": concavity_depth_mm,
        "h_max_abs_mm": h_max_abs,
        "hook_angle_deg": hook_deg,
        "curvature_1_per_m": kappa_1_per_m,
        "curvature_radius_mm": radius_mm,
        "A_P": _to3d(A_P),
        "A_M": _to3d(A_M),
        "A_A": _to3d(A_A),
    }


def _compute_bigliani(
    visit: VisitData,
    cs_ref: ScapularCS | None,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> list[MeasurementResult]:
    """Морфометрия нижней поверхности акромиона по параллельным косо-сагиттальным MPR-реформатам
    вдоль главной PCA-оси акромиона (3D-поверхность на изотропной 1 мм маске).

    Возвращает:
      - bigliani_type (класс I/II/III/IV или «<класс> (пограничный)» при низкой согласованности реформатов),
      - acromial_slope_deg (медиана угла наклона α_slope, °),
      - acromial_concavity_depth_mm (знаковая глубина вогнутости относительно хорды, мм),
      - acromial_curvature_1_per_m (знаковая кривизна нижней поверхности, 1/м; радиус в uncertainty),
      - acromial_anterior_hook_angle_deg (угол перегиба передней трети, °).
    """
    from scipy.ndimage import gaussian_filter

    all_ids = [
        ("bigliani_type", "класс"),
        ("acromial_slope_deg", "°"),
        ("acromial_concavity_depth_mm", "мм"),
        ("acromial_curvature_1_per_m", "1/м"),
        ("acromial_anterior_hook_angle_deg", "°"),
    ]
    cands = [s for s in visit.series.values() if 19 in s.labels_present]
    if not cands:
        return [make_fail(pid, u, ["no_series_with_acromion_19"]) for pid, u in all_ids]

    iso_msk, iso_aff, used_sids, src_plane, src_flags = _build_acromion_iso_mask(visit)
    idx19 = np.argwhere(iso_msk == 19)
    if len(idx19) < 30:
        return [make_fail(pid, u, src_flags + ["acromion_too_small"], series=used_sids) for pid, u in all_ids]

    pts19 = nib.affines.apply_affine(iso_aff, idx19.astype(np.float64))
    origin, u_long, u_width, e_sup = _build_acromion_pca_frame(pts19, cs_ref, visit.side)

    wc = (pts19 - origin) @ u_width
    lc = (pts19 - origin) @ u_long
    sc = (pts19 - origin) @ e_sup

    # 7 параллельных косо-сагиттальных MPR-реформатов по центральной трети ширины (30%–70%)
    lo_w = float(np.percentile(wc, 30))
    hi_w = float(np.percentile(wc, 70))
    if hi_w - lo_w < 2.0:
        w_slices = [float(np.median(wc))]
    else:
        w_slices = list(np.linspace(lo_w, hi_w, 7))

    l_grid = np.arange(float(lc.min()) - 2.0, float(lc.max()) + 2.5, 1.0)
    s_grid = np.arange(float(sc.min()) - 2.0, float(sc.max()) + 2.5, 1.0)
    LL, SS = np.meshgrid(l_grid, s_grid, indexing="ij")
    inv_aff = np.linalg.inv(iso_aff)
    m19_smooth = gaussian_filter((iso_msk == 19).astype(np.float32), sigma=0.8)

    evals = []
    for w0 in w_slices:
        ev = _eval_bigliani_reformat_slice(
            m19_smooth, inv_aff, origin, u_long, u_width, e_sup, float(w0), l_grid, s_grid, LL, SS
        )
        if ev is not None:
            evals.append(ev)

    flags = list(src_flags) + ["mpr_reformat_acromion_axis"]
    if not evals:
        return [make_fail(pid, u, flags + ["acromion_curve_extraction_failed"], series=used_sids) for pid, u in all_ids]

    slopes = [e["alpha_slope_deg"] for e in evals]
    concs = [e["concavity_depth_mm"] for e in evals]
    hooks = [e["hook_angle_deg"] for e in evals]
    kappas = [e["curvature_1_per_m"] for e in evals]
    radii = [e["curvature_radius_mm"] for e in evals]
    types_seen = [e["type"] for e in evals]

    med_slope = float(np.median(slopes))
    iqr_slope = float(np.percentile(slopes, 75) - np.percentile(slopes, 25)) if len(slopes) > 1 else 0.0
    med_conc = float(np.median(concs))
    iqr_conc = float(np.percentile(concs, 75) - np.percentile(concs, 25)) if len(concs) > 1 else 0.0
    med_hook = float(np.median(hooks))
    iqr_hook = float(np.percentile(hooks, 75) - np.percentile(hooks, 25)) if len(hooks) > 1 else 0.0
    med_kappa = float(np.median(kappas))
    iqr_kappa = float(np.percentile(kappas, 75) - np.percentile(kappas, 25)) if len(kappas) > 1 else 0.0
    med_radius = float(np.median(radii))

    # Согласованность типа по реформатам и пограничный статус
    vals, cnts = np.unique(types_seen, return_counts=True)
    maj_i = int(np.argmax(cnts))
    maj_type = str(vals[maj_i])
    reformat_agreement = float(cnts[maj_i] / len(types_seen))

    is_borderline = (
        reformat_agreement < 0.70
        or (maj_type in ("I", "II") and abs(med_slope - 12.0) <= max(1.0, 0.5 * iqr_slope))
        or (maj_type in ("II", "III") and abs(med_slope - 28.0) <= max(1.0, 0.5 * iqr_slope))
        or (maj_type == "IV" and abs(med_conc + 1.0) <= max(0.25, 0.5 * iqr_conc))
    )

    qc = "PASS"
    if any(f.startswith("non_sagittal_source_") for f in flags):
        qc = "WARN"
    if len(set(types_seen)) > 1:
        flags.append("slice_dependent_acromion_type")
        qc = _merge_qc([qc, "WARN"])

    bigliani_flags = list(flags)
    bigliani_qc = qc
    if is_borderline:
        bigliani_flags.append("bigliani_borderline_uncertain")
        bigliani_qc = _merge_qc([bigliani_qc, "WARN"])
        bigliani_val = f"{maj_type} (пограничный)"
    else:
        bigliani_val = maj_type

    # Сохраняем 3D-ориентиры для Markups в Slicer (ось акромиона, центральная плоскость реформата, A_P/A_M/A_A)
    central_ev = evals[len(evals) // 2]
    landmarks["bigliani_A_P"] = central_ev["A_P"]
    landmarks["bigliani_A_M"] = central_ev["A_M"]
    landmarks["bigliani_A_A"] = central_ev["A_A"]
    landmarks["acromion_axis_post"] = (origin + float(np.percentile(lc, 5)) * u_long).tolist()
    landmarks["acromion_axis_ant"] = (origin + float(np.percentile(lc, 95)) * u_long).tolist()
    w_mid = float(0.5 * (lo_w + hi_w))
    landmarks["acromion_reformat_center"] = (origin + w_mid * u_width).tolist()
    landmarks["acromion_reformat_normal"] = u_width.tolist()
    landmarks["acromion_reformat_lo_center"] = (origin + lo_w * u_width).tolist()
    landmarks["acromion_reformat_hi_center"] = (origin + hi_w * u_width).tolist()

    return [
        MeasurementResult(
            param_id="bigliani_type",
            value=bigliani_val,
            unit="класс",
            uncertainty={
                "majority_type": maj_type,
                "is_borderline": is_borderline,
                "reformat_agreement": round(reformat_agreement, 3),
                "n_reformats": len(evals),
                "types_across_reformats": types_seen,
                "alpha_slope_deg": round(med_slope, 1),
            },
            qc=bigliani_qc,
            flags=bigliani_flags,
            series=used_sids,
            priority="P0",
            method="bigliani_pca_axis_mpr_reformats_iso1mm",
            labels_used=[19],
            plane=src_plane,
            caveat="В отчёт выводится вместе с непрерывными метриками (наклон, глубина вогнутости, кривизна); пограничные случаи помечаются",
            reference="Bigliani et al., 1986; Vanarthos & Mono, 1995",
        ),
        MeasurementResult(
            param_id="acromial_slope_deg",
            value=med_slope,
            unit="°",
            uncertainty={"reformat_iqr_deg": round(iqr_slope, 2), "n_reformats": len(evals)},
            qc=qc,
            flags=list(flags),
            series=used_sids,
            priority="P0",
            method="kitay_balke_acromial_slope_pca_mpr",
            labels_used=[19],
            plane=src_plane,
            reference="Kitay et al., JSES 1995; Balke et al., 2013",
        ),
        MeasurementResult(
            param_id="acromial_concavity_depth_mm",
            value=med_conc,
            unit="мм",
            uncertainty={"reformat_iqr_mm": round(iqr_conc, 2), "n_reformats": len(evals)},
            qc=qc,
            flags=list(flags),
            series=used_sids,
            priority="P0",
            method="acromion_undersurface_chord_deviation_mpr",
            labels_used=[19],
            plane=src_plane,
            caveat="Положительное значение — сводчатая вогнутость (Тип II–III), отрицательное — выпуклость книзу (Тип IV)",
            reference="Bigliani et al., 1986; Vanarthos & Mono, 1995",
        ),
        MeasurementResult(
            param_id="acromial_curvature_1_per_m",
            value=med_kappa,
            unit="1/м",
            uncertainty={
                "reformat_iqr_1_per_m": round(iqr_kappa, 2),
                "radius_of_curvature_mm": round(med_radius, 1),
                "n_reformats": len(evals),
            },
            qc=qc,
            flags=list(flags),
            series=used_sids,
            priority="P0",
            method="acromion_undersurface_quadratic_curvature_mpr",
            labels_used=[19],
            plane=src_plane,
            caveat="Положительная кривизна — вогнутый свод, отрицательная — выпуклая книзу форма; радиус R = 1000 / |κ| мм",
            reference="Bigliani et al., 1986",
        ),
        MeasurementResult(
            param_id="acromial_anterior_hook_angle_deg",
            value=med_hook,
            unit="°",
            uncertainty={"reformat_iqr_deg": round(iqr_hook, 2), "n_reformats": len(evals)},
            qc=qc,
            flags=list(flags),
            series=used_sids,
            priority="P0",
            method="acromion_anterior_third_bend_mpr",
            labels_used=[19],
            plane=src_plane,
            caveat="Угол перегиба передней трети нижней поверхности акромиона книзу относительно средней трети",
            reference="Bigliani et al., 1986",
        ),
    ]


def _compute_laa(
    visit: VisitData,
    cs_ref: ScapularCoordSystem | None,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> MeasurementResult:
    """Раздел 3.4: Латеральный акромиальный угол (LAA — Banas 1995) в 3D-корональной плоскости АСК на 1-мм сетке."""
    cor_s = select_series(
        visit,
        preferred_planes=["Cor"],
        preferred_seqs=["T1", "PD", "PDFS", "T2", "T2FS", "STIR"],
        required_labels=[16, 17, 19],
        allow_other_plane=True,
    )
    if cor_s is None or cs_ref is None or not cs_ref.valid:
        return make_fail("laa_deg", "°", ["missing_labels_17_19_or_cs"], method="banas_laa_cor", labels_used=[17, 19], plane="Cor", reference="Banas et al., JSES 1995")

    try:
        cs = cs_ref if cor_s.series_id == cs_ref.series_id else build_scapular_cs(cor_s, side=visit.side)
    except Exception:
        cs = cs_ref

    st_qc, st_flags = _slice_qc(cor_s, cfg)
    flags = list(st_flags)
    qc = st_qc
    if cor_s.plane_tag != "Cor":
        qc = _merge_qc([qc, "WARN"])
        flags.append(f"non_coronal_source_{cor_s.plane_tag}")

    if max(cor_s.zooms_ras) > 1.25:
        iso_msk, iso_aff = resample_mask_iso(cor_s.mask_ras, cor_s.affine_ras, spacing_mm=1.0, pad_mm=4.0, keep_labels={17, 18, 19})
    else:
        iso_msk, iso_aff = cor_s.mask_ras, cor_s.affine_ras

    # 1. Надёжная 3D-линия суставной поверхности гленоида v_G = G_S - G_I в плоскости (e_lat, e_sup)
    v_g_3d = cs.glenoid_sup_pole - cs.glenoid_inf_pole
    v_g = _normalize(np.array([float(np.dot(v_g_3d, cs.e_lat)), float(np.dot(v_g_3d, cs.e_sup))], dtype=np.float64))

    # 2. Нижняя кортикальная поверхность крыши акромиона (19) в корональном слое сразу кзади от ключицы (18)
    pts19 = mask_world_points(iso_msk == 19, iso_aff, surface_only=False, max_pts=8000)
    if len(pts19) < 20:
        return make_fail("laa_deg", "°", flags + ["acromion_too_small"], series=[cor_s.series_id], method="banas_laa_cor", labels_used=[17, 19], plane=cor_s.plane_tag)

    rel19 = pts19 - cs.origin_glenoid
    x19 = rel19 @ cs.e_lat
    y19 = rel19 @ cs.e_ant
    z19 = rel19 @ cs.e_sup

    m18 = iso_msk == 18
    if m18.any():
        pts18 = mask_world_points(m18, iso_aff, surface_only=False, max_pts=3000)
        y18_post = float(np.percentile((pts18 - cs.origin_glenoid) @ cs.e_ant, 10))
        # Слой шириной 10 мм сразу кзади от заднего края ключицы (классическое правило Banas)
        slab = (y19 <= y18_post + 2.0) & (y19 >= y18_post - 10.0)
        if slab.sum() < 25:
            slab = np.abs(y19 - y18_post) <= 10.0
    else:
        flags.append("clavicle_18_absent_using_mid_glenoid")
        qc = _merge_qc([qc, "WARN"])
        slab = np.abs(y19) <= 8.0

    # Берём только субакромиальную крышу латеральнее суставной щели (x19 >= 0) — исключаем корень ости лопатки!
    roof_mask = slab & (x19 >= 0.0)
    if roof_mask.sum() < 20:
        roof_mask = x19 >= 0.0
    if roof_mask.sum() < 15:
        roof_mask = slab if slab.sum() >= 15 else np.ones(len(pts19), dtype=bool)

    rx, rz = x19[roof_mask], z19[roof_mask]
    x_lo, x_hi = float(rx.min()), float(rx.max())
    if x_hi - x_lo < 6.0:
        return make_fail("laa_deg", "°", flags + ["acromion_roof_too_narrow"], series=[cor_s.series_id], method="banas_laa_cor", labels_used=[17, 19], plane=cor_s.plane_tag)

    # Для каждого 1.5-мм бина по e_lat берём нижнюю кортикальную границу (5-й перцентиль z)
    n_bins = max(6, min(20, int((x_hi - x_lo) / 1.5)))
    edges = np.linspace(x_lo, x_hi, n_bins + 1)
    bx, bz = [], []
    for i in range(n_bins):
        m = (rx >= edges[i]) & (rx <= edges[i + 1])
        if m.sum() >= 1:
            bx.append(float(np.median(rx[m])))
            bz.append(float(np.percentile(rz[m], 5)))

    slope, intercept = _fit_line_huber_2d(np.asarray(bx), np.asarray(bz))
    v_a = _normalize(np.array([1.0, slope], dtype=np.float64))
    laa_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(-v_g, v_a)), -1.0, 1.0))))

    p_med = cs.origin_glenoid + float(min(bx)) * cs.e_lat + float(slope * min(bx) + intercept) * cs.e_sup
    p_lat = cs.origin_glenoid + float(max(bx)) * cs.e_lat + float(slope * max(bx) + intercept) * cs.e_sup
    landmarks["laa_acr_med"] = p_med.tolist()
    landmarks["laa_acr_lat"] = p_lat.tolist()

    return MeasurementResult(
        param_id="laa_deg",
        value=laa_deg,
        unit="°",
        uncertainty={"roof_width_mm": round(x_hi - x_lo, 1)},
        qc=qc,
        flags=flags,
        series=[cor_s.series_id],
        priority="P0",
        method="banas_laa_scapular_plane_huber_iso1mm",
        labels_used=[17, 19, 18] if m18.any() else [17, 19],
        plane=cor_s.plane_tag,
        caveat="Критический порог по Banas (1995): ≤ 70°",
        reference="Banas et al., JSES 1995",
    )


def _compute_csa(
    visit: VisitData,
    cs_ref: ScapularCoordSystem | None,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> MeasurementResult:
    """Раздел 3.6: Критический плечевой угол (CSA) методом 3D-проекции на плоскость лопатки Π_S (1-мм сетка)."""
    cor_s = select_series(
        visit,
        preferred_planes=["Cor"],
        preferred_seqs=["T1", "PD", "PDFS", "T2", "T2FS", "STIR"],
        required_labels=[16, 17, 19],
        allow_other_plane=True,
    )
    if cor_s is None or cs_ref is None or not cs_ref.valid:
        return make_fail("csa_3d_proj_deg", "°", ["missing_labels_or_cs"], method="csa_3d_projection_scapular_plane", labels_used=[17, 19], plane="Cor", reference="Moor et al., BJJ 2013; Spiegl et al., KSSTA 2016")

    try:
        cs = cs_ref if cor_s.series_id == cs_ref.series_id else build_scapular_cs(cor_s, side=visit.side)
    except Exception:
        cs = cs_ref

    st_qc, st_flags = _slice_qc(cor_s, cfg)
    flags = list(st_flags)
    qc = st_qc
    if cor_s.plane_tag != "Cor":
        qc = _merge_qc([qc, "WARN"])
        flags.append(f"non_coronal_source_{cor_s.plane_tag}")
    if cor_s.slice_thickness_mm > 4.5 and len(visit.series) == 1:
        qc = _merge_qc([qc, "WARN"])
        flags.append("thick_slice_csa_uncertainty")

    m19_raw = cor_s.mask_ras == 19
    # Проверяем обрезку латерального края акромиона по оси сетки, наиболее сонаправленной с +e_lat
    dots_lat = [float(np.dot(cor_s.affine_ras[:3, a] / max(float(np.linalg.norm(cor_s.affine_ras[:3, a])), 1e-6), cs.e_lat)) for a in range(3)]
    lat_ax = int(np.argmax(np.abs(dots_lat)))
    lat_idx = -1 if dots_lat[lat_ax] > 0 else 0
    lat_border = np.take(m19_raw, lat_idx, axis=lat_ax)
    # Только если ось латерального края — НЕ through-plane срез (иначе крайний срез спереди/сзади != латеральный край)
    if lat_ax != cor_s.through_plane_axis and lat_border.any():
        return make_fail("csa_3d_proj_deg", "°", flags + ["truncated_acromion"], series=[cor_s.series_id], method="csa_3d_projection_scapular_plane", labels_used=[17, 19], plane=cor_s.plane_tag)

    if max(cor_s.zooms_ras) > 1.25:
        iso_msk, iso_aff = resample_mask_iso(cor_s.mask_ras, cor_s.affine_ras, spacing_mm=1.0, pad_mm=4.0, keep_labels={17, 19})
    else:
        iso_msk, iso_aff = cor_s.mask_ras, cor_s.affine_ras

    face17 = extract_glenoid_articular_face_iso(iso_msk == 17, iso_aff, cs.head_center, cs.e_lat)
    pts19 = mask_world_points(iso_msk == 19, iso_aff, surface_only=True, max_pts=6000)
    if len(face17) < 10 or len(pts19) < 10:
        return make_fail("csa_3d_proj_deg", "°", flags + ["insufficient_surface_points"], series=[cor_s.series_id])

    def _proj_2d(pts: np.ndarray) -> np.ndarray:
        rel = pts - cs.origin_glenoid
        return np.column_stack([rel @ cs.e_lat, rel @ cs.e_sup])

    p17 = _proj_2d(face17)
    p19 = _proj_2d(pts19)

    # Устойчивые полюсы гленоида (95-й / 5-й перцентили) и латеральный край акромиона (98-й перцентиль)
    g_s = p17[p17[:, 1] >= np.percentile(p17[:, 1], 95)].mean(axis=0)
    g_i = p17[p17[:, 1] <= np.percentile(p17[:, 1], 5)].mean(axis=0)

    lat_p98 = float(np.percentile(p19[:, 0], 98))
    lat_cand = np.where(p19[:, 0] >= lat_p98 - 2.0)[0]
    best_a_idx = int(lat_cand[int(np.argmin(p19[lat_cand, 1]))])
    a_lat = p19[best_a_idx]
    a_lat_3d = pts19[best_a_idx]

    v1 = g_s - g_i
    v2 = a_lat - g_i
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 5.0 or n2 < 5.0:
        return make_fail("csa_3d_proj_deg", "°", flags + ["degenerate_csa_geometry"], series=[cor_s.series_id])

    csa_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2)) / (n1 * n2), -1.0, 1.0))))
    landmarks["csa_acromion_lat"] = a_lat_3d.tolist()

    return MeasurementResult(
        param_id="csa_3d_proj_deg",
        value=csa_deg,
        unit="°",
        uncertainty={"slice_thickness_mm": round(cor_s.slice_thickness_mm, 2)},
        qc=qc,
        flags=flags,
        series=[cor_s.series_id],
        priority="P0",
        method="csa_3d_projection_scapular_plane_iso1mm",
        labels_used=[17, 19],
        plane=cor_s.plane_tag,
        caveat="3D-проекция на плоскость лопатки (аналог Grashey без проекционного искажения; см. оговорки Spiegl 2016 для МРТ)",
        reference="Moor et al., BJJ 2013; Spiegl et al., KSSTA 2016",
    )


def compute_acromion_metrics(
    visit: VisitData,
    cs_ref: ScapularCoordSystem | None,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> list[MeasurementResult]:
    results: list[MeasurementResult] = []
    results.extend(_compute_bigliani(visit, cs_ref, cfg, landmarks))
    results.append(_compute_laa(visit, cs_ref, cfg, landmarks))
    results.append(_compute_csa(visit, cs_ref, cfg, landmarks))
    return results
