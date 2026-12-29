from __future__ import annotations

from typing import Any
import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, binary_closing, binary_erosion, label as cc_label
from skimage.morphology import skeletonize

from ..coords import ScapularCoordSystem, build_scapular_cs
from ..fusion import select_series
from ..signal import estimate_signal_references, n4_bias_correct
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


def _skeleton_has_branch_point(mask_2d: np.ndarray) -> tuple[bool, tuple[int, int] | None]:
    skel = skeletonize(mask_2d.astype(bool))
    pts = np.argwhere(skel)
    if len(pts) < 10:
        return False, None
    h, w = skel.shape
    best_pt: tuple[int, int] | None = None
    best_deg = 0
    for r, c in pts:
        r0, r1 = max(0, r - 1), min(h, r + 2)
        c0, c1 = max(0, c - 1), min(w, c + 2)
        deg = int(skel[r0:r1, c0:c1].sum()) - 1
        if deg >= 3 and deg > best_deg:
            best_deg = deg
            best_pt = (int(r), int(c))
    return (best_deg >= 3), best_pt


def _build_scapular_mpr_mask(
    series: SeriesData,
    cs: ScapularCoordSystem,
    spacing_inplane_mm: float = 1.0,
    spacing_lat_mm: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Построить 3D MPR-стек маски в анатомическом базисе лопатки (e_lat, e_ant, e_sup).

    Ось 0 = e_lat (медиально -> латерально), ось 1 = e_ant (кзади -> кпереди), ось 2 = e_sup (книзу -> кверху).
    Обеспечивает точный Y-срез независимо от косого угла сканирования (40–50°) и служит MPR-резервом
    при отсутствии нативной сагиттальной серии.
    """
    m_rel = np.isin(series.mask_ras, [2, 4, 5, 6, 14, 17, 19, 20])
    idx = np.argwhere(m_rel)
    if len(idx) < 50:
        return np.zeros((1, 1, 1), dtype=np.uint8), np.eye(4), np.zeros(3)

    step = max(1, len(idx) // 12000)
    pts_w = nib.affines.apply_affine(series.affine_ras, idx[::step].astype(np.float64))
    rel = pts_w - cs.origin_glenoid
    x_lat = rel @ cs.e_lat
    y_ant = rel @ cs.e_ant
    z_sup = rel @ cs.e_sup

    x_min, x_max = max(float(x_lat.min()) - 2.0, -70.0), min(float(x_lat.max()) + 2.0, 15.0)
    y_min, y_max = float(y_ant.min()) - 6.0, float(y_ant.max()) + 6.0
    z_min, z_max = float(z_sup.min()) - 6.0, float(z_sup.max()) + 6.0

    nx = max(4, int(np.ceil((x_max - x_min) / spacing_lat_mm)) + 1)
    ny = max(16, int(np.ceil((y_max - y_min) / spacing_inplane_mm)) + 1)
    nz = max(16, int(np.ceil((z_max - z_min) / spacing_inplane_mm)) + 1)

    # Аффинная матрица MPR -> RAS мир:
    # p_world = origin_mpr + i*spacing_lat*e_lat + j*spacing_inplane*e_ant + k*spacing_inplane*e_sup
    origin_mpr = cs.origin_glenoid + x_min * cs.e_lat + y_min * cs.e_ant + z_min * cs.e_sup
    mpr_aff = np.eye(4, dtype=np.float64)
    mpr_aff[:3, 0] = spacing_lat_mm * cs.e_lat
    mpr_aff[:3, 1] = spacing_inplane_mm * cs.e_ant
    mpr_aff[:3, 2] = spacing_inplane_mm * cs.e_sup
    mpr_aff[:3, 3] = origin_mpr

    M = np.linalg.inv(series.affine_ras) @ mpr_aff
    mpr_mask = affine_transform(
        series.mask_ras,
        matrix=M[:3, :3],
        offset=M[:3, 3],
        output_shape=(nx, ny, nz),
        order=0,
        mode="constant",
        cval=0,
    ).astype(np.uint8)
    zooms = np.array([spacing_lat_mm, spacing_inplane_mm, spacing_inplane_mm], dtype=np.float64)
    return mpr_mask, mpr_aff, zooms


def _find_y_view_on_mpr(
    mpr_mask: np.ndarray,
    mpr_aff: np.ndarray,
    zooms: np.ndarray,
) -> dict[str, Any] | None:
    """Поиск наиболее латерального Y-среза на анатомическом MPR-стеке (ось 0 = e_lat от медиального к латеральному)."""
    m_scap = ((mpr_mask == 2) | (mpr_mask == 19) | (mpr_mask == 20)) & (mpr_mask != 17)
    m17 = mpr_mask == 17
    nx = mpr_mask.shape[0]
    if not m_scap.any():
        return None

    # Идём от латерального (nx-1) к медиальному (0) вдоль -e_lat
    for xi in range(nx - 1, -1, -1):
        sl_scap = m_scap[xi]
        if sl_scap.sum() < 40:
            continue
        if int((mpr_mask[xi] == 4).sum()) < 20:
            continue
        sl17 = m17[xi]
        total_bone = int(sl_scap.sum() + sl17.sum())
        if total_bone > 0 and (float(sl17.sum()) / total_bone) >= 0.15:
            continue

        closed = binary_closing(sl_scap, iterations=3)
        comp, n_comp = cc_label(closed)
        if n_comp == 0:
            continue
        sizes = np.bincount(comp.ravel())
        sizes[0] = 0
        c_y = comp == int(np.argmax(sizes))
        if c_y.sum() < 45:
            continue

        idx = np.argwhere(c_y)
        y_min, y_max = int(idx[:, 0].min()), int(idx[:, 0].max())
        z_min, z_max = int(idx[:, 1].min()), int(idx[:, 1].max())
        if (y_max - y_min) < 10 or (z_max - z_min) < 15:
            continue

        y_mid = 0.5 * (y_min + y_max)
        z_mid = 0.5 * (z_min + z_max)
        has_post_sup = bool(((idx[:, 0] < y_mid) & (idx[:, 1] > z_mid)).any())
        has_ant_sup = bool(((idx[:, 0] >= y_mid) & (idx[:, 1] > z_mid)).any())
        has_inf = bool((idx[:, 1] < z_mid).any())
        if not (has_post_sup and has_ant_sup and has_inf):
            continue

        has_branch, branch_pt = _skeleton_has_branch_point(c_y)
        if not has_branch:
            continue

        next_xi = xi - 1 if xi > 0 else None
        center_w = nib.affines.apply_affine(mpr_aff, np.array([xi, y_mid, z_mid], dtype=np.float64))
        return {
            "x_idx": int(xi),
            "next_x_idx": next_xi,
            "center_world": center_w,
            "x_ras_mm": float(center_w[0]),
            "c_y": c_y,
            "branch_pt": branch_pt,
            "mpr_mask": mpr_mask,
            "mpr_aff": mpr_aff,
            "zooms": zooms,
        }
    return None


def _analyze_y_slice_mpr(
    mpr_mask: np.ndarray,
    mpr_aff: np.ndarray,
    zooms: np.ndarray,
    x_idx: int,
    c_y: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Вычислить Zanetti Tangent Sign, Thomazeau OR и площади мышц на 1-мм MPR Y-срезе."""
    if c_y is None:
        sl_scap = ((mpr_mask[x_idx] == 2) | (mpr_mask[x_idx] == 19) | (mpr_mask[x_idx] == 20)) & (mpr_mask[x_idx] != 17)
        if sl_scap.sum() < 40:
            return None
        closed = binary_closing(sl_scap, iterations=3)
        comp, n_comp = cc_label(closed)
        if n_comp == 0:
            return None
        sizes = np.bincount(comp.ravel())
        sizes[0] = 0
        c_y = comp == int(np.argmax(sizes))

    idx_cy = np.argwhere(c_y)  # (j=ant, k=sup) в мм (шаг zooms[1], zooms[2])
    if len(idx_cy) < 40:
        return None

    _, bpt = _skeleton_has_branch_point(c_y)
    if bpt is not None:
        j_mid, k_mid = float(bpt[0]), float(bpt[1])
    else:
        j_mid = float(np.median(idx_cy[:, 0]))
        k_mid = float(np.median(idx_cy[:, 1]))

    post_sup = idx_cy[(idx_cy[:, 0] < j_mid) & (idx_cy[:, 1] >= k_mid - 3)]
    ant_sup = idx_cy[(idx_cy[:, 0] >= j_mid) & (idx_cy[:, 1] >= k_mid - 3)]
    if len(post_sup) == 0:
        post_sup = idx_cy[idx_cy[:, 0] < j_mid]
    if len(ant_sup) == 0:
        ant_sup = idx_cy[idx_cy[:, 0] >= j_mid]
    if len(post_sup) == 0 or len(ant_sup) == 0:
        return None

    sl20 = mpr_mask[x_idx] == 20
    if sl20.sum() >= 8:
        idx20 = np.argwhere(sl20)
        p_cor_jk = idx20[int(np.argmax(idx20[:, 1]))]
    else:
        p_cor_jk = ant_sup[int(np.argmax(ant_sup[:, 1]))]

    post_behind_cor = idx_cy[idx_cy[:, 0] < (p_cor_jk[0] - 4)]
    if len(post_behind_cor) >= 5:
        p_spine_jk = post_behind_cor[int(np.argmax(post_behind_cor[:, 1]))]
    else:
        p_spine_jk = post_sup[int(np.argmax(post_sup[:, 1]))]

    # Координаты в локальной 2D-плоскости (ant_mm, sup_mm)
    sy, sz = float(zooms[1]), float(zooms[2])
    p_sp = np.array([p_spine_jk[0] * sy, p_spine_jk[1] * sz], dtype=np.float64)
    p_co = np.array([p_cor_jk[0] * sy, p_cor_jk[1] * sz], dtype=np.float64)
    tan_vec = p_co - p_sp
    tan_len = float(np.linalg.norm(tan_vec))
    if tan_len < 10.0:
        return None

    n_up = np.array([-tan_vec[1], tan_vec[0]], dtype=np.float64) / tan_len
    if n_up[1] < 0:
        n_up = -n_up

    px_area_mm2 = sy * sz
    sl4 = mpr_mask[x_idx] == 4
    if sl4.sum() < 15:
        return None
    area_ssp_mm2 = float(sl4.sum()) * px_area_mm2

    idx4 = np.argwhere(sl4)
    pts4_2d = np.column_stack([idx4[:, 0] * sy, idx4[:, 1] * sz])
    signed_d4 = (pts4_2d - p_sp) @ n_up
    d_tan_mm = float(np.max(signed_d4))
    f_above = float((signed_d4 > 0.0).mean())

    if d_tan_mm < -1.0:
        tan_status = "positive"
    elif d_tan_mm <= 1.0:
        tan_status = "borderline"
    else:
        tan_status = "negative"

    # Построение контура костно-фасциальной надостной ямки Ω_fossa (Раздел 4.3)
    ny, nz = c_y.shape
    j_lo = int(min(p_spine_jk[0], p_cor_jk[0]))
    j_hi = int(max(p_spine_jk[0], p_cor_jk[0]))
    fossa_mask = np.zeros_like(c_y, dtype=bool)
    k_branch_floor = int(round(k_mid))

    for ji in range(j_lo, j_hi + 1):
        ks = np.arange(0, nz)
        col_2d = np.column_stack([np.full(nz, ji * sy), ks * sz])
        sd = (col_2d - p_sp) @ n_up
        below_ks = ks[sd <= 0.0]
        if len(below_ks) == 0:
            continue
        k_tan_top = int(below_ks.max())
        bone_ks = np.where(c_y[ji])[0]
        bone_below = bone_ks[bone_ks <= k_tan_top]
        k_floor = int(bone_below.max()) if len(bone_below) > 0 else k_branch_floor
        k_floor = min(k_floor, k_tan_top)
        if k_tan_top > k_floor:
            fossa_mask[ji, k_floor + 1 : k_tan_top + 1] = ~c_y[ji, k_floor + 1 : k_tan_top + 1]

    fossa_union = fossa_mask | sl4
    area_fossa_bone_mm2 = float(fossa_mask.sum()) * px_area_mm2
    area_fossa_union_mm2 = float(fossa_union.sum()) * px_area_mm2
    if area_fossa_union_mm2 < 100.0:
        return None

    or_classic = area_ssp_mm2 / area_fossa_union_mm2
    or_bounded = float((sl4 & fossa_mask).sum()) * px_area_mm2 / max(area_fossa_bone_mm2, 1.0)
    thom_grade = 1 if or_classic >= 0.60 else (2 if or_classic >= 0.40 else 3)

    p_spine_3d = nib.affines.apply_affine(mpr_aff, np.array([x_idx, p_spine_jk[0], p_spine_jk[1]], dtype=np.float64))
    p_cor_3d = nib.affines.apply_affine(mpr_aff, np.array([x_idx, p_cor_jk[0], p_cor_jk[1]], dtype=np.float64))

    return {
        "x_idx": x_idx,
        "p_spine": p_spine_3d.tolist(),
        "p_cor": p_cor_3d.tolist(),
        "d_tan_mm": d_tan_mm,
        "f_above": f_above,
        "tangent_sign": tan_status,
        "area_ssp_mm2": area_ssp_mm2,
        "area_fossa_mm2": area_fossa_union_mm2,
        "or_classic": or_classic,
        "or_bounded": or_bounded,
        "thomazeau_grade": thom_grade,
        "area_isp_mm2": float((mpr_mask[x_idx] == 5).sum()) * px_area_mm2,
        "area_ssc_mm2": float((mpr_mask[x_idx] == 6).sum()) * px_area_mm2,
        "area_tm_mm2": float((mpr_mask[x_idx] == 14).sum()) * px_area_mm2,
    }


def _goutallier_stage_from_pct(pct: float) -> int:
    if pct < 5.0:
        return 0
    if pct < 15.0:
        return 1
    if pct < 40.0:
        return 2
    if pct < 60.0:
        return 3
    return 4


def _compute_goutallier_and_gfdi(
    visit: VisitData,
    cfg: dict[str, Any],
) -> list[MeasurementResult]:
    """Разделы 4.6 и 4.7: Жировая инфильтрация Goutallier/Fuchs (T1-прокси) и GFDI.

    СТРОГО только на не-FS T1 (допустим не-FS PD с WARN). КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО на FS/STIR/T2ME2D.
    """
    muscles_spec = [
        (4, 21, "ssp", "надостной мышцы"),
        (5, 23, "isp", "подостной мышцы"),
        (6, 25, "ssc", "подлопаточной мышцы"),
        (14, 27, "tm", "малой круглой мышцы"),
    ]

    t1_s = select_series(
        visit,
        preferred_planes=["Sag", "Cor", "Ax"],
        preferred_seqs=["T1"],
        required_labels=[4],
        non_fs_only=True,
        allow_other_plane=True,
    )
    used_pd_fallback = False
    if t1_s is None:
        t1_s = select_series(
            visit,
            preferred_planes=["Sag", "Cor", "Ax"],
            preferred_seqs=["PD"],
            required_labels=[4],
            non_fs_only=True,
            allow_other_plane=True,
        )
        if t1_s is not None:
            used_pd_fallback = True

    def _fail_all(reason: str, s_ids: list[str]) -> list[MeasurementResult]:
        out = []
        for _, _, key, _ in muscles_spec:
            out.append(make_fail(f"goutallier_proxy_{key}", "стадия", [reason], series=s_ids, method="t1_signal_proxy", plane="Sag"))
            out.append(make_fail(f"goutallier_fsi_{key}_pct", "%", [reason], series=s_ids, method="t1_fsi_continuous", plane="Sag"))
        out.append(make_fail("gfdi_3muscle", "индекс", [reason], series=s_ids, method="goutallier_2003_gfdi", plane="Sag"))
        out.append(make_fail("gfdi_4muscle", "индекс", [reason], series=s_ids, method="gfdi_4muscle", plane="Sag"))
        out.append(make_fail("gfdi_continuous_pct", "%", [reason], series=s_ids, method="gfdi_continuous_fsi", plane="Sag"))
        return out

    if t1_s is None:
        any_fs = any(s.is_fat_suppressed_meta or s.seq_tag == "T2ME2D" for s in visit.series.values())
        reason = "fat_suppressed_sequence_no_t1" if any_fs else "missing_t1_non_fs_series"
        return _fail_all(reason, [s.series_id for s in visit.series.values()])

    img_corr, n4_ok = n4_bias_correct(t1_s.image_ras, t1_s.zooms_ras, shrink_factor=4)
    qcfg = cfg.get("qc", {})
    min_ratio = float(qcfg.get("fat_muscle_min_contrast", 2.2))
    good_iqr_contrast = float(qcfg.get("fat_muscle_good_contrast", 2.5))
    refs = estimate_signal_references(t1_s, min_fat_muscle_contrast=min_ratio, img_override=img_corr, n4_applied=n4_ok)

    if refs.is_fat_suppressed_detected:
        return _fail_all("fat_suppressed_sequence_detected", [t1_s.series_id])
    if refs.fat_median is None or refs.muscle_median is None or (refs.fat_median - refs.muscle_median) <= 1e-3:
        return _fail_all("missing_signal_references", [t1_s.series_id])
    if refs.fat_muscle_contrast_iqr is not None and refs.fat_muscle_contrast_iqr < good_iqr_contrast:
        return _fail_all(f"low_fat_muscle_iqr_contrast_{refs.fat_muscle_contrast_iqr:.2f}", [t1_s.series_id])

    st_qc, st_flags = _slice_qc(t1_s, cfg)
    base_flags = list(st_flags)
    base_qc = st_qc
    if used_pd_fallback:
        base_qc = _merge_qc([base_qc, "WARN"])
        base_flags.append("pd_not_t1")
    if t1_s.plane_tag != "Sag":
        base_qc = _merge_qc([base_qc, "WARN"])
        base_flags.append(f"non_sagittal_t1_{t1_s.plane_tag}")
    if not n4_ok:
        base_flags.append("n4_skipped_fallback_raw")

    denom = float(refs.fat_median - refs.muscle_median)
    i_musc = float(refs.muscle_median)

    results: list[MeasurementResult] = []
    stages: dict[str, int] = {}
    fsis: dict[str, float] = {}

    for lbl_m, lbl_tendon_intra, key, ru_name in muscles_spec:
        m = (t1_s.mask_ras == lbl_m) & (t1_s.mask_ras != lbl_tendon_intra)
        if not m.any():
            results.append(make_fail(f"goutallier_proxy_{key}", "стадия", base_flags + [f"missing_label_{lbl_m}"], series=[t1_s.series_id], method="t1_signal_proxy", labels_used=[lbl_m], plane=t1_s.plane_tag))
            results.append(make_fail(f"goutallier_fsi_{key}_pct", "%", base_flags + [f"missing_label_{lbl_m}"], series=[t1_s.series_id], method="t1_fsi_continuous", labels_used=[lbl_m], plane=t1_s.plane_tag))
            continue

        er = binary_erosion(m, iterations=1)
        use_m = er if er.sum() >= 30 else m
        vals = img_corr[use_m]
        vals = vals[vals > 0]
        if len(vals) < 20:
            results.append(make_fail(f"goutallier_proxy_{key}", "стадия", base_flags + ["too_few_voxels"], series=[t1_s.series_id], method="t1_signal_proxy", labels_used=[lbl_m], plane=t1_s.plane_tag))
            results.append(make_fail(f"goutallier_fsi_{key}_pct", "%", base_flags + ["too_few_voxels"], series=[t1_s.series_id], method="t1_fsi_continuous", labels_used=[lbl_m], plane=t1_s.plane_tag))
            continue

        i_norm = (vals - i_musc) / denom
        ff_thresh_pct = float((i_norm > 0.50).mean()) * 100.0
        fsi_pct = float(np.clip(i_norm, 0.0, 1.0).mean()) * 100.0
        stage = _goutallier_stage_from_pct(fsi_pct)
        stages[key] = stage
        fsis[key] = fsi_pct

        unc = {
            "ff_thresh_pct": round(ff_thresh_pct, 1),
            "fat_muscle_ratio": round(float(refs.fat_muscle_ratio or 0.0), 2),
            "fat_muscle_contrast_iqr": round(float(refs.fat_muscle_contrast_iqr or 0.0), 2),
            "n4_applied": n4_ok,
        }
        results.append(MeasurementResult(
            param_id=f"goutallier_proxy_{key}",
            value=stage,
            unit="стадия",
            uncertainty=unc,
            qc=base_qc,
            flags=list(base_flags),
            series=[t1_s.series_id],
            priority="P0",
            method="t1_n4_signal_proxy_fsi",
            labels_used=[lbl_m, lbl_tendon_intra],
            plane=t1_s.plane_tag,
            caveat=f"Сигнальный T1-прокси жировой инфильтрации {ru_name} (не Dixon PDFF)",
            reference="Goutallier 1994; Fuchs et al., JSES 1999",
        ))
        results.append(MeasurementResult(
            param_id=f"goutallier_fsi_{key}_pct",
            value=fsi_pct,
            unit="%",
            uncertainty={"ff_thresh_pct": round(ff_thresh_pct, 1)},
            qc=base_qc,
            flags=list(base_flags),
            series=[t1_s.series_id],
            priority="P0",
            method="t1_n4_continuous_fsi",
            labels_used=[lbl_m, lbl_tendon_intra],
            plane=t1_s.plane_tag,
            reference="Fuchs et al., JSES 1999",
        ))

    if all(k in stages for k in ("ssp", "isp", "ssc")):
        gfdi3 = (stages["ssp"] + stages["isp"] + stages["ssc"]) / 3.0
        gfdi_cont = (fsis["ssp"] + fsis["isp"] + fsis["ssc"]) / 3.0
        results.append(MeasurementResult(
            param_id="gfdi_3muscle",
            value=gfdi3,
            unit="индекс",
            uncertainty={"stages": {k: stages[k] for k in ("ssp", "isp", "ssc")}},
            qc=base_qc,
            flags=list(base_flags),
            series=[t1_s.series_id],
            priority="P0",
            method="goutallier_2003_gfdi_3muscle",
            labels_used=[4, 5, 6],
            plane=t1_s.plane_tag,
            caveat="Пороги Goutallier (2003): ≤1.0 благоприятный, 1.0–2.0 промежуточный, >2.0 высокий риск",
            reference="Goutallier et al., JSES 2003",
        ))
        results.append(MeasurementResult(
            param_id="gfdi_continuous_pct",
            value=gfdi_cont,
            unit="%",
            uncertainty={},
            qc=base_qc,
            flags=list(base_flags),
            series=[t1_s.series_id],
            priority="P0",
            method="gfdi_continuous_fsi_3muscle",
            labels_used=[4, 5, 6],
            plane=t1_s.plane_tag,
            reference="Goutallier et al., JSES 2003",
        ))
    else:
        results.append(make_fail("gfdi_3muscle", "индекс", base_flags + ["incomplete_3_cuff_muscles"], series=[t1_s.series_id]))
        results.append(make_fail("gfdi_continuous_pct", "%", base_flags + ["incomplete_3_cuff_muscles"], series=[t1_s.series_id]))

    if all(k in stages for k in ("ssp", "isp", "ssc", "tm")):
        gfdi4 = (stages["ssp"] + stages["isp"] + stages["ssc"] + stages["tm"]) / 4.0
        results.append(MeasurementResult(
            param_id="gfdi_4muscle",
            value=gfdi4,
            unit="индекс",
            uncertainty={"stages": stages},
            qc=base_qc,
            flags=list(base_flags),
            series=[t1_s.series_id],
            priority="P0",
            method="gfdi_4muscle_with_tm",
            labels_used=[4, 5, 6, 14],
            plane=t1_s.plane_tag,
            reference="Goutallier et al., JSES 2003",
        ))
    else:
        results.append(make_fail("gfdi_4muscle", "индекс", base_flags + ["incomplete_4_cuff_muscles"], series=[t1_s.series_id]))

    return results


def compute_muscle_metrics(
    visit: VisitData,
    cs_ref: ScapularCoordSystem | None,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> list[MeasurementResult]:
    results: list[MeasurementResult] = []

    # Собираем кандидатов для Y-среза: сначала нативные Sag (T1 > PD > PDFS > ...), затем MPR-резерв (Cor > Ax)
    cand_series: list[tuple[SeriesData, bool]] = []
    sag_s = select_series(
        visit,
        preferred_planes=["Sag"],
        preferred_seqs=["T1", "PD", "PDFS", "T2", "T2FS", "STIR"],
        required_labels=[4, 2],
        allow_other_plane=False,
    )
    if sag_s is not None:
        cand_series.append((sag_s, False))

    # Запасной MPR-кандидат из Cor или Ax, если нативная Sag отсутствует или не покрывает Y-срез
    for pl in ("Cor", "Ax"):
        fb = select_series(
            visit,
            preferred_planes=[pl],
            preferred_seqs=["T1", "PD", "PDFS", "T2", "T2FS", "STIR"],
            required_labels=[4, 2],
            allow_other_plane=False,
        )
        if fb is not None:
            cand_series.append((fb, True))

    y_info = None
    y_data = None
    y_src: SeriesData | None = None
    used_mpr_fallback = False

    for cand, is_fb in cand_series:
        cs = cs_ref
        if cs is None or not cs.valid or (cand.series_id != cs.series_id and 16 in cand.labels_present and 17 in cand.labels_present):
            try:
                cs = build_scapular_cs(cand, side=visit.side)
            except Exception:
                cs = cs_ref
        if cs is None or not cs.valid:
            continue
        mpr_msk, mpr_aff, mpr_zooms = _build_scapular_mpr_mask(cand, cs, spacing_inplane_mm=1.0, spacing_lat_mm=2.0)
        yi = _find_y_view_on_mpr(mpr_msk, mpr_aff, mpr_zooms)
        if yi is not None:
            yd = _analyze_y_slice_mpr(mpr_msk, mpr_aff, mpr_zooms, yi["x_idx"], c_y=yi["c_y"])
            if yd is not None:
                y_info = yi
                y_data = yd
                y_src = cand
                used_mpr_fallback = is_fb
                break

    if y_info is not None and y_data is not None and y_src is not None:
        st_qc, st_flags = _slice_qc(y_src, cfg)
        y_flags = list(st_flags)
        y_qc = st_qc
        if used_mpr_fallback:
            y_qc = _merge_qc([y_qc, "WARN"])
            y_flags.append(f"mpr_reformat_y_view_from_{y_src.plane_tag}")

        # Проверка стабильности OR на следующем медиальном срезе MPR
        or_delta = None
        if y_info["next_x_idx"] is not None:
            y_next = _analyze_y_slice_mpr(y_info["mpr_mask"], y_info["mpr_aff"], y_info["zooms"], y_info["next_x_idx"])
            if y_next is not None:
                or_delta = abs(y_data["or_classic"] - y_next["or_classic"])
                max_delta = float(cfg.get("qc", {}).get("y_view_or_stability_delta", 0.12))
                if or_delta > max_delta:
                    y_qc = _merge_qc([y_qc, "WARN"])
                    y_flags.append(f"y_view_or_instability_{or_delta:.2f}")

        # Проецируем центр Y-среза на ближайший нативный срез y_src для QC PNG
        inv_aff = np.linalg.inv(y_src.affine_ras)
        vox_y = nib.affines.apply_affine(inv_aff, y_info["center_world"])
        native_slice_idx = int(np.clip(round(float(vox_y[y_src.through_plane_axis])), 0, y_src.image_ras.shape[y_src.through_plane_axis] - 1))

        landmarks["y_view_x_ras_mm"] = round(y_info["x_ras_mm"], 2)
        landmarks["y_view_slice_idx"] = native_slice_idx
        landmarks["y_view_series_id"] = y_src.series_id
        landmarks["zanetti_p_spine"] = y_data["p_spine"]
        landmarks["zanetti_p_cor"] = y_data["p_cor"]

        results.extend([
            MeasurementResult(
                param_id="y_view_slice_idx",
                value=native_slice_idx,
                unit="срез",
                uncertainty={"x_ras_mm": round(y_info["x_ras_mm"], 2), "mpr_fallback": used_mpr_fallback},
                qc=y_qc,
                flags=list(y_flags),
                series=[y_src.series_id],
                priority="P0",
                method="auto_y_view_scapular_mpr_iso1mm",
                labels_used=[2, 19, 20, 17],
                plane=y_src.plane_tag,
                reference="Zanetti et al., 1998; Thomazeau et al., 1996",
            ),
            MeasurementResult(
                param_id="tangent_sign_zanetti",
                value=y_data["tangent_sign"],
                unit="статус",
                uncertainty={"d_tan_mm": round(y_data["d_tan_mm"], 2), "f_above": round(y_data["f_above"], 3)},
                qc=y_qc,
                flags=list(y_flags),
                series=[y_src.series_id],
                priority="P0",
                method="zanetti_tangent_line_mpr_iso1mm",
                labels_used=[4, 2, 19, 20],
                plane=y_src.plane_tag,
                reference="Zanetti et al., Invest Radiol 1998",
            ),
            MeasurementResult(
                param_id="tangent_sign_d_tan_mm",
                value=y_data["d_tan_mm"],
                unit="мм",
                uncertainty={"f_above": round(y_data["f_above"], 3)},
                qc=y_qc,
                flags=list(y_flags),
                series=[y_src.series_id],
                priority="P0",
                method="zanetti_signed_distance_mpr",
                labels_used=[4, 2, 19, 20],
                plane=y_src.plane_tag,
                reference="Zanetti et al., Invest Radiol 1998",
            ),
            MeasurementResult(
                param_id="y_ssp_area_mm2",
                value=y_data["area_ssp_mm2"],
                unit="мм²",
                uncertainty={},
                qc=y_qc,
                flags=list(y_flags),
                series=[y_src.series_id],
                priority="P0",
                method="y_view_mpr_2d_csa",
                labels_used=[4],
                plane=y_src.plane_tag,
            ),
            MeasurementResult(
                param_id="y_fossa_area_mm2",
                value=y_data["area_fossa_mm2"],
                unit="мм²",
                uncertainty={},
                qc=y_qc,
                flags=list(y_flags),
                series=[y_src.series_id],
                priority="P0",
                method="y_view_mpr_fossa_polygon",
                labels_used=[2, 19, 20],
                plane=y_src.plane_tag,
            ),
            MeasurementResult(
                param_id="thomazeau_occupation_ratio",
                value=y_data["or_classic"],
                unit="доля",
                uncertainty={"or_bounded": round(y_data["or_bounded"], 3), "delta_next_slice": round(or_delta, 3) if or_delta is not None else None},
                qc=y_qc,
                flags=list(y_flags),
                series=[y_src.series_id],
                priority="P0",
                method="thomazeau_or_classic_mpr",
                labels_used=[4, 2, 19, 20],
                plane=y_src.plane_tag,
                reference="Thomazeau et al., Acta Orthop Scand 1996",
            ),
            MeasurementResult(
                param_id="thomazeau_occupation_ratio_bounded",
                value=y_data["or_bounded"],
                unit="доля",
                uncertainty={},
                qc=y_qc,
                flags=list(y_flags),
                series=[y_src.series_id],
                priority="P0",
                method="thomazeau_or_bounded_mpr",
                labels_used=[4, 2, 19, 20],
                plane=y_src.plane_tag,
                reference="Thomazeau et al., 1996",
            ),
            MeasurementResult(
                param_id="thomazeau_grade",
                value=int(y_data["thomazeau_grade"]),
                unit="стадия",
                uncertainty={"or_classic": round(y_data["or_classic"], 3)},
                qc=y_qc,
                flags=list(y_flags),
                series=[y_src.series_id],
                priority="P0",
                method="thomazeau_grade_1_2_3",
                labels_used=[4, 2, 19, 20],
                plane=y_src.plane_tag,
                reference="Thomazeau et al., 1996",
            ),
            MeasurementResult(
                param_id="y_isp_area_mm2",
                value=y_data["area_isp_mm2"] if y_data["area_isp_mm2"] > 0 else None,
                unit="мм²",
                qc=y_qc if y_data["area_isp_mm2"] > 0 else "FAIL",
                flags=list(y_flags) if y_data["area_isp_mm2"] > 0 else y_flags + ["label_5_absent_on_y_view"],
                series=[y_src.series_id],
                priority="P0",
                method="y_view_mpr_2d_csa",
                labels_used=[5],
                plane=y_src.plane_tag,
            ),
            MeasurementResult(
                param_id="y_ssc_area_mm2",
                value=y_data["area_ssc_mm2"] if y_data["area_ssc_mm2"] > 0 else None,
                unit="мм²",
                qc=y_qc if y_data["area_ssc_mm2"] > 0 else "FAIL",
                flags=list(y_flags) if y_data["area_ssc_mm2"] > 0 else y_flags + ["label_6_absent_on_y_view"],
                series=[y_src.series_id],
                priority="P0",
                method="y_view_mpr_2d_csa",
                labels_used=[6],
                plane=y_src.plane_tag,
            ),
            MeasurementResult(
                param_id="y_tm_area_mm2",
                value=y_data["area_tm_mm2"] if y_data["area_tm_mm2"] > 0 else None,
                unit="мм²",
                qc=y_qc if y_data["area_tm_mm2"] > 0 else "FAIL",
                flags=list(y_flags) if y_data["area_tm_mm2"] > 0 else y_flags + ["label_14_absent_on_y_view"],
                series=[y_src.series_id],
                priority="P0",
                method="y_view_mpr_2d_csa",
                labels_used=[14],
                plane=y_src.plane_tag,
            ),
        ])
    else:
        fail_s = [c.series_id for c, _ in cand_series]
        for pid, unit in [
            ("y_view_slice_idx", "срез"),
            ("tangent_sign_zanetti", "статус"),
            ("tangent_sign_d_tan_mm", "мм"),
            ("y_ssp_area_mm2", "мм²"),
            ("y_fossa_area_mm2", "мм²"),
            ("thomazeau_occupation_ratio", "доля"),
            ("thomazeau_occupation_ratio_bounded", "доля"),
            ("thomazeau_grade", "стадия"),
            ("y_isp_area_mm2", "мм²"),
            ("y_ssc_area_mm2", "мм²"),
            ("y_tm_area_mm2", "мм²"),
        ]:
            results.append(make_fail(pid, unit, ["y_view_out_of_fov"], series=fail_s, plane="Sag"))

    # Раздел 4.5: 3D-объёмы мышц (полные в FOV + V_std) и объёмные отношения
    vol_s = sag_s or y_src or (visit.series.get(visit.ref_series_id or "") if visit.ref_series_id else None)
    if vol_s is not None:
        vox_cm3 = float(np.prod(vol_s.zooms_ras)) / 1000.0
        v_qc, v_flags = _slice_qc(vol_s, cfg)
        side_sign = 1.0 if visit.side != "L" else -1.0
        med_border_idx = 0 if side_sign > 0 else (vol_s.mask_ras.shape[0] - 1)

        muscle_vols: dict[str, float] = {}
        for lbl, key in [(4, "ssp"), (5, "isp"), (6, "ssc"), (14, "tm"), (7, "deltoid"), (13, "teres_major")]:
            m = vol_s.mask_ras == lbl
            if not m.any():
                results.append(make_fail(f"vol_muscle_{key}_cm3", "см³", v_flags + [f"label_{lbl}_absent"], series=[vol_s.series_id], plane=vol_s.plane_tag))
                continue
            vol_cm3 = float(m.sum()) * vox_cm3
            muscle_vols[key] = vol_cm3
            m_flags = list(v_flags)
            m_qc = v_qc
            if m[med_border_idx, :, :].any():
                m_qc = _merge_qc([m_qc, "WARN"])
                m_flags.append("truncated_medial_fov")
            results.append(MeasurementResult(
                param_id=f"vol_muscle_{key}_cm3",
                value=vol_cm3,
                unit="см³",
                uncertainty={"truncated_medial_fov": bool(m[med_border_idx, :, :].any())},
                qc=m_qc,
                flags=m_flags,
                series=[vol_s.series_id],
                priority="P0",
                method="voxel_3d_volume_fov",
                labels_used=[lbl],
                plane=vol_s.plane_tag,
            ))

        if all(k in muscle_vols for k in ("ssp", "isp", "ssc")):
            v_tm = muscle_vols.get("tm", 0.0)
            v_tot = muscle_vols["ssp"] + muscle_vols["isp"] + muscle_vols["ssc"] + v_tm
            if v_tot > 0 and muscle_vols["ssc"] > 0:
                results.extend([
                    MeasurementResult(param_id="ratio_ssc_to_total_cuff", value=muscle_vols["ssc"] / v_tot, unit="доля", qc=v_qc, flags=list(v_flags), series=[vol_s.series_id], priority="P0", method="cuff_force_couple_ratio", labels_used=[4, 5, 6, 14], plane=vol_s.plane_tag),
                    MeasurementResult(param_id="ratio_isp_tm_to_ssc", value=(muscle_vols["isp"] + v_tm) / muscle_vols["ssc"], unit="отношение", qc=v_qc, flags=list(v_flags), series=[vol_s.series_id], priority="P0", method="cuff_force_couple_ratio", labels_used=[5, 14, 6], plane=vol_s.plane_tag),
                    MeasurementResult(param_id="ratio_ssp_to_total_cuff", value=muscle_vols["ssp"] / v_tot, unit="доля", qc=v_qc, flags=list(v_flags), series=[vol_s.series_id], priority="P0", method="cuff_force_couple_ratio", labels_used=[4, 5, 6, 14], plane=vol_s.plane_tag),
                ])

    results.extend(_compute_goutallier_and_gfdi(visit, cfg))
    return results
