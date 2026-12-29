from __future__ import annotations

from typing import Any
import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes

from ..coords import (
    ScapularCoordSystem,
    _normalize,
    build_scapular_cs,
    extract_glenoid_articular_face_iso,
    fit_circle_2d_robust,
)
from ..fusion import select_series
from ..io import resample_mask_iso
from ..types import MeasurementResult, SeriesData, VisitData, make_fail

JIN2026_REF = "Jin et al., J Shoulder Elbow Surg 2026 (doi:10.1016/j.jse.2026.09.013)"


def _merge_qc(statuses: list[str]) -> str:
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def _slice_qc_jin2026(series: SeriesData, cfg: dict[str, Any], thick_warn_mm: float = 2.5) -> tuple[str, list[str]]:
    """CT-derived definitions on MRI always carry ct_definition_on_mri; thick slices trigger WARN."""
    qcfg = cfg.get("qc", {})
    fail_mm = float(qcfg.get("max_slice_thickness_fail_mm", 7.0))
    flags = ["ct_definition_on_mri"]
    if series.slice_thickness_mm > fail_mm:
        flags.append(f"excessive_slice_thickness_{series.slice_thickness_mm:.1f}mm")
        return "FAIL", flags
    if series.slice_thickness_mm > thick_warn_mm:
        flags.append(f"thick_slices_{series.slice_thickness_mm:.1f}mm")
        return "WARN", flags
    return "PASS", flags



def _extract_enface_glenoid_pts(m17_iso: np.ndarray, aff_iso: np.ndarray, e_lat: np.ndarray) -> np.ndarray:
    """Extract lateral glenoid articular surface + cortical rim without distance-trimming the SI poles."""
    import nibabel as nib
    from scipy.ndimage import distance_transform_edt

    surf = m17_iso & (~binary_erosion(m17_iso, iterations=1, border_value=0))
    if not surf.any():
        surf = m17_iso
    idx = np.argwhere(surf)
    if len(idx) < 15:
        return nib.affines.apply_affine(aff_iso, idx.astype(np.float64))

    sdt = distance_transform_edt(~m17_iso) - distance_transform_edt(m17_iso)
    gx, gy, gz = np.gradient(sdt)
    normals = np.column_stack([
        gx[idx[:, 0], idx[:, 1], idx[:, 2]],
        gy[idx[:, 0], idx[:, 1], idx[:, 2]],
        gz[idx[:, 0], idx[:, 1], idx[:, 2]],
    ])
    nn = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nn, 1e-6)
    pts = nib.affines.apply_affine(aff_iso, idx.astype(np.float64))
    facing = (normals @ e_lat) > 0.25
    cand = pts[facing]
    if len(cand) < 20:
        cand = pts
    proj = (cand - cand.mean(axis=0)) @ e_lat
    p95 = float(np.percentile(proj, 95))
    face = cand[proj >= p95 - 6.0]
    return face if len(face) >= 15 else cand


def _enface_basis(cs: ScapularCoordSystem) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal basis on the glenoid en-face plane: (e_ap, e_si, n_g)."""
    n_g = _normalize(cs.glenoid_normal)
    e_si = _normalize(cs.e_sup - float(np.dot(cs.e_sup, n_g)) * n_g, fallback=cs.e_sup)
    e_ap_raw = cs.e_ant - float(np.dot(cs.e_ant, n_g)) * n_g - float(np.dot(cs.e_ant, e_si)) * e_si
    e_ap = _normalize(e_ap_raw, fallback=np.cross(e_si, n_g))
    if float(np.dot(e_ap, cs.e_ant)) < 0:
        e_ap = -e_ap
    return e_ap, e_si, n_g


def _compute_enface_metrics(
    series: SeriesData,
    cs: ScapularCoordSystem,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> list[MeasurementResult]:
    """Jin et al. (2026) Fig. 1a (height, width, GI) and Fig. 3 (inferior 2/3 circle & D/d ratio)."""
    qc_base, flags_base = _slice_qc_jin2026(series, cfg, thick_warn_mm=2.5)
    if qc_base == "FAIL":
        return [
            make_fail("glenoid_height_mm_jin2026", "мм", flags_base, series=[series.series_id], method="jin2026_enface_max_si", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_width_mm_jin2026", "мм", flags_base, series=[series.series_id], method="jin2026_enface_max_ap", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_index_jin2026", "", flags_base, series=[series.series_id], method="jin2026_gi_h_over_w", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_inferior_circle_diameter_mm_jin2026", "мм", flags_base, series=[series.series_id], method="jin2026_inf_two_thirds_circle", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("head_to_glenoid_diameter_ratio_jin2026", "", flags_base, series=[series.series_id], method="jin2026_D_over_d", labels_used=[16, 17], plane=series.plane_tag, reference=JIN2026_REF),
        ]

    if max(series.zooms_ras) > 1.25:
        iso_msk, iso_aff = resample_mask_iso(series.mask_ras, series.affine_ras, spacing_mm=1.0, pad_mm=4.0, keep_labels={16, 17})
    else:
        iso_msk, iso_aff = series.mask_ras, series.affine_ras

    m17 = iso_msk == 17
    if int(m17.sum()) < 30:
        f = flags_base + ["insufficient_glenoid_voxels"]
        return [
            make_fail("glenoid_height_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_enface_max_si", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_width_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_enface_max_ap", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_index_jin2026", "", f, series=[series.series_id], method="jin2026_gi_h_over_w", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_inferior_circle_diameter_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_inf_two_thirds_circle", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("head_to_glenoid_diameter_ratio_jin2026", "", f, series=[series.series_id], method="jin2026_D_over_d", labels_used=[16, 17], plane=series.plane_tag, reference=JIN2026_REF),
        ]

    face_pts = _extract_enface_glenoid_pts(m17, iso_aff, cs.e_lat)
    if len(face_pts) < 25:
        f = flags_base + ["insufficient_glenoid_articular_face"]
        return [
            make_fail("glenoid_height_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_enface_max_si", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_width_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_enface_max_ap", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_index_jin2026", "", f, series=[series.series_id], method="jin2026_gi_h_over_w", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_inferior_circle_diameter_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_inf_two_thirds_circle", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("head_to_glenoid_diameter_ratio_jin2026", "", f, series=[series.series_id], method="jin2026_D_over_d", labels_used=[16, 17], plane=series.plane_tag, reference=JIN2026_REF),
        ]

    e_ap, e_si, n_g = _enface_basis(cs)
    rel = face_pts - cs.origin_glenoid
    u = rel @ e_ap
    v = rel @ e_si

    # Robust en-face SI poles (0.5–99.5% removes single stray voxels while keeping exact span on clean masks)
    v_min = float(np.min(v))
    v_max = float(np.max(v))
    height_mm = max(0.0, v_max - v_min)

    sup_mask = v >= v_max - 1.5
    inf_mask = v <= v_min + 1.5
    u_sup = float(np.median(u[sup_mask])) if sup_mask.any() else 0.0
    u_inf = float(np.median(u[inf_mask])) if inf_mask.any() else 0.0
    p_sup = cs.origin_glenoid + u_sup * e_ap + v_max * e_si
    p_inf = cs.origin_glenoid + u_inf * e_ap + v_min * e_si

    # Maximal AP width perpendicular to SI axis across 1 mm SI bands (Fig. 1a)
    best_w = 0.0
    best_v = 0.0
    best_u_ant = 0.0
    best_u_post = 0.0
    n_bins = max(5, int(round(height_mm)))
    edges = np.linspace(v_min, v_max, n_bins + 1)
    for b in range(n_bins):
        in_bin = (v >= edges[b] - 0.75) & (v <= edges[b + 1] + 0.75)
        if int(in_bin.sum()) < 3:
            continue
        ub = u[in_bin]
        ua = float(np.max(ub))
        up = float(np.min(ub))
        wb = ua - up
        if wb > best_w:
            best_w = wb
            best_v = 0.5 * (edges[b] + edges[b + 1])
            best_u_ant = ua
            best_u_post = up

    if best_w < 8.0 or height_mm < 12.0:
        f = flags_base + [f"implausible_glenoid_dimensions_h{height_mm:.1f}_w{best_w:.1f}"]
        return [
            make_fail("glenoid_height_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_enface_max_si", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_width_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_enface_max_ap", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_index_jin2026", "", f, series=[series.series_id], method="jin2026_gi_h_over_w", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("glenoid_inferior_circle_diameter_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_inf_two_thirds_circle", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF),
            make_fail("head_to_glenoid_diameter_ratio_jin2026", "", f, series=[series.series_id], method="jin2026_D_over_d", labels_used=[16, 17], plane=series.plane_tag, reference=JIN2026_REF),
        ]

    width_mm = float(best_w)
    gi = height_mm / width_mm
    p_ant = cs.origin_glenoid + best_u_ant * e_ap + best_v * e_si
    p_post = cs.origin_glenoid + best_u_post * e_ap + best_v * e_si

    landmarks["jin2026_height_sup"] = p_sup.tolist()
    landmarks["jin2026_height_inf"] = p_inf.tolist()
    landmarks["jin2026_width_ant"] = p_ant.tolist()
    landmarks["jin2026_width_post"] = p_post.tolist()

    out: list[MeasurementResult] = [
        MeasurementResult(
            param_id="glenoid_height_mm_jin2026",
            value=round(height_mm, 2),
            unit="мм",
            uncertainty={"glenoid_plane_rmse_mm": round(float(cs.glenoid_plane_rmse_mm), 3)},
            qc=qc_base,
            flags=list(flags_base),
            series=[series.series_id],
            priority="P1",
            method="jin2026_enface_max_si_iso1mm",
            labels_used=[17],
            plane=series.plane_tag,
            caveat="Определение 3D-КТ (Jin et al., 2026, Fig. 1a) применено к МРТ-маске гленоида",
            reference=JIN2026_REF,
        ),
        MeasurementResult(
            param_id="glenoid_width_mm_jin2026",
            value=round(width_mm, 2),
            unit="мм",
            uncertainty={"glenoid_plane_rmse_mm": round(float(cs.glenoid_plane_rmse_mm), 3)},
            qc=qc_base,
            flags=list(flags_base),
            series=[series.series_id],
            priority="P1",
            method="jin2026_enface_max_ap_iso1mm",
            labels_used=[17],
            plane=series.plane_tag,
            caveat="Определение 3D-КТ (Jin et al., 2026, Fig. 1a) применено к МРТ-маске гленоида",
            reference=JIN2026_REF,
        ),
        MeasurementResult(
            param_id="glenoid_index_jin2026",
            value=round(gi, 3),
            unit="",
            uncertainty={"height_mm": round(height_mm, 2), "width_mm": round(width_mm, 2)},
            qc=qc_base,
            flags=list(flags_base),
            series=[series.series_id],
            priority="P1",
            method="jin2026_gi_height_to_width",
            labels_used=[17],
            plane=series.plane_tag,
            caveat="Индекс гленоида GI = h/w по Jin et al. (2026); в статье для контроля на КТ: 1.32 ± 0.10 (не является порогом нормы для МРТ)",
            reference=JIN2026_REF,
        ),
    ]

    # --- Fig. 3: Best-fit circle on inferior two-thirds of glenoid rim & D/d ratio ---
    u_lo = float(np.floor(u.min())) - 2.0
    v_lo = float(np.floor(v.min())) - 2.0
    nu = int(np.ceil(u.max() - u_lo)) + 4
    nv = int(np.ceil(v.max() - v_lo)) + 4
    grid = np.zeros((nu, nv), dtype=bool)
    iu = np.clip(np.round(u - u_lo).astype(int), 0, nu - 1)
    iv = np.clip(np.round(v - v_lo).astype(int), 0, nv - 1)
    grid[iu, iv] = True
    grid = binary_fill_holes(grid)
    rim = grid & (~binary_erosion(grid, iterations=1, border_value=0))
    rim_idx = np.argwhere(rim)
    if len(rim_idx) < 12:
        f = flags_base + ["insufficient_glenoid_rim_contour"]
        out.append(make_fail("glenoid_inferior_circle_diameter_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_inf_two_thirds_circle", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF))
        out.append(make_fail("head_to_glenoid_diameter_ratio_jin2026", "", f, series=[series.series_id], method="jin2026_D_over_d", labels_used=[16, 17], plane=series.plane_tag, reference=JIN2026_REF))
        return out

    rim_u = rim_idx[:, 0].astype(np.float64) + u_lo
    rim_v = rim_idx[:, 1].astype(np.float64) + v_lo
    v_cut = v_min + (2.0 / 3.0) * height_mm
    inf_rim = np.column_stack([rim_u[rim_v <= v_cut], rim_v[rim_v <= v_cut]])
    if len(inf_rim) < 10:
        f = flags_base + ["insufficient_inferior_glenoid_rim"]
        out.append(make_fail("glenoid_inferior_circle_diameter_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_inf_two_thirds_circle", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF))
        out.append(make_fail("head_to_glenoid_diameter_ratio_jin2026", "", f, series=[series.series_id], method="jin2026_D_over_d", labels_used=[16, 17], plane=series.plane_tag, reference=JIN2026_REF))
        return out

    c2d, r_g, rmse_g = fit_circle_2d_robust(inf_rim)
    d_glenoid = 2.0 * float(r_g)
    d_head = 2.0 * float(cs.head_radius_mm)
    circ_flags = list(flags_base)
    circ_qc = qc_base
    rmse_max = float(cfg.get("qc", {}).get("glenoid_circle_rmse_max_mm", 1.2))
    if rmse_g > rmse_max:
        circ_qc = _merge_qc([circ_qc, "WARN"])
        circ_flags.append(f"glenoid_circle_rmse_{rmse_g:.2f}mm")

    if d_glenoid < 10.0 or d_glenoid > 55.0:
        f = circ_flags + [f"implausible_glenoid_circle_d_{d_glenoid:.1f}mm"]
        out.append(make_fail("glenoid_inferior_circle_diameter_mm_jin2026", "мм", f, series=[series.series_id], method="jin2026_inf_two_thirds_circle", labels_used=[17], plane=series.plane_tag, reference=JIN2026_REF))
        out.append(make_fail("head_to_glenoid_diameter_ratio_jin2026", "", f, series=[series.series_id], method="jin2026_D_over_d", labels_used=[16, 17], plane=series.plane_tag, reference=JIN2026_REF))
        return out

    c3d = cs.origin_glenoid + float(c2d[0]) * e_ap + float(c2d[1]) * e_si
    landmarks["jin2026_glenoid_inf_circle_center"] = c3d.tolist()
    landmarks["jin2026_glenoid_inf_circle_radius_mm"] = round(float(r_g), 3)

    ratio_dd = d_head / d_glenoid
    out.append(MeasurementResult(
        param_id="glenoid_inferior_circle_diameter_mm_jin2026",
        value=round(d_glenoid, 2),
        unit="мм",
        uncertainty={"circle_rmse_mm": round(float(rmse_g), 3)},
        qc=circ_qc,
        flags=list(circ_flags),
        series=[series.series_id],
        priority="P1",
        method="jin2026_inf_two_thirds_best_fit_circle",
        labels_used=[17],
        plane=series.plane_tag,
        caveat="Диаметр окружности нижней 2/3 края гленоида (Jin et al., 2026, Fig. 3a)",
        reference=JIN2026_REF,
    ))
    out.append(MeasurementResult(
        param_id="head_to_glenoid_diameter_ratio_jin2026",
        value=round(ratio_dd, 3),
        unit="",
        uncertainty={
            "head_diameter_mm": round(d_head, 2),
            "glenoid_circle_diameter_mm": round(d_glenoid, 2),
            "circle_rmse_mm": round(float(rmse_g), 3),
        },
        qc=circ_qc,
        flags=list(circ_flags),
        series=[series.series_id],
        priority="P1",
        method="jin2026_sphere_D_over_inf_circle_d",
        labels_used=[16, 17],
        plane=series.plane_tag,
        caveat="Отношение диаметра сферы головки D к диаметру нижней 2/3 гленоида d (Jin et al., 2026, Fig. 3); на КТ в контроле: 1.71 (IQR 1.61–1.79)",
        reference=JIN2026_REF,
    ))
    return out


def _compute_axial_depth_and_containment(
    visit: VisitData,
    cs_ref: ScapularCoordSystem,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> list[MeasurementResult]:
    """Jin et al. (2026) Fig. 2b (humeral head containment angle) and Fig. 2c (glenoid depth)."""
    ax_s = select_series(
        visit,
        preferred_planes=["Ax"],
        preferred_seqs=["T1", "PD", "PDFS", "T2", "T2FS", "STIR", "T2ME2D"],
        required_labels=[16, 17, 2],
        allow_other_plane=True,
    )
    if ax_s is None:
        return [
            make_fail("glenoid_depth_mm_jin2026", "мм", ["ct_definition_on_mri", "missing_labels_16_17_2"], method="jin2026_axial_concavity_depth", labels_used=[17], plane="Ax", reference=JIN2026_REF),
            make_fail("humeral_head_containment_angle_jin2026_deg", "°", ["ct_definition_on_mri", "missing_labels_16_17_2"], method="jin2026_axial_containment_angle", labels_used=[16, 17], plane="Ax", reference=JIN2026_REF),
        ]

    try:
        cs = cs_ref if ax_s.series_id == cs_ref.series_id else build_scapular_cs(ax_s, side=visit.side)
    except Exception:
        cs = cs_ref

    qc_base, flags_base = _slice_qc_jin2026(ax_s, cfg, thick_warn_mm=2.5)
    if ax_s.plane_tag != "Ax":
        qc_base = _merge_qc([qc_base, "WARN"])
        flags_base.append(f"non_axial_source_{ax_s.plane_tag}")
    if ax_s.seq_tag == "T2ME2D":
        qc_base = _merge_qc([qc_base, "WARN"])
        flags_base.append("t2me2d_blooming_artifact_risk")
    if qc_base == "FAIL":
        return [
            make_fail("glenoid_depth_mm_jin2026", "мм", flags_base, series=[ax_s.series_id], method="jin2026_axial_concavity_depth", labels_used=[17], plane=ax_s.plane_tag, reference=JIN2026_REF),
            make_fail("humeral_head_containment_angle_jin2026_deg", "°", flags_base, series=[ax_s.series_id], method="jin2026_axial_containment_angle", labels_used=[16, 17], plane=ax_s.plane_tag, reference=JIN2026_REF),
        ]

    if max(ax_s.zooms_ras) > 1.25:
        iso_msk, iso_aff = resample_mask_iso(ax_s.mask_ras, ax_s.affine_ras, spacing_mm=1.0, pad_mm=4.0, keep_labels={16, 17})
    else:
        iso_msk, iso_aff = ax_s.mask_ras, ax_s.affine_ras

    m17 = iso_msk == 17
    face_pts = _extract_enface_glenoid_pts(m17, iso_aff, cs.e_lat)
    if len(face_pts) < 15:
        f = flags_base + ["insufficient_glenoid_articular_face"]
        return [
            make_fail("glenoid_depth_mm_jin2026", "мм", f, series=[ax_s.series_id], method="jin2026_axial_concavity_depth", labels_used=[17], plane=ax_s.plane_tag, reference=JIN2026_REF),
            make_fail("humeral_head_containment_angle_jin2026_deg", "°", f, series=[ax_s.series_id], method="jin2026_axial_containment_angle", labels_used=[16, 17], plane=ax_s.plane_tag, reference=JIN2026_REF),
        ]

    # Standardized axial plane through origin_glenoid, normal = e_sup
    e_sup = _normalize(cs.e_sup)
    n_ax = _normalize(cs.glenoid_normal - float(np.dot(cs.glenoid_normal, e_sup)) * e_sup, fallback=cs.e_lat)
    if float(np.dot(n_ax, cs.e_lat)) < 0:
        n_ax = -n_ax
    e_ap_ax = _normalize(cs.e_ant - float(np.dot(cs.e_ant, e_sup)) * e_sup - float(np.dot(cs.e_ant, n_ax)) * n_ax, fallback=np.cross(e_sup, n_ax))
    if float(np.dot(e_ap_ax, cs.e_ant)) < 0:
        e_ap_ax = -e_ap_ax

    rel = face_pts - cs.origin_glenoid
    z_off = rel @ e_sup
    slab = np.abs(z_off) <= 2.0
    if int(slab.sum()) < 10:
        slab = np.abs(z_off) <= 3.5
    if int(slab.sum()) < 8:
        f = flags_base + ["insufficient_axial_glenoid_slab"]
        return [
            make_fail("glenoid_depth_mm_jin2026", "мм", f, series=[ax_s.series_id], method="jin2026_axial_concavity_depth", labels_used=[17], plane=ax_s.plane_tag, reference=JIN2026_REF),
            make_fail("humeral_head_containment_angle_jin2026_deg", "°", f, series=[ax_s.series_id], method="jin2026_axial_containment_angle", labels_used=[16, 17], plane=ax_s.plane_tag, reference=JIN2026_REF),
        ]

    u = rel[slab] @ e_ap_ax   # posterior -> anterior
    w = rel[slab] @ n_ax      # medial -> lateral (toward humeral head)

    # 1-mm binned articular profile curve along AP (most lateral point per 1 mm bin)
    u_min = float(np.min(u))
    u_max = float(np.max(u))
    if u_max - u_min < 8.0:
        f = flags_base + [f"narrow_axial_glenoid_span_{u_max - u_min:.1f}mm"]
        return [
            make_fail("glenoid_depth_mm_jin2026", "мм", f, series=[ax_s.series_id], method="jin2026_axial_concavity_depth", labels_used=[17], plane=ax_s.plane_tag, reference=JIN2026_REF),
            make_fail("humeral_head_containment_angle_jin2026_deg", "°", f, series=[ax_s.series_id], method="jin2026_axial_containment_angle", labels_used=[16, 17], plane=ax_s.plane_tag, reference=JIN2026_REF),
        ]

    bin_edges = np.arange(u_min, u_max + 1.0, 1.0)
    prof_u: list[float] = []
    prof_w: list[float] = []
    for b in range(len(bin_edges) - 1):
        m = (u >= bin_edges[b] - 0.5) & (u <= bin_edges[b + 1] + 0.5)
        if not m.any():
            continue
        prof_u.append(0.5 * (bin_edges[b] + bin_edges[b + 1]))
        prof_w.append(float(np.percentile(w[m], 90.0)))

    if len(prof_u) < 5:
        f = flags_base + ["insufficient_axial_profile_bins"]
        return [
            make_fail("glenoid_depth_mm_jin2026", "мм", f, series=[ax_s.series_id], method="jin2026_axial_concavity_depth", labels_used=[17], plane=ax_s.plane_tag, reference=JIN2026_REF),
            make_fail("humeral_head_containment_angle_jin2026_deg", "°", f, series=[ax_s.series_id], method="jin2026_axial_containment_angle", labels_used=[16, 17], plane=ax_s.plane_tag, reference=JIN2026_REF),
        ]

    pu = np.array(prof_u, dtype=np.float64)
    pw = np.array(prof_w, dtype=np.float64)
    # Anterior rim I (max u), posterior rim J (min u)
    pI_2d = np.array([pu[-1], pw[-1]], dtype=np.float64)
    pJ_2d = np.array([pu[0], pw[0]], dtype=np.float64)
    chord = pI_2d - pJ_2d
    chord_len = float(np.linalg.norm(chord))
    chord_dir = chord / max(chord_len, 1e-8)
    # Unit normal pointing medially (-w direction) behind chord l_IJ
    n_in = np.array([chord_dir[1], -chord_dir[0]], dtype=np.float64)
    if n_in[1] > 0:
        n_in = -n_in

    pts_2d = np.column_stack([pu, pw])
    signed_depth = (pts_2d - pJ_2d) @ n_in
    best_idx = int(np.argmax(signed_depth))
    depth_mm = max(0.0, float(signed_depth[best_idx]))
    deepest_2d = pts_2d[best_idx]
    t_proj = float(np.dot(deepest_2d - pJ_2d, chord_dir))
    foot_2d = pJ_2d + t_proj * chord_dir

    def _to_3d(xy: np.ndarray) -> np.ndarray:
        return cs.origin_glenoid + float(xy[0]) * e_ap_ax + float(xy[1]) * n_ax

    pI_3d = _to_3d(pI_2d)
    pJ_3d = _to_3d(pJ_2d)
    deep_3d = _to_3d(deepest_2d)
    foot_3d = _to_3d(foot_2d)

    landmarks["jin2026_depth_rim_I"] = pI_3d.tolist()
    landmarks["jin2026_depth_rim_J"] = pJ_3d.tolist()
    landmarks["jin2026_depth_deepest_pt"] = deep_3d.tolist()
    landmarks["jin2026_depth_foot_pt"] = foot_3d.tolist()

    depth_qc = qc_base
    depth_flags = list(flags_base)
    if depth_mm < 0.2:
        depth_qc = _merge_qc([depth_qc, "WARN"])
        depth_flags.append("near_flat_glenoid_concavity")

    res_depth = MeasurementResult(
        param_id="glenoid_depth_mm_jin2026",
        value=round(depth_mm, 2),
        unit="мм",
        uncertainty={"axial_chord_IJ_mm": round(chord_len, 2)},
        qc=depth_qc,
        flags=depth_flags,
        series=[ax_s.series_id],
        priority="P1",
        method="jin2026_axial_max_perp_depth_iso1mm",
        labels_used=[17],
        plane=ax_s.plane_tag,
        caveat="Глубина гленоида на аксиальном срезе (Jin et al., 2026, Fig. 2c); на толстых МРТ-срезах чувствительна к усреднению объёма. На КТ в контроле: 3.6 ± 0.9 мм",
        reference=JIN2026_REF,
    )

    # --- Fig. 2b: Humeral-head containment angle (alpha = angle G-F-H) ---
    # Project 3D head center F onto standardized axial plane (cross-check with 2D axial circle fit)
    rel_h = cs.head_center - cs.origin_glenoid
    pF_2d = np.array([float(np.dot(rel_h, e_ap_ax)), float(np.dot(rel_h, n_ax))], dtype=np.float64)
    pF_3d = _to_3d(pF_2d)

    v_fg = pI_2d - pF_2d
    v_fh = pJ_2d - pF_2d
    n_fg = float(np.linalg.norm(v_fg))
    n_fh = float(np.linalg.norm(v_fh))
    if n_fg < 5.0 or n_fh < 5.0:
        res_cont = make_fail(
            "humeral_head_containment_angle_jin2026_deg",
            "°",
            flags_base + ["degenerate_head_to_rim_rays"],
            series=[ax_s.series_id],
            method="jin2026_axial_containment_angle",
            labels_used=[16, 17],
            plane=ax_s.plane_tag,
            reference=JIN2026_REF,
        )
    else:
        cos_a = float(np.clip(np.dot(v_fg, v_fh) / (n_fg * n_fh), -1.0, 1.0))
        cont_deg = float(np.degrees(np.arccos(cos_a)))
        landmarks["jin2026_containment_F"] = pF_3d.tolist()
        landmarks["jin2026_containment_G"] = pI_3d.tolist()
        landmarks["jin2026_containment_H"] = pJ_3d.tolist()
        res_cont = MeasurementResult(
            param_id="humeral_head_containment_angle_jin2026_deg",
            value=round(cont_deg, 2),
            unit="°",
            uncertainty={"ray_FG_mm": round(n_fg, 2), "ray_FH_mm": round(n_fh, 2)},
            qc=qc_base,
            flags=list(flags_base),
            series=[ax_s.series_id],
            priority="P1",
            method="jin2026_axial_angle_GFH_iso1mm",
            labels_used=[16, 17],
            plane=ax_s.plane_tag,
            caveat="Угол охвата головки ∠GFH на аксиальном срезе (Jin et al., 2026, Fig. 2b); на КТ в контроле: 60.8 ± 2.2°",
            reference=JIN2026_REF,
        )

    return [res_depth, res_cont]


def compute_glenoid_jin2026_metrics(
    visit: VisitData,
    cs_ref: ScapularCoordSystem,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
    existing_bone_results: list[MeasurementResult],
) -> list[MeasurementResult]:
    """Compute all 6 glenohumeral morphometric parameters defined in Jin et al. (JSES 2026)."""
    by_id = {r.param_id: r for r in existing_bone_results}
    out: list[MeasurementResult] = []

    # Preferred series for 3D en-face glenoid measurements (finest spacing with labels 16 & 17)
    enface_s = select_series(
        visit,
        preferred_planes=["Sag", "Cor", "Ax"],
        preferred_seqs=["T1", "PD", "PDFS", "T2", "T2FS", "STIR"],
        required_labels=[16, 17],
        allow_other_plane=True,
    )
    if enface_s is None:
        enface_s = visit.series.get(visit.ref_series_id or "") or next(iter(visit.series.values()))
    try:
        cs_ef = cs_ref if enface_s.series_id == cs_ref.series_id else build_scapular_cs(enface_s, side=visit.side)
    except Exception:
        cs_ef = cs_ref

    # (i) Glenoid height, width, GI + (vi) Inferior 2/3 glenoid circle & D/d ratio
    out.extend(_compute_enface_metrics(enface_s, cs_ef, cfg, landmarks))

    # (iii) Glenoid version angle (A-P) — coincides with Friedman axial version (Fig. 2a)
    r_ver = by_id.get("glenoid_version_friedman_2d_deg")
    if r_ver is not None and r_ver.qc != "FAIL" and r_ver.value is not None:
        v_flags = list(r_ver.flags)
        if "ct_definition_on_mri" not in v_flags:
            v_flags.insert(0, "ct_definition_on_mri")
        out.append(MeasurementResult(
            param_id="glenoid_version_jin2026_deg",
            value=round(float(r_ver.value), 2),
            unit="°",
            uncertainty=dict(r_ver.uncertainty),
            qc=r_ver.qc,
            flags=v_flags,
            series=list(r_ver.series),
            priority="P1",
            method="jin2026_friedman_axial_alpha_minus_90",
            labels_used=[17, 2],
            plane=r_ver.plane,
            caveat="Версия гленоида по Jin et al. (2026, Fig. 2a; совпадает с Friedman, антеверсия > 0°, ретроверсия < 0°); на КТ в контроле: -1.4° (IQR -3.0°..+1.1°)",
            reference=JIN2026_REF,
        ))
    else:
        fail_f = ["ct_definition_on_mri"] + (list(r_ver.flags) if r_ver else ["friedman_version_unavailable"])
        out.append(make_fail("glenoid_version_jin2026_deg", "°", fail_f, series=list(r_ver.series) if r_ver else [], method="jin2026_friedman_axial_alpha_minus_90", labels_used=[17, 2], plane="Ax", reference=JIN2026_REF))

    # (ii) Glenoid inclination angle (S-I) — theta - 90° between l_AB (scapular spine/fossa axis) and l_C (Fig. 1b)
    # Note: on clinical shoulder MRI the medial border of the scapula (point A) is frequently outside FOV;
    # we use the validated supraspinatus fossa floor / scapular spine axis (Maurer) and explicitly flag FOV cropping.
    r_inc = by_id.get("glenoid_inclination_maurer_deg")
    if r_inc is not None and r_inc.qc != "FAIL" and r_inc.value is not None:
        i_flags = list(r_inc.flags)
        if "ct_definition_on_mri" not in i_flags:
            i_flags.insert(0, "ct_definition_on_mri")
        i_qc = r_inc.qc
        if cs_ref.scapula_medial_mm < 85.0:
            i_qc = _merge_qc([i_qc, "WARN"])
            i_flags.append("scapular_spine_surrogate_fov_cropped")
        out.append(MeasurementResult(
            param_id="glenoid_inclination_jin2026_deg",
            value=round(float(r_inc.value), 2),
            unit="°",
            uncertainty=dict(r_inc.uncertainty),
            qc=i_qc,
            flags=i_flags,
            series=list(r_inc.series),
            priority="P1",
            method="jin2026_theta_minus_90_spine_fossa_axis",
            labels_used=[17, 2],
            plane=r_inc.plane,
            caveat="Инклинация гленоида θ-90° по Jin et al. (2026, Fig. 1b; верхний наклон > 0°); при обрезке медиального края лопатки на МРТ используется ось дна надостной ямки (Maurer). На КТ в контроле: 6.0° (IQR 4.1°..7.8°)",
            reference=JIN2026_REF,
        ))
    else:
        fail_f = ["ct_definition_on_mri"] + (list(r_inc.flags) if r_inc else ["inclination_unavailable"])
        out.append(make_fail("glenoid_inclination_jin2026_deg", "°", fail_f, series=list(r_inc.series) if r_inc else [], method="jin2026_theta_minus_90_spine_fossa_axis", labels_used=[17, 2], plane="Cor", reference=JIN2026_REF))

    # (iv) Humeral-head containment angle + (v) Glenoid depth
    out.extend(_compute_axial_depth_and_containment(visit, cs_ref, cfg, landmarks))
    return out
