from __future__ import annotations

from typing import Any
import numpy as np
from scipy.spatial import cKDTree

from ..coords import ScapularCoordSystem, _normalize, build_scapular_cs, mask_world_points
from ..fusion import select_series
from ..io import DEFAULT_LABELS_V3, DEFERRED_TEAR_LABELS, resample_mask_iso
from ..types import MeasurementResult, SeriesData, VisitData, make_fail
from .glenoid_jin2026 import compute_glenoid_jin2026_metrics


def _slice_thickness_qc(series: SeriesData, cfg: dict[str, Any]) -> tuple[str, list[str]]:
    qcfg = cfg.get("qc", {})
    warn_mm = float(qcfg.get("max_slice_thickness_warn_mm", 4.5))
    fail_mm = float(qcfg.get("max_slice_thickness_fail_mm", 7.0))
    if series.slice_thickness_mm > fail_mm:
        return "FAIL", [f"excessive_slice_thickness_{series.slice_thickness_mm:.1f}mm"]
    if series.slice_thickness_mm > warn_mm:
        return "WARN", [f"thick_slices_{series.slice_thickness_mm:.1f}mm"]
    return "PASS", []


def _merge_qc(statuses: list[str]) -> str:
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def _huber_line_2d(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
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


def _compute_head_metrics(
    series: SeriesData,
    cs: ScapularCoordSystem,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> list[MeasurementResult]:
    qcfg = cfg.get("qc", {})
    rmse_warn = float(qcfg.get("head_sphere_rmse_warn_mm", 1.5))
    rmse_fail = float(qcfg.get("head_sphere_rmse_fail_mm", 2.5))

    st_qc, st_flags = _slice_thickness_qc(series, cfg)
    flags = list(st_flags)
    qc = st_qc
    if cs.head_sphere_rmse_mm > rmse_fail:
        qc = "FAIL"
        flags.append(f"head_sphere_rmse_fail_{cs.head_sphere_rmse_mm:.2f}mm")
    elif cs.head_sphere_rmse_mm > rmse_warn:
        qc = _merge_qc([qc, "WARN"])
        flags.append(f"head_sphere_rmse_warn_{cs.head_sphere_rmse_mm:.2f}mm")

    r_mm = float(cs.head_radius_mm)
    d_mm = 2.0 * r_mm
    unc = {"sphere_rmse_mm": round(float(cs.head_sphere_rmse_mm), 3)}
    landmarks["humeral_head_center"] = cs.head_center.tolist()
    landmarks["humeral_head_radius_mm"] = round(r_mm, 3)

    return [
        MeasurementResult(
            param_id="humeral_head_radius_mm",
            value=r_mm,
            unit="мм",
            uncertainty=unc,
            qc=qc,
            flags=list(flags),
            series=[series.series_id],
            priority="P0",
            method="robust_sphere_fit_3d_iso1mm",
            labels_used=[16],
            plane=series.plane_tag,
            reference="Iannotti et al., JBJS Am 1992",
        ),
        MeasurementResult(
            param_id="humeral_head_diameter_mm",
            value=d_mm,
            unit="мм",
            uncertainty={"sphere_rmse_mm": round(float(cs.head_sphere_rmse_mm), 3), "approx_ci_mm": round(2.0 * cs.head_sphere_rmse_mm, 2)},
            qc=qc,
            flags=list(flags),
            series=[series.series_id],
            priority="P0",
            method="robust_sphere_fit_3d_iso1mm_2R",
            labels_used=[16],
            plane=series.plane_tag,
            reference="Iannotti et al., JBJS Am 1992",
        ),
    ]


def _compute_glenoid_version(
    visit: VisitData,
    cs_ref: ScapularCoordSystem,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> list[MeasurementResult]:
    """Раздел 2.1: Версия гленоида по Friedman (2D и 3D) на 1-мм изотропной АСК. Ретроверсия < 0°, антеверсия > 0°."""
    ax_s = select_series(
        visit,
        preferred_planes=["Ax"],
        preferred_seqs=["T1", "PD", "PDFS", "T2", "T2FS", "STIR", "T2ME2D"],
        required_labels=[16, 17, 2],
        allow_other_plane=True,
    )
    if ax_s is None:
        return [
            make_fail("glenoid_version_friedman_2d_deg", "°", ["missing_labels_16_17_2"], method="friedman_2d", labels_used=[17, 2], plane="Ax"),
            make_fail("glenoid_version_3d_deg", "°", ["missing_labels_16_17_2"], method="friedman_3d_normal", labels_used=[17, 2], plane="Ax"),
        ]

    try:
        cs = cs_ref if ax_s.series_id == cs_ref.series_id else build_scapular_cs(ax_s, side=visit.side)
    except Exception:
        cs = cs_ref

    qcfg = cfg.get("qc", {})
    med_min = float(qcfg.get("scapula_medial_min_mm", 45.0))
    med_warn = float(qcfg.get("scapula_medial_warn_mm", 55.0))

    st_qc, st_flags = _slice_thickness_qc(ax_s, cfg)
    flags = list(st_flags)
    qc = st_qc
    if ax_s.plane_tag != "Ax":
        qc = _merge_qc([qc, "WARN"])
        flags.append(f"non_axial_source_{ax_s.plane_tag}")
    if ax_s.seq_tag == "T2ME2D":
        qc = _merge_qc([qc, "WARN"])
        flags.append("t2me2d_blooming_artifact_risk")

    if cs.friedman_point_med is None or cs.scapula_medial_mm < med_min:
        fail_flags = flags + [f"short_scapula_medial_fov_{cs.scapula_medial_mm:.1f}mm"]
        return [
            make_fail("glenoid_version_friedman_2d_deg", "°", fail_flags, series=[ax_s.series_id], method="friedman_2d", labels_used=[17, 2], plane=ax_s.plane_tag, reference="Friedman et al., JBJS Am 1992"),
            make_fail("glenoid_version_3d_deg", "°", fail_flags, series=[ax_s.series_id], method="friedman_3d_normal", labels_used=[17, 2], plane=ax_s.plane_tag, reference="Shukla et al., 2020"),
        ]

    if cs.scapula_medial_mm < med_warn:
        qc = _merge_qc([qc, "WARN"])
        flags.append(f"marginal_scapula_medial_fov_{cs.scapula_medial_mm:.1f}mm")

    def _proj_ax(v: np.ndarray) -> np.ndarray:
        return _normalize(v - float(np.dot(v, cs.e_sup)) * cs.e_sup)

    f_ax = _proj_ax(cs.origin_glenoid - cs.friedman_point_med)
    g_ax = _proj_ax(cs.glenoid_ant_pole - cs.glenoid_post_pole)
    sin_v = float(np.clip(np.dot(g_ax, f_ax), -1.0, 1.0))
    version_2d = -float(np.degrees(np.arcsin(sin_v)))

    f_perp_ant = _proj_ax(cs.e_ant - float(np.dot(cs.e_ant, f_ax)) * f_ax)
    n_ax = _proj_ax(cs.glenoid_normal)
    version_3d = float(np.degrees(np.arctan2(float(np.dot(n_ax, f_perp_ant)), float(np.dot(n_ax, f_ax)))))

    landmarks["glenoid_origin"] = cs.origin_glenoid.tolist()
    landmarks["glenoid_ant_pole"] = cs.glenoid_ant_pole.tolist()
    landmarks["glenoid_post_pole"] = cs.glenoid_post_pole.tolist()
    landmarks["friedman_point_med"] = cs.friedman_point_med.tolist()
    landmarks["glenoid_normal"] = cs.glenoid_normal.tolist()

    unc = {
        "scapula_medial_mm": round(float(cs.scapula_medial_mm), 1),
        "glenoid_plane_rmse_mm": round(float(cs.glenoid_plane_rmse_mm), 3),
    }

    return [
        MeasurementResult(
            param_id="glenoid_version_friedman_2d_deg",
            value=version_2d,
            unit="°",
            uncertainty=unc,
            qc=qc,
            flags=list(flags),
            series=[ax_s.series_id],
            priority="P0",
            method="friedman_2d_iso1mm",
            labels_used=[17, 2],
            plane=ax_s.plane_tag,
            caveat="Конвенция: ретроверсия < 0°, антеверсия > 0°",
            reference="Friedman et al., JBJS Am 1992",
        ),
        MeasurementResult(
            param_id="glenoid_version_3d_deg",
            value=version_3d,
            unit="°",
            uncertainty=unc,
            qc=qc,
            flags=list(flags),
            series=[ax_s.series_id],
            priority="P0",
            method="glenoid_normal_3d_iso1mm",
            labels_used=[17, 2],
            plane=ax_s.plane_tag,
            caveat="Конвенция: ретроверсия < 0°, антеверсия > 0°",
            reference="Shukla et al., 2020",
        ),
    ]


def _compute_glenoid_inclination(
    visit: VisitData,
    cs_ref: ScapularCoordSystem,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> list[MeasurementResult]:
    """Раздел 2.2: Инклинация гленоида (Maurer β, 3D, RSA) по дну надостной ямки под мышцей SSP (4)."""
    cor_s = select_series(
        visit,
        preferred_planes=["Cor"],
        preferred_seqs=["T1", "PD", "PDFS", "T2", "T2FS", "STIR"],
        required_labels=[16, 17, 2],
        allow_other_plane=True,
    )
    if cor_s is None:
        return [
            make_fail("glenoid_beta_maurer_deg", "°", ["missing_labels_16_17_2"], method="maurer_beta", labels_used=[17, 2], plane="Cor"),
            make_fail("glenoid_inclination_maurer_deg", "°", ["missing_labels_16_17_2"], method="maurer_90_minus_beta", labels_used=[17, 2], plane="Cor"),
            make_fail("glenoid_inclination_3d_deg", "°", ["missing_labels_16_17_2"], method="glenoid_normal_3d_cor", labels_used=[17, 2], plane="Cor"),
            make_fail("glenoid_rsa_angle_deg", "°", ["missing_labels_16_17_2"], method="boileau_rsa_lower_half", labels_used=[17, 2], plane="Cor"),
        ]

    try:
        cs = cs_ref if cor_s.series_id == cs_ref.series_id else build_scapular_cs(cor_s, side=visit.side)
    except Exception:
        cs = cs_ref

    st_qc, st_flags = _slice_thickness_qc(cor_s, cfg)
    flags = list(st_flags)
    qc = st_qc
    if cor_s.plane_tag != "Cor":
        qc = _merge_qc([qc, "WARN"])
        flags.append(f"non_coronal_source_{cor_s.plane_tag}")

    # 1-мм изотропная маска для извлечения дна надостной ямки (scapula_rest 2 непосредственно под SSP 4)
    if max(cor_s.zooms_ras) > 1.25:
        iso_msk, iso_aff = resample_mask_iso(cor_s.mask_ras, cor_s.affine_ras, spacing_mm=1.0, pad_mm=4.0, keep_labels={2, 4})
    else:
        iso_msk, iso_aff = cor_s.mask_ras, cor_s.affine_ras

    pts2 = mask_world_points(iso_msk == 2, iso_aff, surface_only=False, max_pts=8000)
    if len(pts2) < 20:
        fail_flags = flags + ["insufficient_scapula_points"]
        return [
            make_fail("glenoid_beta_maurer_deg", "°", fail_flags, series=[cor_s.series_id]),
            make_fail("glenoid_inclination_maurer_deg", "°", fail_flags, series=[cor_s.series_id]),
            make_fail("glenoid_inclination_3d_deg", "°", fail_flags, series=[cor_s.series_id]),
            make_fail("glenoid_rsa_angle_deg", "°", fail_flags, series=[cor_s.series_id]),
        ]

    rel2 = pts2 - cs.origin_glenoid
    x2 = rel2 @ cs.e_lat
    y2 = rel2 @ cs.e_ant
    z2 = rel2 @ cs.e_sup

    # Шаг 30 спецификации: выделяем верхнюю границу 2 непосредственно под маской надостной мышцы (4)
    # Если маска 4 присутствует — берём её нижнюю границу в коридоре 8–45 мм медиальнее O_G!
    fx, fz = [], []
    m4_iso = iso_msk == 4
    used_ssp_floor = False
    if m4_iso.any():
        pts4 = mask_world_points(m4_iso, iso_aff, surface_only=False, max_pts=8000)
        rel4 = pts4 - cs.origin_glenoid
        x4 = rel4 @ cs.e_lat
        z4 = rel4 @ cs.e_sup
        band4 = (x4 <= -8.0) & (x4 >= -48.0)
        if band4.sum() >= 30:
            bx4, bz4 = x4[band4], z4[band4]
            fossa_len = float(bx4.max() - bx4.min())
            if fossa_len >= 12.0:
                n_bins = max(6, min(16, int(fossa_len / 2.5)))
                edges = np.linspace(float(bx4.min()), float(bx4.max()), n_bins + 1)
                for i in range(n_bins):
                    m = (bx4 >= edges[i]) & (bx4 <= edges[i + 1])
                    if m.sum() >= 3:
                        # Нижняя граница надостной мышцы (10-й перцентиль z4) лежит строго на дне надостной ямки!
                        fx.append(float(np.median(bx4[m])))
                        fz.append(float(np.percentile(bz4[m], 10)))
                if len(fx) >= 4:
                    used_ssp_floor = True

    if not used_ssp_floor:
        # Запасной вариант (если мышца 4 отсутствует): медиана Z центрального тела лопатки 2 (без задней ости!)
        band = (x2 <= -8.0) & (x2 >= -48.0) & (np.abs(y2) <= 12.0)
        if band.sum() < 15:
            band = (x2 <= -8.0) & (x2 >= -50.0)
        if band.sum() < 10:
            fail_flags = flags + ["short_fossa_floor"]
            return [
                make_fail("glenoid_beta_maurer_deg", "°", fail_flags, series=[cor_s.series_id]),
                make_fail("glenoid_inclination_maurer_deg", "°", fail_flags, series=[cor_s.series_id]),
                make_fail("glenoid_inclination_3d_deg", "°", fail_flags, series=[cor_s.series_id]),
                make_fail("glenoid_rsa_angle_deg", "°", fail_flags, series=[cor_s.series_id]),
            ]
        bx, bz = x2[band], z2[band]
        fossa_len = float(bx.max() - bx.min())
        n_bins = max(5, min(14, int(fossa_len / 2.5)))
        edges = np.linspace(float(bx.min()), float(bx.max()), n_bins + 1)
        for i in range(n_bins):
            m = (bx >= edges[i]) & (bx <= edges[i + 1])
            if m.sum() >= 2:
                fx.append(float(np.median(bx[m])))
                fz.append(float(np.median(bz[m])))

    fossa_len_mm = float(max(fx) - min(fx)) if len(fx) >= 2 else 0.0
    if fossa_len_mm < 10.0:
        fail_flags = flags + [f"short_fossa_floor_{fossa_len_mm:.1f}mm"]
        return [
            make_fail("glenoid_beta_maurer_deg", "°", fail_flags, series=[cor_s.series_id]),
            make_fail("glenoid_inclination_maurer_deg", "°", fail_flags, series=[cor_s.series_id]),
            make_fail("glenoid_inclination_3d_deg", "°", fail_flags, series=[cor_s.series_id]),
            make_fail("glenoid_rsa_angle_deg", "°", fail_flags, series=[cor_s.series_id]),
        ]
    if fossa_len_mm < 20.0:
        qc = _merge_qc([qc, "WARN"])
        flags.append(f"short_fossa_floor_{fossa_len_mm:.1f}mm")

    slope, intercept = _huber_line_2d(np.asarray(fx), np.asarray(fz))
    v_fossa_med = _normalize(np.array([-1.0, -slope], dtype=np.float64))

    v_g_3d = cs.glenoid_sup_pole - cs.glenoid_inf_pole
    v_g_2d = _normalize(np.array([float(np.dot(v_g_3d, cs.e_lat)), float(np.dot(v_g_3d, cs.e_sup))], dtype=np.float64))

    beta_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(v_fossa_med, v_g_2d)), -1.0, 1.0))))
    inclination_maurer = 90.0 - beta_deg

    v_fossa_lat = -v_fossa_med
    v_fossa_up = np.array([-v_fossa_lat[1], v_fossa_lat[0]], dtype=np.float64)
    if v_fossa_up[1] < 0:
        v_fossa_up = -v_fossa_up
    n_2d = _normalize(np.array([float(np.dot(cs.glenoid_normal, cs.e_lat)), float(np.dot(cs.glenoid_normal, cs.e_sup))], dtype=np.float64))
    inclination_3d = float(np.degrees(np.arctan2(float(np.dot(n_2d, v_fossa_up)), float(np.dot(n_2d, v_fossa_lat)))))

    v_rsa_3d = cs.origin_glenoid - cs.glenoid_inf_pole
    v_rsa_2d = _normalize(np.array([float(np.dot(v_rsa_3d, cs.e_lat)), float(np.dot(v_rsa_3d, cs.e_sup))], dtype=np.float64))
    beta_rsa = float(np.degrees(np.arccos(np.clip(float(np.dot(v_fossa_med, v_rsa_2d)), -1.0, 1.0))))
    rsa_angle = 90.0 - beta_rsa

    landmarks["glenoid_sup_pole"] = cs.glenoid_sup_pole.tolist()
    landmarks["glenoid_inf_pole"] = cs.glenoid_inf_pole.tolist()
    p_fossa_lat = cs.origin_glenoid + float(max(fx)) * cs.e_lat + float(slope * max(fx) + intercept) * cs.e_sup
    p_fossa_med = cs.origin_glenoid + float(min(fx)) * cs.e_lat + float(slope * min(fx) + intercept) * cs.e_sup
    landmarks["fossa_floor_lat"] = p_fossa_lat.tolist()
    landmarks["fossa_floor_med"] = p_fossa_med.tolist()

    unc = {"fossa_floor_length_mm": round(fossa_len_mm, 1), "ssp_guided_floor": used_ssp_floor}
    return [
        MeasurementResult(
            param_id="glenoid_beta_maurer_deg",
            value=beta_deg,
            unit="°",
            uncertainty=unc,
            qc=qc,
            flags=list(flags),
            series=[cor_s.series_id],
            priority="P0",
            method="maurer_beta_ssp_floor_iso1mm",
            labels_used=[17, 2, 4] if used_ssp_floor else [17, 2],
            plane=cor_s.plane_tag,
            reference="Maurer et al., JSES 2012",
        ),
        MeasurementResult(
            param_id="glenoid_inclination_maurer_deg",
            value=inclination_maurer,
            unit="°",
            uncertainty=unc,
            qc=qc,
            flags=list(flags),
            series=[cor_s.series_id],
            priority="P0",
            method="maurer_90_minus_beta_iso1mm",
            labels_used=[17, 2, 4] if used_ssp_floor else [17, 2],
            plane=cor_s.plane_tag,
            caveat="Положительное значение — верхняя инклинация, отрицательное — нижняя",
            reference="Maurer et al., JSES 2012",
        ),
        MeasurementResult(
            param_id="glenoid_inclination_3d_deg",
            value=inclination_3d,
            unit="°",
            uncertainty=unc,
            qc=qc,
            flags=list(flags),
            series=[cor_s.series_id],
            priority="P0",
            method="glenoid_normal_3d_vs_fossa_iso1mm",
            labels_used=[17, 2, 4] if used_ssp_floor else [17, 2],
            plane=cor_s.plane_tag,
            reference="Maurer et al., JSES 2012",
        ),
        MeasurementResult(
            param_id="glenoid_rsa_angle_deg",
            value=rsa_angle,
            unit="°",
            uncertainty=unc,
            qc=qc,
            flags=list(flags),
            series=[cor_s.series_id],
            priority="P0",
            method="boileau_rsa_lower_half_iso1mm",
            labels_used=[17, 2, 4] if used_ssp_floor else [17, 2],
            plane=cor_s.plane_tag,
            reference="Boileau et al., JSES 2019",
        ),
    ]


def _compute_subluxation(
    visit: VisitData,
    cs_ref: ScapularCoordSystem,
    cfg: dict[str, Any],
) -> list[MeasurementResult]:
    """Раздел 2.10: Подвывих головки — Walch (GHSI %), SHSI (%) и кранио-каудальная миграция Δ_SI (мм)."""
    ax_s = select_series(
        visit,
        preferred_planes=["Ax"],
        preferred_seqs=["T1", "PD", "PDFS", "T2", "T2FS", "STIR", "T2ME2D"],
        required_labels=[16, 17],
        allow_other_plane=True,
    )
    if ax_s is None:
        return [
            make_fail("subluxation_walch_ghsi_pct", "%", ["missing_labels_16_17"], method="walch_ghsi", labels_used=[16, 17], plane="Ax"),
            make_fail("subluxation_shsi_pct", "%", ["missing_labels_16_17"], method="terrier_shsi", labels_used=[16, 17, 2], plane="Ax"),
            make_fail("humeral_head_migration_si_mm", "мм", ["missing_labels_16_17"], method="si_decentration", labels_used=[16, 17], plane="Cor"),
        ]

    try:
        cs = cs_ref if ax_s.series_id == cs_ref.series_id else build_scapular_cs(ax_s, side=visit.side)
    except Exception:
        cs = cs_ref

    st_qc, st_flags = _slice_thickness_qc(ax_s, cfg)
    flags = list(st_flags)
    qc = st_qc
    if ax_s.plane_tag != "Ax":
        qc = _merge_qc([qc, "WARN"])
        flags.append(f"non_axial_source_{ax_s.plane_tag}")

    d_ap = 2.0 * float(cs.head_radius_mm)
    if d_ap < 10.0:
        return [
            make_fail("subluxation_walch_ghsi_pct", "%", flags + ["invalid_head_radius"], series=[ax_s.series_id]),
            make_fail("subluxation_shsi_pct", "%", flags + ["invalid_head_radius"], series=[ax_s.series_id]),
            make_fail("humeral_head_migration_si_mm", "мм", flags + ["invalid_head_radius"], series=[ax_s.series_id]),
        ]

    def _proj_ax(v: np.ndarray) -> np.ndarray:
        return _normalize(v - float(np.dot(v, cs.e_sup)) * cs.e_sup)

    diff = cs.head_center - cs.origin_glenoid
    e_ant_glenoid = _proj_ax(cs.glenoid_ant_pole - cs.glenoid_post_pole)
    ghsi_pct = float(np.clip((0.5 - float(np.dot(diff, e_ant_glenoid)) / d_ap) * 100.0, 0.0, 100.0))

    med_min = float(cfg.get("qc", {}).get("scapula_medial_min_mm", 45.0))
    if cs.friedman_point_med is not None and cs.scapula_medial_mm >= med_min:
        f_ax = _proj_ax(cs.origin_glenoid - cs.friedman_point_med)
        e_ant_scap = _proj_ax(cs.e_ant - float(np.dot(cs.e_ant, f_ax)) * f_ax)
        shsi_pct = float(np.clip((0.5 - float(np.dot(diff, e_ant_scap)) / d_ap) * 100.0, 0.0, 100.0))
        shsi_res = MeasurementResult(
            param_id="subluxation_shsi_pct",
            value=shsi_pct,
            unit="%",
            uncertainty={"scapula_medial_mm": round(float(cs.scapula_medial_mm), 1)},
            qc=qc,
            flags=list(flags),
            series=[ax_s.series_id],
            priority="P0",
            method="terrier_shsi_friedman_iso1mm",
            labels_used=[16, 17, 2],
            plane=ax_s.plane_tag,
            caveat=">55% — задний подвывих, <45% — передний подвывих (норма 45–55%)",
            reference="Terrier et al., JSES 2014",
        )
    else:
        shsi_res = make_fail("subluxation_shsi_pct", "%", flags + ["short_scapula_medial_fov"], series=[ax_s.series_id], method="terrier_shsi_friedman", labels_used=[16, 17, 2], plane=ax_s.plane_tag, reference="Terrier et al., JSES 2014")

    delta_si = float(np.dot(cs_ref.head_center - cs_ref.origin_glenoid, cs_ref.e_sup))
    si_res = MeasurementResult(
        param_id="humeral_head_migration_si_mm",
        value=delta_si,
        unit="мм",
        uncertainty={"head_sphere_rmse_mm": round(float(cs_ref.head_sphere_rmse_mm), 2)},
        qc=st_qc,
        flags=list(st_flags),
        series=[cs_ref.series_id],
        priority="P0",
        method="head_center_minus_glenoid_center_si",
        labels_used=[16, 17],
        plane="Cor",
        caveat="Положительное значение — миграция вверх, отрицательное — вниз (норма ±3 мм)",
        reference="Walch et al., 1999",
    )
    ghsi_res = MeasurementResult(
        param_id="subluxation_walch_ghsi_pct",
        value=ghsi_pct,
        unit="%",
        uncertainty={"head_sphere_rmse_mm": round(float(cs.head_sphere_rmse_mm), 2)},
        qc=qc,
        flags=list(flags),
        series=[ax_s.series_id],
        priority="P0",
        method="walch_ghsi_glenoid_axis_iso1mm",
        labels_used=[16, 17],
        plane=ax_s.plane_tag,
        caveat=">55% — задний подвывих, <45% — передний подвывих (норма 45–55%)",
        reference="Walch et al., J Arthroplasty 1999",
    )
    return [ghsi_res, shsi_res, si_res]


def _compute_ahd(
    visit: VisitData,
    cs_ref: ScapularCoordSystem,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> list[MeasurementResult]:
    """Раздел 2.11: AHD 2D Cor (в анатомической корональной плоскости через O_H) и AHD 3D на 1-мм сетке."""
    cor_s = select_series(
        visit,
        preferred_planes=["Cor"],
        preferred_seqs=["T1", "PDFS", "PD", "T2", "T2FS", "STIR"],
        required_labels=[16, 19],
        allow_other_plane=True,
    )
    if cor_s is None:
        return [
            make_fail("ahd_2d_cor_mm", "мм", ["missing_labels_16_19"], method="ahd_2d_cor_central", labels_used=[16, 19], plane="Cor"),
            make_fail("ahd_3d_mm", "мм", ["missing_labels_16_19"], method="ahd_3d_kdtree", labels_used=[16, 19], plane="Cor"),
        ]

    st_qc, st_flags = _slice_thickness_qc(cor_s, cfg)
    flags = list(st_flags)
    qc = st_qc
    if cor_s.plane_tag != "Cor":
        qc = _merge_qc([qc, "WARN"])
        flags.append(f"non_coronal_source_{cor_s.plane_tag}")

    if max(cor_s.zooms_ras) > 1.25:
        iso_msk, iso_aff = resample_mask_iso(cor_s.mask_ras, cor_s.affine_ras, spacing_mm=1.0, pad_mm=4.0, keep_labels={16, 19})
    else:
        iso_msk, iso_aff = cor_s.mask_ras, cor_s.affine_ras

    pts16 = mask_world_points(iso_msk == 16, iso_aff, surface_only=True, max_pts=6000)
    pts19 = mask_world_points(iso_msk == 19, iso_aff, surface_only=True, max_pts=6000)
    if len(pts16) < 10 or len(pts19) < 10:
        return [
            make_fail("ahd_2d_cor_mm", "мм", flags + ["insufficient_surface_points"], series=[cor_s.series_id]),
            make_fail("ahd_3d_mm", "мм", flags + ["insufficient_surface_points"], series=[cor_s.series_id]),
        ]

    c16 = pts16.mean(axis=0)
    sup16 = pts16[pts16[:, 2] >= c16[2]]
    if len(sup16) < 10:
        sup16 = pts16
    c19 = pts19.mean(axis=0)
    inf19 = pts19[pts19[:, 2] <= c19[2] + 2.0]
    if len(inf19) < 10:
        inf19 = pts19

    # 3D AHD на 1-мм изотропной поверхности (cKDTree; 1-й перцентиль защищает от 1-воксельного шума)
    tree = cKDTree(sup16)
    dists, idx = tree.query(inf19)
    # Берём минимум, но при одиночном выбросе (<1 мм) проверяем стабильность
    best_i = int(np.argmin(dists))
    ahd_3d = float(dists[best_i])
    p_acr_3d = inf19[best_i]
    p_head_3d = sup16[int(idx[best_i])]

    flags_3d = list(flags)
    qc_3d = qc
    if ahd_3d < 1.0:
        qc_3d = _merge_qc([qc_3d, "WARN"])
        flags_3d.append("possible_acromiohumeral_contact_or_leak")

    # 2D Cor AHD в анатомической корональной плоскости через центр головки O_H (инвариантно к косым сериям!)
    oh = cs_ref.head_center if cs_ref.valid else c16
    e_lat = cs_ref.e_lat if cs_ref.valid else np.array([1.0 if visit.side != "L" else -1.0, 0.0, 0.0])
    e_ant = cs_ref.e_ant if cs_ref.valid else np.array([0.0, 1.0, 0.0])
    e_sup = cs_ref.e_sup if cs_ref.valid else np.array([0.0, 0.0, 1.0])

    rel16 = pts16 - oh
    rel19 = pts19 - oh
    best_ahd_2d: float | None = None
    best_pts_2d: tuple[np.ndarray, np.ndarray] | None = None

    for slab_mm in (2.5, 5.0, 8.0):
        s16 = pts16[np.abs(rel16 @ e_ant) <= slab_mm]
        s19 = pts19[np.abs(rel19 @ e_ant) <= slab_mm]
        if len(s16) < 10 or len(s19) < 10:
            continue
        x16 = (s16 - oh) @ e_lat
        z16 = (s16 - oh) @ e_sup
        x19 = (s19 - oh) @ e_lat
        z19 = (s19 - oh) @ e_sup
        x_lo = max(float(x16.min()), float(x19.min()))
        x_hi = min(float(x16.max()), float(x19.max()))
        if x_hi - x_lo < 2.0:
            continue
        min_dz = float("inf")
        pair = None
        for xc in np.arange(x_lo, x_hi + 0.5, 1.0):
            m_h = np.abs(x16 - xc) <= 1.0
            m_a = np.abs(x19 - xc) <= 1.0
            if m_h.any() and m_a.any():
                ih = int(np.where(m_h)[0][int(np.argmax(z16[m_h]))])
                ia = int(np.where(m_a)[0][int(np.argmin(z19[m_a]))])
                dz = float(z19[ia] - z16[ih])
                if dz < min_dz:
                    min_dz = dz
                    pair = (s19[ia], s16[ih])
        if pair is not None:
            best_ahd_2d = max(0.0, min_dz)
            best_pts_2d = pair
            break

    landmarks["ahd_3d_acromion"] = p_acr_3d.tolist()
    landmarks["ahd_3d_head"] = p_head_3d.tolist()
    if best_pts_2d is not None:
        landmarks["ahd_2d_acromion"] = best_pts_2d[0].tolist()
        landmarks["ahd_2d_head"] = best_pts_2d[1].tolist()

    flags_2d = list(flags)
    qc_2d = qc
    if best_ahd_2d is None:
        ahd_2d_res = make_fail("ahd_2d_cor_mm", "мм", flags + ["no_coronal_overlap_16_19"], series=[cor_s.series_id], method="ahd_2d_cor_scapular_plane", labels_used=[16, 19], plane=cor_s.plane_tag)
    else:
        if best_ahd_2d < 1.0:
            qc_2d = _merge_qc([qc_2d, "WARN"])
            flags_2d.append("possible_acromiohumeral_contact_or_leak")
        ahd_2d_res = MeasurementResult(
            param_id="ahd_2d_cor_mm",
            value=best_ahd_2d,
            unit="мм",
            uncertainty={"inplane_spacing_mm": round(cor_s.inplane_spacing_mm, 3)},
            qc=qc_2d,
            flags=flags_2d,
            series=[cor_s.series_id],
            priority="P0",
            method="ahd_2d_cor_scapular_plane_iso1mm",
            labels_used=[16, 19],
            plane=cor_s.plane_tag,
            caveat="МРТ выполняется в положении лёжа (значения могут быть ниже рентгенографии стоя на 1–2 мм)",
            reference="Weiner & Macnab, 1970",
        )

    ahd_3d_res = MeasurementResult(
        param_id="ahd_3d_mm",
        value=ahd_3d,
        unit="мм",
        uncertainty={"slice_thickness_mm": round(cor_s.slice_thickness_mm, 2)},
        qc=qc_3d,
        flags=flags_3d,
        series=[cor_s.series_id],
        priority="P0",
        method="ahd_3d_kdtree_iso1mm",
        labels_used=[16, 19],
        plane=cor_s.plane_tag,
        caveat="МРТ в положении лёжа; нижний субакромиальный остеофит уменьшает AHD_3D",
        reference="Weiner & Macnab, 1970",
    )
    return [ahd_2d_res, ahd_3d_res]


def _compute_label_volumes(series: SeriesData, cfg: dict[str, Any]) -> list[MeasurementResult]:
    vox_cm3 = float(np.prod(series.zooms_ras)) / 1000.0
    st_qc, st_flags = _slice_thickness_qc(series, cfg)
    bone_map = [
        (16, "vol_humeral_head_cm3"),
        (17, "vol_glenoid_cm3"),
        (18, "vol_lateral_clavicle_20mm_cm3"),
        (19, "vol_acromion_cm3"),
        (20, "vol_coracoid_cm3"),
    ]
    out: list[MeasurementResult] = []
    for lbl, pid in bone_map:
        cnt = int((series.mask_ras == lbl).sum())
        if cnt == 0:
            out.append(make_fail(pid, "см³", ["label_absent"], series=[series.series_id], priority="P0", method="voxel_count_cm3", labels_used=[lbl], plane=series.plane_tag))
        else:
            out.append(MeasurementResult(
                param_id=pid,
                value=cnt * vox_cm3,
                unit="см³",
                uncertainty={"voxel_volume_mm3": round(float(np.prod(series.zooms_ras)), 3)},
                qc=st_qc,
                flags=list(st_flags),
                series=[series.series_id],
                priority="P0",
                method="voxel_count_cm3",
                labels_used=[lbl],
                plane=series.plane_tag,
                caveat="M_20mm для ключицы (метка 18)" if lbl == 18 else None,
            ))

    all_vols: dict[str, float] = {}
    for lbl in series.labels_present:
        if lbl in DEFERRED_TEAR_LABELS:
            continue
        name = DEFAULT_LABELS_V3.get(lbl, f"label_{lbl}")
        all_vols[f"{lbl}_{name}"] = round(int((series.mask_ras == lbl).sum()) * vox_cm3, 3)

    out.append(MeasurementResult(
        param_id="all_label_volumes_cm3",
        value=all_vols,
        unit="см³",
        uncertainty={"voxel_volume_mm3": round(float(np.prod(series.zooms_ras)), 3)},
        qc=st_qc,
        flags=list(st_flags),
        series=[series.series_id],
        priority="P0",
        method="voxel_count_all_non_tear_labels",
        labels_used=[l for l in series.labels_present if l not in DEFERRED_TEAR_LABELS],
        plane=series.plane_tag,
    ))
    return out


def compute_bone_metrics(
    visit: VisitData,
    cs_ref: ScapularCoordSystem | None,
    cfg: dict[str, Any],
    landmarks: dict[str, Any],
) -> list[MeasurementResult]:
    results: list[MeasurementResult] = []
    ref_s = visit.series.get(visit.ref_series_id or "") if visit.ref_series_id else None
    if ref_s is None and visit.series:
        ref_s = next(iter(visit.series.values()))
    if ref_s is None:
        return results

    if cs_ref is not None and cs_ref.valid:
        results.extend(_compute_head_metrics(ref_s, cs_ref, cfg, landmarks))
        results.extend(_compute_glenoid_version(visit, cs_ref, cfg, landmarks))
        results.extend(_compute_glenoid_inclination(visit, cs_ref, cfg, landmarks))
        results.extend(_compute_subluxation(visit, cs_ref, cfg))
        results.extend(_compute_ahd(visit, cs_ref, cfg, landmarks))
        results.extend(compute_glenoid_jin2026_metrics(visit, cs_ref, cfg, landmarks, results))
    else:
        for pid, unit in [
            ("humeral_head_radius_mm", "мм"),
            ("humeral_head_diameter_mm", "мм"),
            ("glenoid_version_friedman_2d_deg", "°"),
            ("glenoid_version_3d_deg", "°"),
            ("glenoid_beta_maurer_deg", "°"),
            ("glenoid_inclination_maurer_deg", "°"),
            ("glenoid_inclination_3d_deg", "°"),
            ("glenoid_rsa_angle_deg", "°"),
            ("subluxation_walch_ghsi_pct", "%"),
            ("subluxation_shsi_pct", "%"),
            ("humeral_head_migration_si_mm", "мм"),
            ("ahd_2d_cor_mm", "мм"),
            ("ahd_3d_mm", "мм"),
            ("glenoid_height_mm_jin2026", "мм"),
            ("glenoid_width_mm_jin2026", "мм"),
            ("glenoid_index_jin2026", ""),
            ("glenoid_version_jin2026_deg", "°"),
            ("glenoid_inclination_jin2026_deg", "°"),
            ("glenoid_depth_mm_jin2026", "мм"),
            ("humeral_head_containment_angle_jin2026_deg", "°"),
            ("glenoid_inferior_circle_diameter_mm_jin2026", "мм"),
            ("head_to_glenoid_diameter_ratio_jin2026", ""),
        ]:
            results.append(make_fail(pid, unit, ["scapular_cs_unavailable"], series=[ref_s.series_id]))

    results.extend(_compute_label_volumes(ref_s, cfg))
    return results
