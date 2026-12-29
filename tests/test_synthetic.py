from __future__ import annotations

import sys
from pathlib import Path
_LIB = Path(__file__).resolve().parent.parent / 'MRIMetryLib'
if str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))


import numpy as np
import pytest

from shoulder_morpho.config import load_config
from shoulder_morpho.coords import build_scapular_cs, fit_plane_pca, fit_sphere_robust
from shoulder_morpho.modules.bones import compute_bone_metrics
from shoulder_morpho.modules.acromion import compute_acromion_metrics
from shoulder_morpho.modules.muscles import compute_muscle_metrics
from shoulder_morpho.modules.report import generate_draft_report_ru
from shoulder_morpho.types import MeasurementResult, SeriesData, VisitData, make_fail


def _make_synthetic_visit(
    side: str = "R",
    head_radius: float = 24.0,
    version_deg: float = -10.0,
    ahd_mm: float = 8.0,
    seq_tag: str = "T1",
    fat_val: float = 900.0,
    musc_val: float = 200.0,
    ssp_val: float = 220.0,
) -> VisitData:
    """Синтетический 3D-фантом плеча в RAS (1 мм изотропный) с известными геометрическими параметрами."""
    shape = (140, 110, 110)
    aff = np.eye(4, dtype=np.float64)
    aff[:3, 3] = [-70.0, -55.0, -55.0]  # мир: x in [-70, 69], y in [-55, 54], z in [-55, 54]

    xg, yg, zg = np.meshgrid(
        np.arange(shape[0]) - 70.0,
        np.arange(shape[1]) - 55.0,
        np.arange(shape[2]) - 55.0,
        indexing="ij",
    )
    s = 1.0 if side == "R" else -1.0  # латеральное направление (+X для R, -X для L)

    msk = np.zeros(shape, dtype=np.uint8)
    img = np.full(shape, 40.0, dtype=np.float32)

    # 1. Головка плечевой кости (16): сфера радиуса head_radius с центром (s*28, 0, 0), обрезана снизу
    oh = np.array([s * 28.0, 0.0, 0.0])
    dist_h = np.sqrt((xg - oh[0]) ** 2 + (yg - oh[1]) ** 2 + (zg - oh[2]) ** 2)
    m16 = (dist_h <= head_radius) & (zg >= -head_radius * 0.72)
    msk[m16] = 16

    # 2. Гленоид (17): плоская пластина около O_G = (0, 0, 0) с заданной версией version_deg
    # Ретроверсия < 0° => нормаль n_G наклонена кзади (-Y): n_G = (s*cos(v), sin(v), 0)
    rad_v = np.radians(version_deg)
    n_g = np.array([s * np.cos(rad_v), np.sin(rad_v), 0.0])
    # Вектор вдоль поверхности гленоида в аксиальной плоскости (G_P -> G_A)
    g_ant = np.array([-s * np.sin(rad_v), np.cos(rad_v), 0.0])
    # Координаты в локальной системе гленоида
    d_norm = xg * n_g[0] + yg * n_g[1]
    d_ap = xg * g_ant[0] + yg * g_ant[1]
    # Пластина толщиной 5 мм медиальнее суставной поверхности (d_norm in [-5, 0])
    m17 = (d_norm <= 0.0) & (d_norm >= -5.0) & (np.abs(d_ap) <= 13.0) & (np.abs(zg) <= 17.0)
    msk[m17] = 17

    # 3. Тело лопатки (2): простирается медиально от -5 до -62 мм по s*X
    x_lat = s * xg
    m2 = (x_lat <= -5.0) & (x_lat >= -62.0) & (np.abs(yg) <= 4.0) & (zg >= -30.0) & (zg <= 12.0)
    msk[m2] = 2

    # 4. Акромион (19): пластина выше головки на заданном AHD (верхняя точка головки z = head_radius)
    z_acr_bot = head_radius + ahd_mm
    m19 = (x_lat >= -20.0) & (x_lat <= 35.0) & (np.abs(yg) <= 16.0) & (zg >= z_acr_bot) & (zg <= z_acr_bot + 7.0)
    msk[m19] = 19

    # 5. Ключица M_20mm (18) и клювовидный отросток (20)
    m18 = (x_lat >= -15.0) & (x_lat <= 5.0) & (yg >= 6.0) & (yg <= 18.0) & (zg >= z_acr_bot + 2.0) & (zg <= z_acr_bot + 10.0)
    msk[m18] = 18
    m20 = (x_lat >= -15.0) & (x_lat <= 5.0) & (yg >= 14.0) & (yg <= 26.0) & (zg >= 5.0) & (zg <= 18.0)
    msk[m20] = 20

    # 6. Мышцы (4 SSP, 5 ISP, 6 SSC, 7 Deltoid, 14 TM)
    m4 = (x_lat <= -8.0) & (x_lat >= -50.0) & (np.abs(yg) <= 12.0) & (zg >= 13.0) & (zg <= 28.0)
    m5 = (x_lat <= -8.0) & (x_lat >= -50.0) & (yg >= -22.0) & (yg <= -5.0) & (zg >= -20.0) & (zg <= 8.0)
    m6 = (x_lat <= -8.0) & (x_lat >= -50.0) & (yg >= 5.0) & (yg <= 22.0) & (zg >= -20.0) & (zg <= 8.0)
    m14 = (x_lat <= -8.0) & (x_lat >= -45.0) & (yg >= -20.0) & (yg <= -6.0) & (zg >= -30.0) & (zg <= -21.0)
    m7 = (x_lat >= 54.0) & (x_lat <= 64.0) & (np.abs(yg) <= 20.0) & (zg >= -25.0) & (zg <= 25.0)
    msk[m4] = 4
    msk[m5] = 5
    msk[m6] = 6
    msk[m14] = 14
    msk[m7] = 7

    # Сигнал T1: мышцы = musc_val, SSP = ssp_val, подкожный жир снаружи от дельтовидной = fat_val
    img[msk == 7] = musc_val
    img[msk == 4] = ssp_val
    img[msk == 5] = musc_val
    img[msk == 6] = musc_val
    img[msk == 14] = musc_val
    subcut = (x_lat > 64.0) & (x_lat <= 69.0) & (np.abs(yg) <= 25.0) & (np.abs(zg) <= 25.0)
    img[subcut] = fat_val

    is_fs = seq_tag in ("PDFS", "T2FS", "STIR", "T1FS")
    sd = SeriesData(
        series_id=f"SYNTH__{seq_tag}_Cor",
        visit_id="SYNTH",
        seq_tag=seq_tag,
        plane_tag="Cor",
        filename_plane_tag="Cor",
        image_ras=img,
        mask_ras=msk,
        affine_ras=aff,
        zooms_ras=(1.0, 1.0, 1.0),
        through_plane_axis=1,
        slice_thickness_mm=1.0,
        inplane_spacing_mm=1.0,
        is_fat_suppressed_meta=is_fs,
        labels_present=sorted(int(x) for x in np.unique(msk) if x > 0),
    )
    return VisitData(visit_id="SYNTH", side=side, series={sd.series_id: sd}, ref_series_id=sd.series_id)


def test_sphere_and_plane_fits():
    rng = np.random.default_rng(42)
    # Сфера R = 25.0 мм с центром (10, -5, 3)
    phi = rng.uniform(0, 2 * np.pi, 1500)
    costh = rng.uniform(-1, 1, 1500)
    sinth = np.sqrt(1 - costh ** 2)
    pts = np.column_stack([sinth * np.cos(phi), sinth * np.sin(phi), costh]) * 25.0 + np.array([10.0, -5.0, 3.0])
    c, r, rmse = fit_sphere_robust(pts)
    assert abs(r - 25.0) < 0.05
    assert np.linalg.norm(c - np.array([10.0, -5.0, 3.0])) < 0.05
    assert rmse < 0.05

    # Плоскость z = 2.0
    xy = rng.uniform(-10, 10, (200, 2))
    pl = np.column_stack([xy, np.full(200, 2.0)])
    _, n, prmse = fit_plane_pca(pl, ref_normal=np.array([0.0, 0.0, 1.0]))
    assert np.allclose(n, [0.0, 0.0, 1.0], atol=1e-5)
    assert prmse < 1e-5


@pytest.mark.parametrize("side", ["R", "L"])
def test_synthetic_phantom_lr_mirroring(side: str):
    cfg = load_config()
    visit = _make_synthetic_visit(side=side, head_radius=24.0, version_deg=-10.0, ahd_mm=8.0, seq_tag="T1")
    ref_s = next(iter(visit.series.values()))
    cs = build_scapular_cs(ref_s, side=side)
    assert cs.valid

    landmarks = {}
    bone_res = compute_bone_metrics(visit, cs, cfg, landmarks)
    by_id = {r.param_id: r for r in bone_res}

    # Диаметр головки ~ 48 мм (R = 24 мм)
    assert by_id["humeral_head_radius_mm"].qc == "PASS"
    assert abs(by_id["humeral_head_radius_mm"].value - 24.0) < 1.2
    assert abs(by_id["humeral_head_diameter_mm"].value - 48.0) < 2.4

    # Версия гленоида: задана ретроверсия -10° (знак < 0 одинаков для R и L!)
    assert by_id["glenoid_version_friedman_2d_deg"].qc != "FAIL"
    assert by_id["glenoid_version_friedman_2d_deg"].value < -5.0
    assert abs(by_id["glenoid_version_friedman_2d_deg"].value - (-10.0)) < 3.5

    # AHD 2D и 3D ~ 8 мм
    assert by_id["ahd_2d_cor_mm"].qc == "PASS"
    assert abs(by_id["ahd_2d_cor_mm"].value - 8.0) < 1.5
    assert abs(by_id["ahd_3d_mm"].value - 8.0) < 1.5

    # Центрированная по оси Friedman головка при -10° ретроверсии: SHSI ~ 50%, Walch ~ 40-45%
    assert abs(by_id["subluxation_shsi_pct"].value - 50.0) < 5.0
    assert 35.0 <= by_id["subluxation_walch_ghsi_pct"].value <= 50.0


def test_fail_is_always_null_never_zero():
    r = MeasurementResult(param_id="test_metric", value=0.0, unit="мм", qc="FAIL", flags=["test_fail"])
    assert r.value is None
    r2 = make_fail("test_metric_2", "°", ["missing"])
    assert r2.value is None
    assert r2.qc == "FAIL"


def test_empty_mask_returns_fail_null():
    cfg = load_config()
    empty = np.zeros((32, 32, 32), dtype=np.uint8)
    img = np.ones((32, 32, 32), dtype=np.float32) * 100.0
    sd = SeriesData(
        series_id="EMPTY__T1_Cor",
        visit_id="EMPTY",
        seq_tag="T1",
        plane_tag="Cor",
        filename_plane_tag="Cor",
        image_ras=img,
        mask_ras=empty,
        affine_ras=np.eye(4),
        zooms_ras=(1.0, 1.0, 1.0),
        through_plane_axis=1,
        slice_thickness_mm=1.0,
        inplane_spacing_mm=1.0,
        is_fat_suppressed_meta=False,
        labels_present=[],
    )
    visit = VisitData(visit_id="EMPTY", side="R", series={sd.series_id: sd}, ref_series_id=sd.series_id)
    lm = {}
    res = compute_bone_metrics(visit, None, cfg, lm) + compute_acromion_metrics(visit, None, cfg, lm) + compute_muscle_metrics(visit, None, cfg, lm)
    for r in res:
        if r.param_id == "all_label_volumes_cm3":
            assert r.value == {}
        else:
            assert r.qc == "FAIL"
            assert r.value is None

    # Черновик заключения не должен падать на пустой маске
    txt = generate_draft_report_ru(visit, res)
    assert "[ЧЕРНОВИК — ТРЕБУЕТ ПРОВЕРКИ ВРАЧОМ]" in txt


def test_goutallier_forbidden_on_fat_suppressed():
    cfg = load_config()
    visit_fs = _make_synthetic_visit(side="R", seq_tag="PDFS", fat_val=150.0, musc_val=200.0)
    lm = {}
    res = compute_muscle_metrics(visit_fs, None, cfg, lm)
    by_id = {r.param_id: r for r in res}
    assert by_id["goutallier_proxy_ssp"].qc == "FAIL"
    assert by_id["goutallier_proxy_ssp"].value is None
    assert by_id["gfdi_3muscle"].qc == "FAIL"
    assert by_id["gfdi_3muscle"].value is None


def test_oblique_plane_detection_48deg():
    """Регрессионный тест: косые серии под углом 48° не должны путать Sag и Cor."""
    from shoulder_morpho.io import determine_anatomical_plane
    ang = np.radians(48.0)
    aff = np.eye(4, dtype=np.float64)
    aff[:3, 0] = [-np.sin(ang), np.cos(ang), 0.0]
    aff[:3, 1] = [0.0, 0.0, 1.0]
    aff[:3, 2] = [4.0 * np.cos(ang), 4.0 * np.sin(ang), 0.0]

    # Вектор 17->16 лежит вдоль axis 0 (в плоскости среза), нормаль axis 2 перпендикулярна e_lat => Cor
    msk_cor = np.zeros((40, 40, 20), dtype=np.uint8)
    msk_cor[25:32, 20:26, 8:14] = 16
    msk_cor[12:16, 15:21, 8:14] = 17
    assert determine_anatomical_plane(aff, 2, msk_cor, "Unk") == "Cor"

    # Вектор 17->16 лежит вдоль axis 2 (нормаль к срезу параллельна e_lat) => Sag
    msk_sag = np.zeros((20, 20, 40), dtype=np.uint8)
    msk_sag[8:12, 8:12, 28:34] = 16
    msk_sag[8:12, 8:12, 10:15] = 17
    assert determine_anatomical_plane(aff, 2, msk_sag, "Unk") == "Sag"


def test_mpr_y_view_fallback_marks_warn():
    """Регрессионный тест: при отсутствии нативной Sag-серии Y-срез строится через MPR с флагом WARN."""
    cfg = load_config()
    visit = _make_synthetic_visit(side="R", head_radius=24.0, version_deg=-5.0, ahd_mm=8.0, seq_tag="T1")
    sd = next(iter(visit.series.values()))
    xg, yg, zg = np.meshgrid(np.arange(140) - 70.0, np.arange(110) - 55.0, np.arange(110) - 55.0, indexing="ij")
    spine = (xg >= -40) & (xg <= -18) & (yg >= -18) & (yg <= -1) & (zg >= 6) & (zg <= 22)
    cor_b = (xg >= -40) & (xg <= -18) & (yg >= 1) & (yg <= 18) & (zg >= 6) & (zg <= 22)
    sd.mask_ras[spine] = 2
    sd.mask_ras[cor_b] = 20
    sd.labels_present = sorted(int(x) for x in np.unique(sd.mask_ras) if x > 0)
    cs = build_scapular_cs(sd, side="R")
    res = compute_muscle_metrics(visit, cs, cfg, {})
    by_id = {r.param_id: r for r in res}
    assert by_id["tangent_sign_zanetti"].qc == "WARN"
    assert any("mpr_reformat_y_view" in f for f in by_id["tangent_sign_zanetti"].flags)
    assert by_id["thomazeau_occupation_ratio"].value is not None


def test_acromion_pca_mpr_continuous_metrics():
    """Регрессионный тест v1.2: косо-сагиттальные MPR-реформаты вдоль оси акромиона, непрерывные метрики и ориентиры."""
    from shoulder_morpho.modules.acromion import compute_acromion_metrics
    cfg = load_config()
    visit = _make_synthetic_visit(side="R", head_radius=24.0, version_deg=-5.0, ahd_mm=8.0, seq_tag="T1")
    sd = next(iter(visit.series.values()))
    cs = build_scapular_cs(sd, side="R")
    lms = {}
    res = compute_acromion_metrics(visit, cs, cfg, lms)
    by_id = {r.param_id: r for r in res}
    for pid in (
        "bigliani_type",
        "acromial_slope_deg",
        "acromial_concavity_depth_mm",
        "acromial_curvature_1_per_m",
        "acromial_anterior_hook_angle_deg",
    ):
        assert pid in by_id, f"Missing {pid}"
        assert by_id[pid].value is not None, f"{pid} is None"
        assert "mpr_reformat_acromion_axis" in by_id[pid].flags
    for k in ("acromion_axis_post", "acromion_axis_ant", "acromion_reformat_center", "acromion_reformat_normal"):
        assert k in lms and len(lms[k]) == 3


def test_acromion_multiplane_fusion_flag():
    """Регрессионный тест v1.2: при >= 2 толстосрезовых сериях с меткой 19 включается многоплоскостное слияние."""
    import copy
    from shoulder_morpho.modules.acromion import _build_acromion_iso_mask
    visit = _make_synthetic_visit(side="R", head_radius=24.0, version_deg=-5.0, ahd_mm=8.0, seq_tag="T1")
    sd1 = next(iter(visit.series.values()))
    sd1.zooms_ras = (0.5, 0.5, 4.0)
    sd2 = copy.deepcopy(sd1)
    sd2.series_id = "synth_sag"
    sd2.plane_tag = "Sag"
    sd2.zooms_ras = (4.0, 0.5, 0.5)
    visit.series["synth_sag"] = sd2
    _, _, used_sids, src_plane, src_flags = _build_acromion_iso_mask(visit)
    assert len(used_sids) == 2
    assert src_plane == "MPR_fused"
    assert "acromion_multiplane_fused_iso1mm" in src_flags


def test_jin2026_concave_glenoid_phantom():
    """Синтетический фантом с вогнутым гленоидом с известными h=34 мм, w=26 мм, depth=3.5 мм, D=48 мм."""
    shape = (140, 110, 110)
    aff = np.eye(4, dtype=np.float64)
    aff[:3, 3] = [-70.0, -55.0, -55.0]
    xg, yg, zg = np.meshgrid(
        np.arange(shape[0]) - 70.0,
        np.arange(shape[1]) - 55.0,
        np.arange(shape[2]) - 55.0,
        indexing="ij",
    )
    msk = np.zeros(shape, dtype=np.uint8)
    img = np.full(shape, 40.0, dtype=np.float32)

    # Humeral head (16): R=24 mm centered at (26, 0, 0) => D=48 mm
    oh = np.array([26.0, 0.0, 0.0])
    dist_h = np.sqrt((xg - oh[0]) ** 2 + yg ** 2 + zg ** 2)
    msk[(dist_h <= 24.0) & (zg >= -18.0)] = 16

    # Concave glenoid (17): pear-like/elliptical en-face h=34 mm (z in [-17, 17]), w=26 mm (y in [-13, 13]),
    # inferior 2/3 circular radius = 13 mm (d=26 mm), axial parabolic concavity depth = 3.5 mm
    # x_art(y) = 3.5 * (y / 13)^2 - 3.5  => at rim |y|=13: x=0; at center y=0: x=-3.5 (depth = 3.5 mm)
    x_art = 3.5 * np.minimum(1.0, (yg / 13.0) ** 2) - 3.5
    in_inf = (zg <= 4.0) & (yg ** 2 + (zg + 4.0) ** 2 <= 13.0 ** 2)
    in_sup = (zg > 4.0) & ((yg / 10.0) ** 2 + ((zg - 4.0) / 13.0) ** 2 <= 1.0)
    m17 = (in_inf | in_sup) & (xg <= x_art) & (xg >= x_art - 5.0)
    msk[m17 & (msk == 0)] = 17

    # Scapula body (2) extending medially to x = -62 mm
    m2 = (xg <= -5.0) & (xg >= -62.0) & (np.abs(yg) <= 4.0) & (zg >= -28.0) & (zg <= 12.0)
    msk[m2 & (msk == 0)] = 2

    sd = SeriesData(
        series_id="SYNTH_JIN2026__T1_Ax",
        visit_id="SYNTH_JIN2026",
        seq_tag="T1",
        plane_tag="Ax",
        filename_plane_tag="Ax",
        image_ras=img,
        mask_ras=msk,
        affine_ras=aff,
        zooms_ras=(1.0, 1.0, 1.0),
        through_plane_axis=2,
        slice_thickness_mm=1.0,
        inplane_spacing_mm=1.0,
        is_fat_suppressed_meta=False,
        labels_present=sorted(int(x) for x in np.unique(msk) if x > 0),
    )
    visit = VisitData(visit_id="SYNTH_JIN2026", side="R", series={sd.series_id: sd}, ref_series_id=sd.series_id)
    cfg = load_config()
    cs = build_scapular_cs(sd, side="R")
    landmarks = {}
    res = compute_bone_metrics(visit, cs, cfg, landmarks)
    by_id = {r.param_id: r for r in res}

    # Height ~ 34 mm, Width ~ 26 mm, GI ~ 34/26 = 1.308
    assert abs(by_id["glenoid_height_mm_jin2026"].value - 34.0) < 2.0
    assert abs(by_id["glenoid_width_mm_jin2026"].value - 26.0) < 2.0
    assert abs(by_id["glenoid_index_jin2026"].value - (34.0 / 26.0)) < 0.12
    assert "ct_definition_on_mri" in by_id["glenoid_index_jin2026"].flags

    # Concave depth ~ 3.5 mm
    assert abs(by_id["glenoid_depth_mm_jin2026"].value - 3.5) < 1.0

    # Containment angle: F=(26,0), G=(0,+13), H=(0,-13) => 2 * atan(13/26) = 53.13 deg
    expected_alpha = float(np.degrees(2.0 * np.arctan(np.sqrt(13.0**2 - 4.0**2) / 26.33)))
    assert abs(by_id["humeral_head_containment_angle_jin2026_deg"].value - expected_alpha) < 4.0

    # Inferior 2/3 circle diameter ~ 26 mm, D/d ~ 48/26 = 1.846
    assert abs(by_id["glenoid_inferior_circle_diameter_mm_jin2026"].value - 26.0) < 2.0
    assert abs(by_id["head_to_glenoid_diameter_ratio_jin2026"].value - (48.0 / 26.0)) < 0.15

    # Version ~ 0 deg
    assert abs(by_id["glenoid_version_jin2026_deg"].value) < 3.5

    # Landmarks populated for Markups
    for k in ("jin2026_height_sup", "jin2026_width_ant", "jin2026_depth_deepest_pt", "jin2026_containment_F"):
        assert k in landmarks
