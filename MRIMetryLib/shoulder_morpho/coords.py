from __future__ import annotations

from dataclasses import dataclass, field
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.optimize import least_squares

from .io import resample_mask_iso
from .types import SeriesData


def _normalize(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        if fallback is not None:
            return _normalize(fallback)
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def mask_world_points(mask: np.ndarray, affine: np.ndarray, surface_only: bool = False, max_pts: int = 8000) -> np.ndarray:
    if not mask.any():
        return np.zeros((0, 3), dtype=np.float64)
    if surface_only:
        m = mask & (~binary_erosion(mask, iterations=1, border_value=0))
        if not m.any():
            m = mask
    else:
        m = mask
    idx = np.argwhere(m)
    if len(idx) > max_pts:
        step = max(1, len(idx) // max_pts)
        idx = idx[::step][:max_pts]
    return nib.affines.apply_affine(affine, idx.astype(np.float64))


def fit_plane_pca(pts: np.ndarray, ref_normal: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    if len(pts) < 3:
        raise ValueError("Need at least 3 points to fit plane")
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    normal = _normalize(vt[-1])
    if ref_normal is not None and float(np.dot(normal, ref_normal)) < 0:
        normal = -normal
    dists = (pts - center) @ normal
    rmse = float(np.sqrt(np.mean(dists ** 2)))
    return center, normal, rmse


def fit_plane_huber(pts: np.ndarray, ref_normal: np.ndarray | None = None, n_iter: int = 10) -> tuple[np.ndarray, np.ndarray, float]:
    center, normal, rmse = fit_plane_pca(pts, ref_normal=ref_normal)
    for _ in range(n_iter):
        dists = (pts - center) @ normal
        mad = float(np.median(np.abs(dists))) + 1e-3
        thresh = max(0.8, 1.8 * mad)
        w = np.where(np.abs(dists) <= thresh, 1.0, thresh / np.abs(dists))
        w_sum = float(w.sum())
        if w_sum < 1e-6:
            break
        center = (pts * w[:, None]).sum(axis=0) / w_sum
        X = (pts - center) * np.sqrt(w)[:, None]
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        normal = _normalize(vt[-1])
        if ref_normal is not None and float(np.dot(normal, ref_normal)) < 0:
            normal = -normal
    dists = (pts - center) @ normal
    rmse = float(np.sqrt(np.mean(dists ** 2)))
    return center, normal, rmse


def fit_sphere_robust(pts: np.ndarray) -> tuple[np.ndarray, float, float]:
    if len(pts) < 10:
        raise ValueError("Need at least 10 points to fit sphere")
    A = np.hstack([2.0 * pts, np.ones((len(pts), 1), dtype=np.float64)])
    b = (pts ** 2).sum(axis=1)
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        c0 = sol[:3]
        r0 = float(np.sqrt(max(sol[3] + np.dot(c0, c0), 1.0)))
    except Exception:
        c0 = pts.mean(axis=0)
        r0 = float(np.median(np.linalg.norm(pts - c0, axis=1)))
    if not np.isfinite(r0) or r0 < 5.0 or r0 > 60.0:
        c0 = pts.mean(axis=0)
        r0 = float(np.clip(np.median(np.linalg.norm(pts - c0, axis=1)), 10.0, 40.0))

    x0 = np.array([c0[0], c0[1], c0[2], r0], dtype=np.float64)

    def _res(params: np.ndarray) -> np.ndarray:
        return np.linalg.norm(pts - params[:3], axis=1) - params[3]

    res = least_squares(_res, x0, loss="soft_l1", f_scale=1.0, max_nfev=200)
    center = res.x[:3]
    radius = float(abs(res.x[3]))
    resid = np.linalg.norm(pts - center, axis=1) - radius
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return center, radius, rmse


def fit_circle_2d_robust(pts2d: np.ndarray) -> tuple[np.ndarray, float, float]:
    if len(pts2d) < 6:
        raise ValueError("Need at least 6 2D points to fit circle")
    A = np.hstack([2.0 * pts2d, np.ones((len(pts2d), 1), dtype=np.float64)])
    b = (pts2d ** 2).sum(axis=1)
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        c0 = sol[:2]
        r0 = float(np.sqrt(max(sol[2] + np.dot(c0, c0), 1.0)))
    except Exception:
        c0 = pts2d.mean(axis=0)
        r0 = float(np.median(np.linalg.norm(pts2d - c0, axis=1)))
    if not np.isfinite(r0) or r0 < 3.0 or r0 > 50.0:
        c0 = pts2d.mean(axis=0)
        r0 = float(np.clip(np.median(np.linalg.norm(pts2d - c0, axis=1)), 5.0, 30.0))

    x0 = np.array([c0[0], c0[1], r0], dtype=np.float64)

    def _res(params: np.ndarray) -> np.ndarray:
        return np.linalg.norm(pts2d - params[:2], axis=1) - params[2]

    res = least_squares(_res, x0, loss="soft_l1", f_scale=0.8, max_nfev=200)
    center = res.x[:2]
    radius = float(abs(res.x[2]))
    resid = np.linalg.norm(pts2d - center, axis=1) - radius
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return center, radius, rmse


def extract_glenoid_articular_face_iso(
    m17_iso: np.ndarray,
    aff_iso: np.ndarray,
    head_center: np.ndarray,
    e_lat: np.ndarray,
) -> np.ndarray:
    """Надёжное извлечение латеральной суставной поверхности гленоида (17) на 1-мм изотропной сетке.

    Использует внешнюю нормаль поверхности (градиент signed distance transform), чтобы выделить
    именно суставную фасетку, обращённую к головке плеча, без примеси верхней/нижней торцевых граней
    и медиальной шейки лопатки.
    """
    surf = m17_iso & (~binary_erosion(m17_iso, iterations=1, border_value=0))
    if not surf.any():
        surf = m17_iso
    idx = np.argwhere(surf)
    if len(idx) < 15:
        return nib.affines.apply_affine(aff_iso, idx.astype(np.float64))

    # Signed distance transform на 1-мм изотропной сетке -> градиент направлен наружу от кости
    sdt = distance_transform_edt(~m17_iso) - distance_transform_edt(m17_iso)
    gx, gy, gz = np.gradient(sdt)
    normals = np.column_stack([gx[idx[:, 0], idx[:, 1], idx[:, 2]],
                               gy[idx[:, 0], idx[:, 1], idx[:, 2]],
                               gz[idx[:, 0], idx[:, 1], idx[:, 2]]])
    nn = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nn, 1e-6)

    pts = nib.affines.apply_affine(aff_iso, idx.astype(np.float64))
    # Точки поверхности, чья внешняя нормаль обращена к головке плеча (n · e_lat > 0.35)
    facing = (normals @ e_lat) > 0.35
    cand = pts[facing]
    if len(cand) < 20:
        cand = pts

    # Отсекаем глубокие медиальные выступы: оставляем латеральные 5 мм фасетки
    proj = (cand - cand.mean(axis=0)) @ e_lat
    p95 = float(np.percentile(proj, 95))
    face = cand[proj >= p95 - 5.0]
    if len(face) < 15:
        face = cand

    # Отсекаем далёкие остеофиты по расстоянию до центра головки
    d = np.linalg.norm(face - head_center, axis=1)
    d_cut = float(np.percentile(d, 90))
    face_trim = face[d <= d_cut + 2.5]
    return face_trim if len(face_trim) >= 15 else face


def extract_glenoid_articular_face(
    glenoid_pts: np.ndarray,
    head_center: np.ndarray,
    e_lat: np.ndarray,
) -> np.ndarray:
    """Обратная совместимость: извлечение латеральной фасетки из облака точек."""
    if len(glenoid_pts) < 15:
        return glenoid_pts
    rel = glenoid_pts - glenoid_pts.mean(axis=0)
    proj = rel @ e_lat
    p95 = float(np.percentile(proj, 95))
    face = glenoid_pts[proj >= p95 - 4.0]
    if len(face) < 15:
        face = glenoid_pts[proj >= float(np.percentile(proj, 70))]
    d = np.linalg.norm(face - head_center, axis=1)
    d_cut = float(np.percentile(d, 90))
    face_trim = face[d <= d_cut + 2.0]
    return face_trim if len(face_trim) >= 12 else face


@dataclass
class ScapularCoordSystem:
    """Индивидуальная анатомическая система координат (АСК) лопатки (мм, RAS)."""
    valid: bool
    side: str
    origin_glenoid: np.ndarray
    glenoid_normal: np.ndarray
    glenoid_plane_rmse_mm: float
    glenoid_sup_pole: np.ndarray
    glenoid_inf_pole: np.ndarray
    glenoid_ant_pole: np.ndarray
    glenoid_post_pole: np.ndarray
    head_center: np.ndarray
    head_radius_mm: float
    head_sphere_rmse_mm: float
    e_lat: np.ndarray
    e_ant: np.ndarray
    e_sup: np.ndarray
    friedman_point_med: np.ndarray | None
    friedman_axis: np.ndarray
    scapula_medial_mm: float
    series_id: str
    warnings: list[str] = field(default_factory=list)


def build_scapular_cs(series: SeriesData, side: str = "R") -> ScapularCoordSystem:
    m16_raw = series.mask_ras == 16
    m17_raw = series.mask_ras == 17
    warnings: list[str] = []

    if not m16_raw.any() or not m17_raw.any():
        raise ValueError("Cannot build scapular CS: humeral head (16) or glenoid (17) mask missing")

    # Ресэмплинг костных масок (2, 16, 17) на 1.0 мм изотропную сетку (Раздел 1.2)
    # Устраняет анизотропное смещение поверхности на толстых срезах (3.5–5.2 мм)
    if max(series.zooms_ras) > 1.25:
        iso_msk, iso_aff = resample_mask_iso(series.mask_ras, series.affine_ras, spacing_mm=1.0, pad_mm=4.0, keep_labels={2, 16, 17})
    else:
        iso_msk, iso_aff = series.mask_ras, series.affine_ras

    m16 = iso_msk == 16
    m17 = iso_msk == 17
    m2 = iso_msk == 2
    if not m16.any() or not m17.any():
        raise ValueError("Resampled bone masks 16/17 empty")

    pts16_surf = mask_world_points(m16, iso_aff, surface_only=True, max_pts=6000)
    c16_raw = pts16_surf.mean(axis=0)
    c17_raw = mask_world_points(m17, iso_aff, surface_only=False, max_pts=3000).mean(axis=0)

    e_lat_raw = _normalize(c16_raw - c17_raw, fallback=np.array([1.0 if side == "R" else -1.0, 0.0, 0.0]))

    # Аппроксимация сферы головки плеча по суставному куполу (исключаем нижние 28% у хирургической шейки)
    z_min, z_max = float(pts16_surf[:, 2].min()), float(pts16_surf[:, 2].max())
    z_cut = z_min + 0.28 * (z_max - z_min)
    dome_pts = pts16_surf[pts16_surf[:, 2] >= z_cut]
    if len(dome_pts) < 40:
        dome_pts = pts16_surf
    c_dome = dome_pts.mean(axis=0)
    art_mask = ((dome_pts - c_dome) @ (-e_lat_raw) > -0.25 * (z_max - z_min)) | ((dome_pts[:, 2] - c_dome[2]) > 0)
    fit_pts16 = dome_pts[art_mask] if art_mask.sum() >= 40 else dome_pts
    head_center, head_radius, head_rmse = fit_sphere_robust(fit_pts16)
    if head_rmse > 2.5:
        warnings.append(f"head_sphere_rmse_high:{head_rmse:.2f}")

    e_lat = _normalize(head_center - c17_raw, fallback=e_lat_raw)

    # Извлечение суставной поверхности гленоида по внешним нормалям на 1-мм изотропной сетке
    face_pts = extract_glenoid_articular_face_iso(m17, iso_aff, head_center, e_lat)
    origin_g, n_g, g_rmse = fit_plane_huber(face_pts, ref_normal=e_lat)

    # Ортонормированный базис АСК лопатки
    world_sup = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    world_ant = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_sup = _normalize(world_sup - np.dot(world_sup, e_lat) * e_lat, fallback=world_sup)
    e_ant = _normalize(np.cross(e_sup, e_lat))
    if np.dot(e_ant, world_ant) < 0:
        e_ant = -e_ant
    e_lat = _normalize(e_lat - np.dot(e_lat, e_sup) * e_sup - np.dot(e_lat, e_ant) * e_ant, fallback=e_lat)

    # Полюсы гленоида (устойчивые центроиды 95-го / 5-го перцентилей фасетки)
    rel_f = face_pts - origin_g
    proj_s = rel_f @ e_sup
    proj_a = rel_f @ e_ant
    g_sup = face_pts[proj_s >= np.percentile(proj_s, 95)].mean(axis=0)
    g_inf = face_pts[proj_s <= np.percentile(proj_s, 5)].mean(axis=0)
    g_ant = face_pts[proj_a >= np.percentile(proj_a, 95)].mean(axis=0)
    g_post = face_pts[proj_a <= np.percentile(proj_a, 5)].mean(axis=0)

    # Медиальная точка Friedman (P_M) на уровне середины гленоида (|Δz| <= 12 мм) в теле лопатки (2)
    friedman_pt: np.ndarray | None = None
    scap_med_mm = 0.0
    if m2.any():
        pts2 = mask_world_points(m2, iso_aff, surface_only=False, max_pts=6000)
        if len(pts2) >= 20:
            rel2 = pts2 - origin_g
            z_off = np.abs(rel2 @ e_sup)
            mid_slab = pts2[z_off <= 12.0]
            if len(mid_slab) < 20:
                mid_slab = pts2[z_off <= 20.0]
            if len(mid_slab) < 15:
                mid_slab = pts2
            lat_proj = (mid_slab - origin_g) @ e_lat
            # Центроид наиболее медиальных 10% точек тела лопатки (устойчив к 1-воксельному шуму)
            q10 = float(np.percentile(lat_proj, 10))
            med_pts = mid_slab[lat_proj <= q10]
            friedman_pt = med_pts.mean(axis=0)
            scap_med_mm = float(np.linalg.norm((origin_g - friedman_pt) - np.dot(origin_g - friedman_pt, e_sup) * e_sup))

    if friedman_pt is not None and scap_med_mm > 5.0:
        f_vec = origin_g - friedman_pt
        f_ax = _normalize(f_vec - np.dot(f_vec, e_sup) * e_sup, fallback=e_lat)
    else:
        f_ax = e_lat.copy()

    return ScapularCoordSystem(
        valid=True,
        side=side,
        origin_glenoid=origin_g,
        glenoid_normal=n_g,
        glenoid_plane_rmse_mm=g_rmse,
        glenoid_sup_pole=g_sup,
        glenoid_inf_pole=g_inf,
        glenoid_ant_pole=g_ant,
        glenoid_post_pole=g_post,
        head_center=head_center,
        head_radius_mm=head_radius,
        head_sphere_rmse_mm=head_rmse,
        e_lat=e_lat,
        e_ant=e_ant,
        e_sup=e_sup,
        friedman_point_med=friedman_pt,
        friedman_axis=f_ax,
        scapula_medial_mm=scap_med_mm,
        series_id=series.series_id,
        warnings=warnings,
    )
