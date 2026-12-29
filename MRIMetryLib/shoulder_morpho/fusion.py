from __future__ import annotations

from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from .io import is_fluid_sensitive_seq
from .types import SeriesData, VisitData


def surface_points(mask: np.ndarray, affine: np.ndarray, max_pts: int = 2500) -> np.ndarray:
    if not mask.any():
        return np.zeros((0, 3), dtype=np.float64)
    er = binary_erosion(mask, iterations=1, border_value=0)
    surf = mask & (~er)
    if not surf.any():
        surf = mask
    idx = np.argwhere(surf)
    if len(idx) > max_pts:
        step = max(1, len(idx) // max_pts)
        idx = idx[::step][:max_pts]
    return nib.affines.apply_affine(affine, idx.astype(np.float64))


def icp_rigid(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    max_iter: int = 35,
    trim_frac: float = 0.8,
    max_angle_deg: float = 15.0,
) -> tuple[np.ndarray, float, float, bool]:
    """Жёсткий trimmed ICP в RAS-координатах (мм). Максимальный угол поворота по спецификации — 15°."""
    if len(src_pts) < 25 or len(dst_pts) < 25:
        return np.eye(4, dtype=np.float64), float("nan"), float("nan"), False

    tree = cKDTree(dst_pts)
    d0, _ = tree.query(src_pts)
    d_init = float(np.median(d0))

    R_tot = np.eye(3, dtype=np.float64)
    t_tot = np.zeros(3, dtype=np.float64)
    pts = src_pts.copy()

    for _ in range(max_iter):
        dists, idx = tree.query(pts)
        k = max(15, int(len(pts) * trim_frac))
        keep = np.argsort(dists)[:k]
        P = pts[keep]
        Q = dst_pts[idx[keep]]
        mu_p = P.mean(axis=0)
        mu_q = Q.mean(axis=0)
        H = (P - mu_p).T @ (Q - mu_q)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        t = mu_q - R @ mu_p
        pts = (pts @ R.T) + t
        R_tot = R @ R_tot
        t_tot = R @ t_tot + t
        if float(np.linalg.norm(t)) < 1e-3 and float(np.linalg.norm(R - np.eye(3))) < 1e-4:
            break

    d1, _ = tree.query(pts)
    d_final = float(np.median(d1))

    cos_ang = float(np.clip((np.trace(R_tot) - 1.0) / 2.0, -1.0, 1.0))
    ang_deg = float(np.degrees(np.arccos(cos_ang)))
    trans_mm = float(np.linalg.norm(t_tot))

    if ang_deg > max_angle_deg or trans_mm > 30.0 or d_final > d_init + 0.5:
        return np.eye(4, dtype=np.float64), d_init, d_init, False

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_tot
    T[:3, 3] = t_tot
    return T, d_init, d_final, True


def select_reference_series(visit: VisitData) -> SeriesData | None:
    if not visit.series:
        return None

    def _score(s: SeriesData) -> tuple[int, int, int, float]:
        has_core = int(16 in s.labels_present and 17 in s.labels_present)
        plane_prio = {"Cor": 3, "Ax": 2, "Sag": 1}.get(s.plane_tag, 0)
        seq_prio = {"T1": 3, "PD": 2, "PDFS": 2, "T2": 1, "T2FS": 1, "STIR": 1}.get(s.seq_tag, 0)
        return (has_core, plane_prio, seq_prio, -s.slice_thickness_mm)

    return max(visit.series.values(), key=_score)


def align_visit_series(visit: VisitData, cfg: dict[str, Any] | None = None) -> None:
    ref = select_reference_series(visit)
    if ref is None:
        return
    visit.ref_series_id = ref.series_id
    fcfg = (cfg or {}).get("fusion", {})
    max_iter = int(fcfg.get("icp_max_iter", 35))
    trim_frac = float(fcfg.get("icp_trim_frac", 0.8))
    max_ang = float(fcfg.get("icp_max_angle_deg", 15.0))

    ref_mask = (ref.mask_ras == 16) | (ref.mask_ras == 17)
    ref_pts = surface_points(ref_mask, ref.affine_ras, max_pts=2500)
    ref.transform_to_ref = np.eye(4, dtype=np.float64)
    ref.icp_median_init_mm = 0.0
    ref.icp_median_final_mm = 0.0
    ref.icp_applied = True

    for s in visit.series.values():
        if s.series_id == ref.series_id:
            continue
        src_mask = (s.mask_ras == 16) | (s.mask_ras == 17)
        src_pts = surface_points(src_mask, s.affine_ras, max_pts=2500)
        T, d_init, d_final, ok = icp_rigid(
            src_pts, ref_pts, max_iter=max_iter, trim_frac=trim_frac, max_angle_deg=max_ang
        )
        s.transform_to_ref = T
        s.icp_median_init_mm = d_init
        s.icp_median_final_mm = d_final
        s.icp_applied = ok


def select_series(
    visit: VisitData,
    preferred_planes: list[str],
    preferred_seqs: list[str] | None = None,
    required_labels: list[int] | None = None,
    non_fs_only: bool = False,
    fluid_fs_only: bool = False,
    allow_other_plane: bool = False,
) -> SeriesData | None:
    req = set(required_labels or [])
    cands = []
    for s in visit.series.values():
        if req and not req.issubset(set(s.labels_present)):
            continue
        if non_fs_only and (s.is_fat_suppressed_meta or s.seq_tag in ("T2ME2D", "OTHER")):
            continue
        if fluid_fs_only and not is_fluid_sensitive_seq(s.seq_tag):
            continue
        if not allow_other_plane and s.plane_tag not in preferred_planes:
            continue
        cands.append(s)

    if not cands:
        return None

    def _score(s: SeriesData) -> tuple[int, int, float, float]:
        if s.plane_tag in preferred_planes:
            plane_rank = len(preferred_planes) - preferred_planes.index(s.plane_tag)
        else:
            plane_rank = 0
        if preferred_seqs and s.seq_tag in preferred_seqs:
            seq_rank = len(preferred_seqs) - preferred_seqs.index(s.seq_tag)
        else:
            seq_rank = 0
        return (plane_rank, seq_rank, -s.slice_thickness_mm, -s.inplane_spacing_mm)

    return max(cands, key=_score)
