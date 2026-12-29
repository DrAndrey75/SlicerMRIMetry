from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from ..coords import ScapularCoordSystem
from ..fusion import select_series
from ..types import MeasurementResult, SeriesData, VisitData


def _world_to_vox(pt: list[float] | np.ndarray, affine: np.ndarray) -> np.ndarray:
    return nib.affines.apply_affine(np.linalg.inv(affine), np.asarray(pt, dtype=np.float64))


def _norm_img(sl: np.ndarray) -> np.ndarray:
    pos = sl[sl > 0]
    if len(pos) < 10:
        return np.zeros_like(sl, dtype=np.float32)
    lo, hi = np.percentile(pos, [2, 98])
    if hi <= lo:
        return np.zeros_like(sl, dtype=np.float32)
    return np.clip((sl - lo) / (hi - lo), 0.0, 1.0)


def save_qc_images(
    visit: VisitData,
    cs_ref: ScapularCoordSystem | None,
    results: list[MeasurementResult],
    landmarks: dict[str, Any],
    out_dir: Path,
) -> list[str]:
    """Сохранить QC-изображения (PNG) с наложенными масками и ориентирами."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {r.param_id: r for r in results}
    saved: list[str] = []

    # 1. Аксиальный QC-срез (версия гленоида + подвывих)
    ax_s = select_series(visit, ["Ax"], required_labels=[16, 17], allow_other_plane=True)
    if ax_s is not None and "glenoid_origin" in landmarks:
        v_og = _world_to_vox(landmarks["glenoid_origin"], ax_s.affine_ras)
        zi = int(np.clip(round(float(v_og[2])), 0, ax_s.image_ras.shape[2] - 1))
        fig, ax = plt.subplots(figsize=(6, 6), dpi=130)
        ax.imshow(_norm_img(ax_s.image_ras[:, :, zi]).T, cmap="gray", origin="lower")
        m16 = ax_s.mask_ras[:, :, zi] == 16
        m17 = ax_s.mask_ras[:, :, zi] == 17
        m2 = ax_s.mask_ras[:, :, zi] == 2
        if m16.any():
            ax.contour(m16.T, levels=[0.5], colors=["#00e5ff"], linewidths=1.0)
        if m17.any():
            ax.contour(m17.T, levels=[0.5], colors=["#ffeb3b"], linewidths=1.2)
        if m2.any():
            ax.contour(m2.T, levels=[0.5], colors=["#4caf50"], linewidths=0.8)
        if "friedman_point_med" in landmarks:
            v_pm = _world_to_vox(landmarks["friedman_point_med"], ax_s.affine_ras)
            ax.plot([v_pm[0], v_og[0]], [v_pm[1], v_og[1]], "r-", linewidth=1.8, label="Линия Friedman")
        if "glenoid_ant_pole" in landmarks and "glenoid_post_pole" in landmarks:
            va = _world_to_vox(landmarks["glenoid_ant_pole"], ax_s.affine_ras)
            vp = _world_to_vox(landmarks["glenoid_post_pole"], ax_s.affine_ras)
            ax.plot([vp[0], va[0]], [vp[1], va[1]], "y-", linewidth=1.8, label="Линия гленоида")
        if "humeral_head_center" in landmarks:
            vh = _world_to_vox(landmarks["humeral_head_center"], ax_s.affine_ras)
            ax.plot(vh[0], vh[1], "co", markersize=5, label="Центр головки")
        rv = by_id.get("glenoid_version_friedman_2d_deg")
        rg = by_id.get("subluxation_walch_ghsi_pct")
        v_txt = f"{rv.value:+.1f}°" if (rv and rv.value is not None) else "FAIL"
        g_txt = f"{rg.value:.1f}%" if (rg and rg.value is not None) else "FAIL"
        ax.set_title(f"{visit.visit_id} ({ax_s.series_id}) | Версия: {v_txt} | Walch: {g_txt}", fontsize=9)
        ax.legend(loc="lower right", fontsize=7)
        ax.axis("off")
        p = out_dir / "qc_axial.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    # 2. Корональный QC-срез (AHD + инклинация + LAA + CSA)
    cor_s = select_series(visit, ["Cor"], required_labels=[16, 17], allow_other_plane=True)
    if cor_s is not None and "humeral_head_center" in landmarks:
        v_oh = _world_to_vox(landmarks["humeral_head_center"], cor_s.affine_ras)
        yi = int(np.clip(round(float(v_oh[1])), 0, cor_s.image_ras.shape[1] - 1))
        fig, ax = plt.subplots(figsize=(6, 6), dpi=130)
        ax.imshow(_norm_img(cor_s.image_ras[:, yi, :]).T, cmap="gray", origin="lower")
        for lbl, col in [(16, "#00e5ff"), (17, "#ffeb3b"), (19, "#ff9800"), (18, "#e040fb")]:
            ms = cor_s.mask_ras[:, yi, :] == lbl
            if ms.any():
                ax.contour(ms.T, levels=[0.5], colors=[col], linewidths=1.0)
        if "ahd_2d_acromion" in landmarks and "ahd_2d_head" in landmarks:
            pa = _world_to_vox(landmarks["ahd_2d_acromion"], cor_s.affine_ras)
            ph = _world_to_vox(landmarks["ahd_2d_head"], cor_s.affine_ras)
            ax.plot([pa[0], ph[0]], [pa[2], ph[2]], "r-", linewidth=2.0, label="AHD 2D")
        if "glenoid_sup_pole" in landmarks and "glenoid_inf_pole" in landmarks:
            gs = _world_to_vox(landmarks["glenoid_sup_pole"], cor_s.affine_ras)
            gi = _world_to_vox(landmarks["glenoid_inf_pole"], cor_s.affine_ras)
            ax.plot([gi[0], gs[0]], [gi[2], gs[2]], "y-", linewidth=1.8, label="Гленоид")
        ra = by_id.get("ahd_2d_cor_mm")
        rc = by_id.get("csa_3d_proj_deg")
        rl = by_id.get("laa_deg")
        a_t = f"{ra.value:.1f}мм" if (ra and ra.value is not None) else "FAIL"
        c_t = f"{rc.value:.1f}°" if (rc and rc.value is not None) else "FAIL"
        l_t = f"{rl.value:.1f}°" if (rl and rl.value is not None) else "FAIL"
        ax.set_title(f"{visit.visit_id} ({cor_s.series_id}) | AHD:{a_t} | CSA:{c_t} | LAA:{l_t}", fontsize=9)
        ax.legend(loc="lower right", fontsize=7)
        ax.axis("off")
        p = out_dir / "qc_coronal.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    # 3. Сагиттальный Y-срез (Zanetti + Thomazeau)
    sag_s = select_series(visit, ["Sag"], required_labels=[4, 2], allow_other_plane=True)
    if sag_s is not None and "y_view_slice_idx" in landmarks:
        xi = int(np.clip(int(landmarks["y_view_slice_idx"]), 0, sag_s.image_ras.shape[0] - 1))
        fig, ax = plt.subplots(figsize=(6, 6), dpi=130)
        ax.imshow(_norm_img(sag_s.image_ras[xi, :, :]).T, cmap="gray", origin="lower")
        for lbl, col in [(2, "#ffeb3b"), (19, "#ff9800"), (20, "#ff9800"), (4, "#00e5ff"), (5, "#4caf50"), (6, "#e040fb"), (14, "#03a9f4")]:
            ms = sag_s.mask_ras[xi, :, :] == lbl
            if ms.any():
                ax.contour(ms.T, levels=[0.5], colors=[col], linewidths=1.0)
        if "zanetti_p_spine" in landmarks and "zanetti_p_cor" in landmarks:
            ps = _world_to_vox(landmarks["zanetti_p_spine"], sag_s.affine_ras)
            pc = _world_to_vox(landmarks["zanetti_p_cor"], sag_s.affine_ras)
            ax.plot([ps[1], pc[1]], [ps[2], pc[2]], "r-", linewidth=2.0, label="Касательная Zanetti")
        rt = by_id.get("tangent_sign_zanetti")
        ro = by_id.get("thomazeau_occupation_ratio")
        t_t = str(rt.value) if (rt and rt.value is not None) else "FAIL"
        o_t = f"{ro.value:.2f}" if (ro and ro.value is not None) else "FAIL"
        ax.set_title(f"{visit.visit_id} ({sag_s.series_id}) Y-срез #{xi} | Zanetti:{t_t} | OR:{o_t}", fontsize=9)
        ax.legend(loc="lower right", fontsize=7)
        ax.axis("off")
        p = out_dir / "qc_yview.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    return saved
