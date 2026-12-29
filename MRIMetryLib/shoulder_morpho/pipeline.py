from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .config import load_config
from .coords import ScapularCoordSystem, build_scapular_cs
from .fusion import align_visit_series
from .inference import SegmentationBackend
from .io import (
    TASK11_LABELS,
    dicom_dir_to_nifti,
    infer_side_from_mask,
    list_dicom_series,
    load_nifti_series,
)
from .modules.acromion import compute_acromion_metrics
from .modules.bones import compute_bone_metrics
from .modules.muscles import compute_muscle_metrics
from .modules.qc_viz import save_qc_images
from .modules.registry import build_registry_export
from .modules.report import generate_draft_report_ru
from .types import MeasurementResult, VisitData, _to_json_safe
from .version import CLAVICLE_BOUNDARY, LABEL_SCHEMA_ID, PROTOCOL_VERSION, SCHEMA_VERSION, __version__

UTC_PLUS_5 = dt.timezone(dt.timedelta(hours=5))


def _git_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "unknown"


def _flatten_metrics_row(visit: VisitData, results: list[MeasurementResult]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "visit_id": visit.visit_id,
        "side": visit.side,
        "n_series": len(visit.series),
        "ref_series": visit.ref_series_id or "",
    }
    for r in results:
        if isinstance(r.value, dict):
            continue
        row[r.param_id] = "" if r.value is None else r.value
        row[f"{r.param_id}__qc"] = r.qc
    return row


def _flatten_registry_row(reg: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "visit_id": reg.get("visit_id", ""),
        "side": reg.get("side", ""),
        "protocol_version": reg.get("protocol_version", "v1.1"),
    }
    for section in ("direct_prefill", "extended_v1_0_prefill", "additional_p0_morphometry"):
        for k, v in (reg.get(section) or {}).items():
            row[k] = "" if v is None else v
    return row


def _write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_visit_morphometry(
    visit: VisitData,
    output_dir: str | Path,
    cfg: dict[str, Any] | None = None,
    save_qc_png: bool = True,
) -> dict[str, Any]:
    """Выполнить полный конвейер P0-морфометрии для VisitData и сохранить все артефакты."""
    cfg = cfg or load_config()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if visit.side == "unknown":
        visit.side = infer_side_from_mask(visit)

    align_visit_series(visit, cfg=cfg)

    ref_s = visit.series.get(visit.ref_series_id or "") if visit.ref_series_id else None
    if ref_s is None and visit.series:
        ref_s = next(iter(visit.series.values()))

    cs_ref: ScapularCoordSystem | None = None
    if ref_s is not None:
        try:
            cs_ref = build_scapular_cs(ref_s, side=visit.side)
        except Exception as exc:
            visit.notes.append(f"scapular_cs_failed:{exc}")

    landmarks: dict[str, Any] = {
        "coordinate_system": "RAS_mm",
        "visit_id": visit.visit_id,
        "side": visit.side,
        "ref_series_id": visit.ref_series_id,
    }
    if cs_ref is not None and cs_ref.valid:
        landmarks["scapular_cs"] = {
            "origin_glenoid": cs_ref.origin_glenoid.tolist(),
            "glenoid_normal": cs_ref.glenoid_normal.tolist(),
            "e_lat": cs_ref.e_lat.tolist(),
            "e_ant": cs_ref.e_ant.tolist(),
            "e_sup": cs_ref.e_sup.tolist(),
            "head_center": cs_ref.head_center.tolist(),
            "head_radius_mm": round(float(cs_ref.head_radius_mm), 3),
        }

    results: list[MeasurementResult] = []
    results.extend(compute_bone_metrics(visit, cs_ref, cfg, landmarks))
    results.extend(compute_acromion_metrics(visit, cs_ref, cfg, landmarks))
    results.extend(compute_muscle_metrics(visit, cs_ref, cfg, landmarks))

    draft_ru = generate_draft_report_ru(visit, results)
    registry_data = build_registry_export(visit, results)

    qc_files: list[str] = []
    if save_qc_png:
        try:
            qc_files = save_qc_images(visit, cs_ref, results, landmarks, out_dir)
        except Exception as exc:
            visit.notes.append(f"qc_viz_failed:{exc}")

    pkg_root = Path(__file__).resolve().parent.parent
    now_utc5 = dt.datetime.now(UTC_PLUS_5).isoformat(timespec="seconds")

    series_meta = {
        sid: {
            "seq_tag": s.seq_tag,
            "plane_tag": s.plane_tag,
            "slice_thickness_mm": round(s.slice_thickness_mm, 2),
            "inplane_spacing_mm": round(s.inplane_spacing_mm, 3),
            "shape_ras": list(s.image_ras.shape),
            "is_fat_suppressed_meta": s.is_fat_suppressed_meta,
            "icp_applied": s.icp_applied,
            "icp_median_final_mm": None if s.icp_median_final_mm is None else round(float(s.icp_median_final_mm), 2),
            "n_labels": len(s.labels_present),
        }
        for sid, s in visit.series.items()
    }

    payload = _to_json_safe({
        "meta": {
            "visit_id": visit.visit_id,
            "side": visit.side,
            "ref_series_id": visit.ref_series_id,
            "schema_version": SCHEMA_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "label_schema": LABEL_SCHEMA_ID,
            "clavicle_boundary": CLAVICLE_BOUNDARY,
            "tendon_tears_deferred": True,
            "morphometry_pkg_version": __version__,
            "git_commit": _git_sha(pkg_root),
            "computed_at_utc5": now_utc5,
            "notes": visit.notes,
        },
        "series": series_meta,
        "metrics": [r.to_dict() for r in results],
        "landmarks": landmarks,
        "qc_images": qc_files,
    })

    (out_dir / "morphometry.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "landmarks.json").write_text(json.dumps(_to_json_safe(landmarks), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "registry_pathways_v1_1.json").write_text(json.dumps(_to_json_safe(registry_data), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "draft_report_ru.txt").write_text(draft_ru, encoding="utf-8")

    flat_row = _flatten_metrics_row(visit, results)
    reg_row = _flatten_registry_row(registry_data)
    _write_csv_rows(out_dir / "morphometry.csv", [flat_row])
    _write_csv_rows(out_dir / "registry_pathways_v1_1.csv", [reg_row])

    return {
        "payload": payload,
        "registry": registry_data,
        "draft_report_ru": draft_ru,
        "flat_row": flat_row,
        "registry_row": reg_row,
        "output_dir": str(out_dir),
    }


def load_visit_from_paths(
    input_path: str | Path,
    mask_path: str | Path | None = None,
    visit_id: str | None = None,
    side: str = "auto",
    cfg: dict[str, Any] | None = None,
) -> VisitData:
    """Загрузить исследование из одиночного NIfTI, папки NIfTI-серий или папки DICOM."""
    cfg = cfg or load_config()
    inp = Path(input_path)
    backend = SegmentationBackend(cfg)

    vid = visit_id or inp.stem.replace(".nii", "")
    visit = VisitData(visit_id=vid, side="unknown" if side == "auto" else side)

    # Случай 1: одиночный NIfTI-файл
    if inp.is_file():
        sid = inp.name.replace(".nii.gz", "").replace(".nii", "")
        mp = backend.get_or_predict_mask(inp, existing_mask_path=mask_path)
        sd = load_nifti_series(series_id=sid, visit_id=vid, image_path=inp, mask_path=mp)
        visit.series[sid] = sd
    elif inp.is_dir():
        nifti_files = sorted(
            p for p in inp.iterdir()
            if p.is_file() and (p.name.endswith(".nii.gz") or p.name.endswith(".nii"))
        )
        if nifti_files:
            mask_dir = Path(mask_path) if mask_path else None
            for nf in nifti_files:
                sid = nf.name.replace(".nii.gz", "").replace(".nii", "")
                cand_mask = None
                if mask_dir and mask_dir.is_dir():
                    for candidate in (mask_dir / nf.name, mask_dir / f"{sid}.nii.gz", mask_dir / f"{sid}.nii"):
                        if candidate.is_file():
                            cand_mask = candidate
                            break
                elif mask_dir and mask_dir.is_file() and len(nifti_files) == 1:
                    cand_mask = mask_dir
                mp = backend.get_or_predict_mask(nf, existing_mask_path=cand_mask)
                sd = load_nifti_series(series_id=sid, visit_id=vid, image_path=nf, mask_path=mp)
                visit.series[sid] = sd
        else:
            # Пробуем DICOM
            series_uids = list_dicom_series(inp)
            if not series_uids:
                raise FileNotFoundError(f"В папке {inp} не найдены ни NIfTI, ни DICOM-серии")
            tmp_dir = Path(cfg.get("paths", {}).get("cache_dir", "./cache")) / "dicom_nifti" / vid
            tmp_dir.mkdir(parents=True, exist_ok=True)
            for idx, suid in enumerate(series_uids, 1):
                out_nii = tmp_dir / f"{vid}__series_{idx:02d}.nii.gz"
                dmeta = dicom_dir_to_nifti(inp, out_nii, series_uid=suid)
                desc = dmeta.get("series_description", "")
                sid = f"{vid}__{desc or f'series_{idx:02d}'}".replace(" ", "_").replace("/", "_")
                mp = backend.get_or_predict_mask(out_nii, existing_mask_path=mask_path if len(series_uids) == 1 else None)
                sd = load_nifti_series(series_id=sid, visit_id=vid, image_path=out_nii, mask_path=mp, seq_desc=desc, meta=dmeta)
                visit.series[sid] = sd
    else:
        raise FileNotFoundError(f"Путь не найден: {inp}")

    if visit.side == "unknown":
        visit.side = infer_side_from_mask(visit)
    visit.has_task11_labels = any(
        any(lbl in TASK11_LABELS for lbl in s.labels_present) for s in visit.series.values()
    )
    return visit


def run_batch(
    input_dir: str | Path,
    output_dir: str | Path,
    mask_dir: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    save_qc_png: bool = True,
) -> list[dict[str, Any]]:
    """Пакетная обработка папки исследований (подпапки по визитам или NIfTI с префиксом <visit>__<seq>.nii.gz)."""
    cfg = cfg or load_config()
    in_root = Path(input_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    m_root = Path(mask_dir) if mask_dir else None

    subdirs = sorted(p for p in in_root.iterdir() if p.is_dir())
    niftis = sorted(p for p in in_root.iterdir() if p.is_file() and (p.name.endswith(".nii.gz") or p.name.endswith(".nii")))

    all_flat_rows: list[dict[str, Any]] = []
    all_reg_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    if subdirs:
        for sd in subdirs:
            sub_mask = (m_root / sd.name) if (m_root and (m_root / sd.name).exists()) else m_root
            visit = load_visit_from_paths(sd, mask_path=sub_mask, visit_id=sd.name, cfg=cfg)
            res = run_visit_morphometry(visit, out_root / sd.name, cfg=cfg, save_qc_png=save_qc_png)
            all_flat_rows.append(res["flat_row"])
            all_reg_rows.append(res["registry_row"])
            summaries.append({"visit_id": sd.name, "output_dir": res["output_dir"]})
    elif niftis:
        # Группируем по префиксу до '__'
        groups: dict[str, list[Path]] = {}
        for nf in niftis:
            stem = nf.name.replace(".nii.gz", "").replace(".nii", "")
            vid = stem.split("__")[0] if "__" in stem else stem
            groups.setdefault(vid, []).append(nf)
        backend = SegmentationBackend(cfg)
        for vid, files in sorted(groups.items()):
            visit = VisitData(visit_id=vid, side="unknown")
            for nf in files:
                sid = nf.name.replace(".nii.gz", "").replace(".nii", "")
                cand_mask = (m_root / nf.name) if (m_root and (m_root / nf.name).is_file()) else None
                mp = backend.get_or_predict_mask(nf, existing_mask_path=cand_mask)
                visit.series[sid] = load_nifti_series(series_id=sid, visit_id=vid, image_path=nf, mask_path=mp)
            visit.side = infer_side_from_mask(visit)
            res = run_visit_morphometry(visit, out_root / vid, cfg=cfg, save_qc_png=save_qc_png)
            all_flat_rows.append(res["flat_row"])
            all_reg_rows.append(res["registry_row"])
            summaries.append({"visit_id": vid, "output_dir": res["output_dir"]})

    _write_csv_rows(out_root / "batch_summary.csv", all_flat_rows)
    _write_csv_rows(out_root / "batch_registry_v1_1.csv", all_reg_rows)
    return summaries
