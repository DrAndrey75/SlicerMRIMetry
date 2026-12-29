from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy.ndimage import affine_transform
import SimpleITK as sitk

from .types import SeriesData, VisitData

RAS_ORNT = nib.orientations.axcodes2ornt(("R", "A", "S"))

# Точная схема меток shoulder_master_v3 (0-37) по dataset.json модели Task11
DEFAULT_LABELS_V3: dict[int, str] = {
    0: "background",
    1: "humerus_rest",
    2: "scapula_rest",
    3: "clavicle_rest",
    4: "muscle_supraspinatus",
    5: "muscle_infraspinatus",
    6: "muscle_subscapularis",
    7: "muscle_deltoid",
    8: "muscle_biceps_brachii",
    9: "muscle_brachialis",
    10: "muscle_coracobrachialis",
    11: "muscle_latissimus_dorsi",
    12: "muscle_pectoralis_major",
    13: "muscle_teres_major",
    14: "muscle_teres_minor",
    15: "muscle_triceps_brachii",
    16: "humeral_head_to_surgical_neck",
    17: "glenoid",
    18: "lateral_clavicle_20mm",
    19: "acromion",
    20: "coracoid",
    21: "supraspinatus_tendon_intramuscular",
    22: "supraspinatus_tendon_extramuscular",
    23: "infraspinatus_tendon_intramuscular",
    24: "infraspinatus_tendon_extramuscular",
    25: "subscapularis_tendon_intramuscular",
    26: "subscapularis_tendon_extramuscular",
    27: "teres_minor_tendon_intramuscular",
    28: "teres_minor_tendon_extramuscular",
    29: "tear_supraspinatus_tendon",
    30: "tear_infraspinatus_tendon",
    31: "tear_subscapularis_tendon",
    32: "tear_teres_minor_tendon",
    33: "long_head_biceps_tendon_intraarticular",
    34: "long_head_biceps_tendon_extraarticular",
    35: "tear_long_head_biceps_tendon",
    36: "biceps_short_head",
    37: "biceps_long_head_belly",
}

BONE_LABELS = {1, 2, 3, 16, 17, 18, 19, 20}
FRAGMENT_LABELS = {16, 17, 18, 19, 20}
MUSCLE_LABELS = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 36, 37}
CUFF_TENDON_LABELS = {21, 22, 23, 24, 25, 26, 27, 28}
DEFERRED_TEAR_LABELS = {29, 30, 31, 32, 35}
LHB_LABELS = {33, 34}
TASK11_LABELS = set(range(21, 38))


def load_label_schema(path: str | Path | None = None) -> dict[int, str]:
    if path and Path(path).is_file():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        raw = data.get("labels", {})
        if isinstance(raw, dict):
            return {int(v): str(k) for k, v in raw.items()}
    return dict(DEFAULT_LABELS_V3)


def reorient_to_ras(img_data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    orig_ornt = nib.io_orientation(affine)
    xfm = nib.orientations.ornt_transform(orig_ornt, RAS_ORNT)
    ras_data = nib.orientations.apply_orientation(img_data, xfm)
    ras_aff = affine @ nib.orientations.inv_ornt_aff(xfm, img_data.shape[:3])
    return ras_data, ras_aff


def resample_mask_iso(
    mask_ras: np.ndarray,
    affine_ras: np.ndarray,
    spacing_mm: float = 1.0,
    pad_mm: float = 6.0,
    keep_labels: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Ресэмплинг маски на изотропную RAS-сетку (по умолчанию 1.0 мм) в ограничивающем боксе ненулевых вокселей.

    Устраняет анизотропный перекос толстых срезов (3.5–5.2 мм) при извлечении 3D-поверхностей и ориентиров.
    """
    if keep_labels is not None:
        nz = np.isin(mask_ras, list(keep_labels))
    else:
        nz = mask_ras > 0
    if not nz.any():
        return np.zeros((1, 1, 1), dtype=np.uint8), np.eye(4, dtype=np.float64)

    coords = np.argwhere(nz)
    lo_ijk = coords.min(axis=0)
    hi_ijk = coords.max(axis=0)
    # 8 углов бокса в мировых RAS-координатах
    corners = np.array([
        [i, j, k]
        for i in (lo_ijk[0], hi_ijk[0])
        for j in (lo_ijk[1], hi_ijk[1])
        for k in (lo_ijk[2], hi_ijk[2])
    ], dtype=np.float64)
    w_corners = nib.affines.apply_affine(affine_ras, corners)
    w_min = w_corners.min(axis=0) - pad_mm
    w_max = w_corners.max(axis=0) + pad_mm

    out_shape = tuple(max(4, int(np.ceil((w_max[a] - w_min[a]) / spacing_mm)) + 1) for a in range(3))
    out_aff = np.eye(4, dtype=np.float64)
    out_aff[0, 0] = spacing_mm
    out_aff[1, 1] = spacing_mm
    out_aff[2, 2] = spacing_mm
    out_aff[:3, 3] = w_min

    # Матрица преобразования из выходной сетки во входную: inv(affine_ras) @ out_aff
    M = np.linalg.inv(affine_ras) @ out_aff
    out_mask = affine_transform(
        mask_ras,
        matrix=M[:3, :3],
        offset=M[:3, 3],
        output_shape=out_shape,
        order=0,
        mode="constant",
        cval=0,
    ).astype(np.uint8)
    return out_mask, out_aff


def classify_sequence(series_id: str, seq_desc: str = "") -> str:
    txt = f"{series_id.split('__')[-1]} {seq_desc}".upper()
    if any(k in txt for k in ("T2ME2D", "ME2D", "GRE", "MEDIC", "MERGE")):
        return "T2ME2D"
    if "PDFS" in txt or ("PD" in txt and any(k in txt for k in ("FS", "SPAIR", "SPIR", "FAT"))):
        return "PDFS"
    if "T2FS" in txt or ("T2" in txt and any(k in txt for k in ("FS", "SPAIR", "SPIR", "FAT"))):
        return "T2FS"
    if "STIR" in txt or "TIRM" in txt:
        return "STIR"
    if "T1FS" in txt or ("T1" in txt and any(k in txt for k in ("FS", "SPAIR", "SPIR", "FAT"))):
        return "T1FS"
    if "T1" in txt:
        return "T1"
    if "PD" in txt:
        return "PD"
    if "T2" in txt:
        return "T2"
    return "OTHER"


def is_fat_suppressed_seq(seq_tag: str) -> bool:
    return seq_tag in {"PDFS", "T2FS", "STIR", "T1FS"}


def is_fluid_sensitive_seq(seq_tag: str) -> bool:
    return seq_tag in {"PDFS", "T2FS", "STIR"}


def parse_filename_plane(series_id: str, seq_desc: str = "") -> str:
    tail = f"{series_id.split('__')[-1]} {seq_desc}".upper()
    for tag in ("COR", "SAG", "AX", "TRA", "OBL"):
        if tag in tail:
            return "Ax" if tag == "TRA" else tag.capitalize()
    return "Unk"


def determine_anatomical_plane(
    affine_ras: np.ndarray,
    tp_axis: int,
    mask_ras: np.ndarray,
    filename_plane: str,
) -> str:
    """Точное определение анатомической плоскости (Ax / Cor / Sag) с учётом косых плечевых серий (~45°).

    На косых МРТ плеча нормаль к срезам часто отклонена на 40–50° от осей тела, из-за чего
    простое округление axcodes путает Cor и Sag. Используем реальный вектор нормали среза
    относительно оси лопатки (гленоид 17 -> головка 16) и/или явный тег серии.
    """
    n_slice = affine_ras[:3, tp_axis].astype(np.float64)
    n_norm = float(np.linalg.norm(n_slice))
    if n_norm > 1e-6:
        n_slice = n_slice / n_norm

    # 1. Аксиальная плоскость однозначна: нормаль близка к оси Z (SI)
    if abs(float(n_slice[2])) > 0.70:
        return "Ax"

    # 2. Косо-сагиттальная vs косо-корональная:
    # Анатомическая сагиттальная плоскость лопатки имеет нормаль ПАРАЛЛЕЛЬНУЮ оси гленоид->головка (e_lat)!
    # Анатомическая корональная плоскость лопатки имеет нормаль ПЕРПЕНДИКУЛЯРНУЮ оси гленоид->головка!
    m16 = mask_ras == 16
    m17 = mask_ras == 17
    if m16.any() and m17.any():
        c16 = nib.affines.apply_affine(affine_ras, np.argwhere(m16).mean(axis=0))
        c17 = nib.affines.apply_affine(affine_ras, np.argwhere(m17).mean(axis=0))
        v_lat = c16 - c17
        v_lat[2] = 0.0
        vn = float(np.linalg.norm(v_lat))
        if vn > 5.0:
            v_lat = v_lat / vn
            cos_lat = abs(float(np.dot(n_slice[:2], v_lat[:2])))
            if cos_lat >= 0.65:
                return "Sag"
            if cos_lat <= 0.45:
                return "Cor"

    # 3. Если угол пограничный или маски 16/17 нет — используем явный тег из имени/описания серии
    if filename_plane in ("Sag", "Cor", "Ax"):
        return filename_plane
    return ("Sag", "Cor", "Ax")[tp_axis]


def load_nifti_series(
    series_id: str,
    visit_id: str,
    image_path: str | Path,
    mask_path: str | Path | None = None,
    seq_desc: str = "",
    meta: dict[str, Any] | None = None,
) -> SeriesData:
    im = nib.load(str(image_path))
    img_raw = np.asarray(im.dataobj, dtype=np.float32)
    if img_raw.ndim == 4:
        img_raw = img_raw[..., 0]
    img_ras, aff_ras = reorient_to_ras(img_raw, im.affine)

    if mask_path and Path(mask_path).is_file():
        mk = nib.load(str(mask_path))
        msk_raw = np.asarray(mk.dataobj, dtype=np.uint8)
        if msk_raw.ndim == 4:
            msk_raw = msk_raw[..., 0]
        msk_ras, msk_aff = reorient_to_ras(msk_raw, mk.affine)
        if msk_ras.shape != img_ras.shape or not np.allclose(msk_aff, aff_ras, atol=1e-2):
            mk_ras_img = nib.Nifti1Image(msk_ras.astype(np.int16), msk_aff)
            res = resample_from_to(mk_ras_img, (img_ras.shape, aff_ras), order=0)
            msk_ras = np.asarray(res.dataobj, dtype=np.uint8)
        else:
            msk_ras = msk_ras.astype(np.uint8)
    else:
        msk_ras = np.zeros(img_ras.shape, dtype=np.uint8)

    zooms = tuple(float(np.linalg.norm(aff_ras[:3, i])) for i in range(3))
    tp_axis = int(np.argmax(zooms))
    inplane = float(np.mean([zooms[i] for i in range(3) if i != tp_axis]))
    fn_plane = parse_filename_plane(series_id, seq_desc)
    anat_plane = determine_anatomical_plane(aff_ras, tp_axis, msk_ras, fn_plane)
    seq_tag = classify_sequence(series_id, seq_desc)
    labels_present = sorted(int(x) for x in np.unique(msk_ras) if x > 0)

    return SeriesData(
        series_id=series_id,
        visit_id=visit_id,
        seq_tag=seq_tag,
        plane_tag=anat_plane,
        filename_plane_tag=fn_plane,
        image_ras=img_ras.astype(np.float32),
        mask_ras=msk_ras,
        affine_ras=aff_ras.astype(np.float64),
        zooms_ras=zooms,
        through_plane_axis=tp_axis,
        slice_thickness_mm=float(zooms[tp_axis]),
        inplane_spacing_mm=inplane,
        is_fat_suppressed_meta=is_fat_suppressed_seq(seq_tag),
        labels_present=labels_present,
        meta=dict(meta or {}),
    )


def dicom_dir_to_nifti(dicom_dir: str | Path, out_nifti_path: str | Path, series_uid: str | None = None) -> dict[str, Any]:
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_uid) if series_uid else reader.GetGDCMSeriesFileNames(str(dicom_dir))
    if not dicom_names:
        raise FileNotFoundError(f"DICOM-файлы не найдены в {dicom_dir}")
    reader.SetFileNames(dicom_names)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOff()
    image = reader.Execute()
    out_nifti_path = Path(out_nifti_path)
    out_nifti_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(out_nifti_path))

    def _tag(k: str) -> str:
        try:
            return str(reader.GetMetaData(0, k)).strip()
        except Exception:
            return ""

    return {
        "series_uid": series_uid or _tag("0020|000e"),
        "series_description": _tag("0008|103e"),
        "manufacturer": _tag("0008|0070"),
        "magnetic_field_strength": _tag("0018|0087"),
        "slice_thickness": _tag("0018|0050"),
        "scanning_sequence": _tag("0018|0020"),
        "sequence_variant": _tag("0018|0021"),
        "echo_time": _tag("0018|0081"),
        "repetition_time": _tag("0018|0080"),
        "n_slices": len(dicom_names),
    }


def list_dicom_series(dicom_dir: str | Path) -> list[str]:
    reader = sitk.ImageSeriesReader()
    return list(reader.GetGDCMSeriesIDs(str(dicom_dir)) or [])


def infer_side_from_mask(visit: VisitData) -> str:
    for s in visit.series.values():
        m16 = s.mask_ras == 16
        m17 = s.mask_ras == 17
        if m16.any() and m17.any():
            c16 = nib.affines.apply_affine(s.affine_ras, np.argwhere(m16).mean(axis=0))
            c17 = nib.affines.apply_affine(s.affine_ras, np.argwhere(m17).mean(axis=0))
            return "R" if (c16[0] - c17[0]) > 0 else "L"
    return "unknown"


def sanitize_no_phi(text: str) -> str:
    return re.sub(r"[A-Za-z]+_[A-Z]{2}_\d{4}-\d{2}-\d{2}", "REDACTED_ID", text)
