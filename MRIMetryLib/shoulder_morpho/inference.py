from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import requests
from scipy.ndimage import label as cc_label

from .io import RAS_ORNT, reorient_to_ras


def keep_lcc_per_class(arr: np.ndarray, class_ids: list[int] | range = range(1, 38)) -> np.ndarray:
    """Оставить крупнейшую связную компоненту на класс (ОТКЛЮЧЕНО по умолчанию по спецификации)."""
    out = arr.copy()
    for cid in class_ids:
        m = arr == cid
        if not m.any():
            continue
        comp, n = cc_label(m)
        if n <= 1:
            continue
        sizes = np.bincount(comp.ravel())
        sizes[0] = 0
        keep = int(np.argmax(sizes))
        out[m] = 0
        out[comp == keep] = cid
    return out


def _cache_key(image_path: Path, model_tag: str, largest_cc: bool) -> str:
    st = image_path.stat()
    raw = f"{image_path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{model_tag}|lcc={int(largest_cc)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


class SegmentationBackend:
    """Обёртка инференса сегментации Task11 (existing_masks | monailabel | local_nnunet).

    По спецификации largest_cc по умолчанию ВЫКЛЮЧЕН, чтобы не удалять os acromiale и костные фрагменты.
    """

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.inf_cfg = cfg.get("inference", {})
        self.mode = self.inf_cfg.get("mode", "monailabel")
        self.largest_cc = bool(self.inf_cfg.get("largest_cc", False))
        cache_dir = Path(cfg.get("paths", {}).get("cache_dir", "./cache"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = cache_dir

    def get_or_predict_mask(
        self,
        image_path: str | Path,
        existing_mask_path: str | Path | None = None,
        model_key: str | None = None,
    ) -> Path:
        img_p = Path(image_path)
        if existing_mask_path and Path(existing_mask_path).is_file():
            return Path(existing_mask_path)
        if self.mode == "existing_masks":
            raise FileNotFoundError(
                f"Режим existing_masks: маска для {img_p.name} не найдена ({existing_mask_path})"
            )

        mkey = model_key or self.inf_cfg.get("active_model", "task11_universal")
        ck = _cache_key(img_p, f"{self.mode}_{mkey}", self.largest_cc)
        cached = self.cache_dir / f"{img_p.stem.replace('.nii', '')}__{mkey}__{ck}.nii.gz"
        if cached.is_file() and cached.stat().st_size > 100:
            return cached

        if self.mode == "monailabel":
            return self._infer_monailabel(img_p, mkey, cached)
        if self.mode == "local_nnunet":
            return self._infer_local_nnunet(img_p, mkey, cached)
        raise ValueError(f"Неизвестный режим инференса: {self.mode}")

    def _infer_monailabel(self, image_path: Path, model_key: str, out_path: Path) -> Path:
        urls = self.inf_cfg.get("monailabel_urls", {})
        base_url = str(urls.get("task11", "") or "").strip().rstrip("/")
        if not base_url:
            raise ValueError("MONAI Label server URL is not configured. Set --server-url or inference.monailabel_urls.task11.")
        url = f"{base_url}/infer/{model_key}"
        timeout = int(self.inf_cfg.get("timeout_sec", 300))

        # Pass largest_cc=False so the MONAI Label server preserves os acromiale and bony fragments
        params_payload = json.dumps({"largest_cc": self.largest_cc})

        with open(image_path, "rb") as f:
            resp = requests.post(
                url,
                files={"file": (image_path.name, f, "application/octet-stream")},
                data={"params": params_payload},
                timeout=timeout,
            )
        if resp.status_code != 200:
            raise RuntimeError(f"MONAI Label HTTP {resp.status_code} ({url}): {resp.text[:300]}")

        raw_bytes = resp.content
        ctype = resp.headers.get("content-type", "")
        if "multipart" in ctype.lower() or raw_bytes.startswith(b"--"):
            from email.parser import BytesParser
            from email.policy import default as email_default

            crlf = chr(13) + chr(10)
            hdr = (f"Content-Type: {ctype}" + crlf + "MIME-Version: 1.0" + crlf + crlf).encode("latin-1")
            msg = BytesParser(policy=email_default).parsebytes(hdr + raw_bytes)
            img_payload = None
            if msg.is_multipart():
                for part in msg.iter_parts():
                    disp = str(part.get("Content-Disposition", ""))
                    pct = str(part.get_content_type() or "")
                    if 'name="image"' in disp or "json" not in pct.lower():
                        payload = part.get_payload(decode=True)
                        if payload and len(payload) > 100:
                            img_payload = payload
                            break
            if img_payload is None:
                raise RuntimeError("MONAI Label multipart-ответ не содержит бинарной маски (part image)")
            raw_bytes = img_payload

        # Если MONAI Label вернул несжатый .nii, сжимаем в .nii.gz
        if raw_bytes[:2] != bytes([0x1F, 0x8B]):
            import gzip
            raw_bytes = gzip.compress(raw_bytes)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw_bytes)
        return out_path

    def _infer_local_nnunet(self, image_path: Path, model_key: str, out_path: Path) -> Path:
        import torch

        loc = self.inf_cfg.get("local_nnunet", {})
        model_dir = loc.get("task11_model_dir")
        if not model_dir or not os.path.isdir(model_dir):
            raise FileNotFoundError(f"Папка модели nnU-Net Task11 не найдена: {model_dir}")

        req_dev = str(loc.get("device", "cuda"))
        device_str = "cuda" if ("cuda" in req_dev and torch.cuda.is_available()) else "cpu"
        checkpoint = str(loc.get("checkpoint", "checkpoint_best.pth"))
        disable_tta = bool(loc.get("disable_tta", True))
        dataset_id = str(loc.get("dataset_id", 102))
        configuration = str(loc.get("configuration", "3d_iso1mm"))
        trainer = str(loc.get("trainer", "nnUNetTrainerTask10Universal"))
        folds = [str(f) for f in loc.get("folds", [0])]
        nnunet_results = loc.get("nnunet_results_dir") or str(Path(model_dir).parent.parent)

        im = nib.load(str(image_path))
        raw = np.asarray(im.dataobj, dtype=np.float32)
        if raw.ndim == 4:
            raw = raw[..., 0]
        ras_data, ras_aff = reorient_to_ras(raw, im.affine)

        with tempfile.TemporaryDirectory(prefix="mri_metry_nnunet_") as tmpdir:
            in_dir = Path(tmpdir) / "in"
            pred_dir = Path(tmpdir) / "out"
            in_dir.mkdir()
            pred_dir.mkdir()
            case_id = "case0001"
            in_file = in_dir / f"{case_id}_0000.nii.gz"
            nib.save(nib.Nifti1Image(ras_data, ras_aff), str(in_file))

            # Вызов nnUNetv2_predict из того же окружения Python
            bin_dir = Path(os.sys.executable).parent
            predict_bin = bin_dir / "nnUNetv2_predict"
            cmd = [
                str(predict_bin) if predict_bin.is_file() else "nnUNetv2_predict",
                "-i", str(in_dir),
                "-o", str(pred_dir),
                "-d", dataset_id,
                "-c", configuration,
                "-tr", trainer,
                "-f", *folds,
                "-chk", checkpoint,
                "-device", device_str,
            ]
            if disable_tta:
                cmd.append("--disable_tta")

            env = os.environ.copy()
            env["nnUNet_results"] = nnunet_results
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"nnUNetv2_predict завершился с кодом {proc.returncode}: {proc.stderr[-500:]}"
                )

            pred_file = pred_dir / f"{case_id}.nii.gz"
            if not pred_file.is_file():
                raise FileNotFoundError(f"Выходной файл nnUNetv2_predict не найден: {pred_file}")

            pred_img = nib.load(str(pred_file))
            pred_ras = np.asarray(pred_img.dataobj, dtype=np.uint8)
            if self.largest_cc:
                pred_ras = keep_lcc_per_class(pred_ras)

            # Возвращаем в нативную ориентацию исходного изображения
            orig_ornt = nib.io_orientation(im.affine)
            inv_xfm = nib.orientations.ornt_transform(RAS_ORNT, orig_ornt)
            pred_native = nib.orientations.apply_orientation(pred_ras, inv_xfm).astype(np.uint8)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(pred_native, im.affine), str(out_path))
            return out_path
