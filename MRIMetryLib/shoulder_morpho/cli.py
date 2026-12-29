from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .inference import SegmentationBackend
from .pipeline import load_visit_from_paths, run_batch, run_visit_morphometry
from .version import __version__


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="shoulder-morpho",
        description="MRI-metry: автоматическая МРТ-морфометрия плечевого сустава по маскам Task11 (shoulder_master_v3)",
    )
    p.add_argument("--version", action="version", version=f"MRI-metry / shoulder-morpho {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # Команда run (если --mask не указан, автоматически выполняет сегментацию Task11 + морфометрию в 1 шаг)
    p_run = sub.add_parser("run", help="Морфометрия одного исследования (при отсутствии --mask автоматически запускает Task11)")
    p_run.add_argument("-i", "--input", required=True, help="Путь к NIfTI-файлу, папке NIfTI-серий или папке DICOM")
    p_run.add_argument("-o", "--output", required=True, help="Папка для сохранения результатов (JSON, CSV, QC PNG, отчёт)")
    p_run.add_argument("-m", "--mask", default=None, help="Путь к готовой маске NIfTI или папке с масками (вкл. исправленные врачом)")
    p_run.add_argument("--visit-id", default=None, help="Идентификатор исследования")
    p_run.add_argument("--side", choices=["auto", "R", "L"], default="auto", help="Сторона плеча (auto | R | L)")
    p_run.add_argument("--mode", choices=["existing_masks", "monailabel", "local_nnunet"], default=None, help="Режим сегментации")
    p_run.add_argument("--server-url", default=None, help="URL сервиса MONAI Label (например http://<host>:8111)")
    p_run.add_argument("--config", default=None, help="Путь к YAML-конфигурации")
    p_run.add_argument("--no-qc-png", action="store_true", help="Не сохранять QC-изображения PNG")

    # Явная одношаговая команда segment-measure (сегментация Task11 без largest_cc -> сразу морфометрия)
    p_sm = sub.add_parser("segment-measure", help="Одношаговый конвейер: сегментация Task11 (largest_cc=False) + морфометрия P0")
    p_sm.add_argument("-i", "--input", required=True, help="Путь к NIfTI-файлу, папке NIfTI-серий или папке DICOM")
    p_sm.add_argument("-o", "--output", required=True, help="Папка для сохранения масок и результатов морфометрии")
    p_sm.add_argument("--visit-id", default=None, help="Идентификатор исследования")
    p_sm.add_argument("--side", choices=["auto", "R", "L"], default="auto", help="Сторона плеча (auto | R | L)")
    p_sm.add_argument("--mode", choices=["monailabel", "local_nnunet"], default="monailabel", help="Режим инференса Task11")
    p_sm.add_argument("--server-url", default=None, help="URL сервиса MONAI Label (например http://<host>:8111)")
    p_sm.add_argument("--config", default=None, help="Путь к YAML-конфигурации")
    p_sm.add_argument("--no-qc-png", action="store_true", help="Не сохранять QC-изображения PNG")

    # Команда batch (пакетная обработка папки визитов; без --mask-dir автоматически сегментирует через Task11)
    p_batch = sub.add_parser("batch", help="Пакетная обработка папки исследований (с готовыми масками или авто-сегментацией Task11)")
    p_batch.add_argument("-i", "--input", required=True, help="Папка с исследованиями (подпапки визитов или файлы <visit>__<seq>.nii.gz)")
    p_batch.add_argument("-o", "--output", required=True, help="Корневая папка для результатов")
    p_batch.add_argument("-m", "--mask-dir", default=None, help="Папка с готовыми масками (опционально; без неё запускается Task11)")
    p_batch.add_argument("--mode", choices=["existing_masks", "monailabel", "local_nnunet"], default=None, help="Режим сегментации")
    p_batch.add_argument("--server-url", default=None, help="URL сервиса MONAI Label")
    p_batch.add_argument("--config", default=None, help="Путь к YAML-конфигурации")
    p_batch.add_argument("--no-qc-png", action="store_true", help="Не сохранять QC-изображения PNG")

    # Команда segment (только сегментация Task11 без largest_cc)
    p_seg = sub.add_parser("segment", help="Выполнить только сегментацию Task11 (largest_cc=False)")
    p_seg.add_argument("-i", "--input", required=True, help="Входной NIfTI-файл")
    p_seg.add_argument("-o", "--output", required=True, help="Путь для сохранения маски NIfTI")
    p_seg.add_argument("--mode", choices=["monailabel", "local_nnunet"], default="monailabel", help="Режим инференса")
    p_seg.add_argument("--server-url", default=None, help="URL сервиса MONAI Label")
    p_seg.add_argument("--config", default=None, help="Путь к YAML-конфигурации")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if getattr(args, "mode", None):
        cfg.setdefault("inference", {})["mode"] = args.mode
    if getattr(args, "server_url", None):
        cfg.setdefault("inference", {}).setdefault("monailabel_urls", {})["task11"] = args.server_url

    if args.command in ("run", "segment-measure"):
        mask_arg = getattr(args, "mask", None)
        if mask_arg and not getattr(args, "mode", None):
            cfg.setdefault("inference", {})["mode"] = "existing_masks"
        elif not mask_arg and not getattr(args, "mode", None):
            cfg.setdefault("inference", {})["mode"] = "monailabel"

        visit = load_visit_from_paths(
            input_path=args.input,
            mask_path=mask_arg,
            visit_id=args.visit_id,
            side=args.side,
            cfg=cfg,
        )
        res = run_visit_morphometry(visit, args.output, cfg=cfg, save_qc_png=not args.no_qc_png)
        print(json.dumps({
            "status": "ok",
            "command": args.command,
            "visit_id": visit.visit_id,
            "side": visit.side,
            "output_dir": res["output_dir"],
            "n_metrics": len(res["payload"]["metrics"]),
        }, ensure_ascii=False))
        return 0

    if args.command == "batch":
        if args.mask_dir and not getattr(args, "mode", None):
            cfg.setdefault("inference", {})["mode"] = "existing_masks"
        elif not args.mask_dir and not getattr(args, "mode", None):
            cfg.setdefault("inference", {})["mode"] = "monailabel"
        summaries = run_batch(
            input_dir=args.input,
            output_dir=args.output,
            mask_dir=args.mask_dir,
            cfg=cfg,
            save_qc_png=not args.no_qc_png,
        )
        print(json.dumps({"status": "ok", "n_studies": len(summaries), "studies": summaries}, ensure_ascii=False))
        return 0

    if args.command == "segment":
        backend = SegmentationBackend(cfg)
        mask_path = backend.get_or_predict_mask(args.input)
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if Path(mask_path).resolve() != out_p.resolve():
            out_p.write_bytes(Path(mask_path).read_bytes())
        print(json.dumps({"status": "ok", "mask": str(out_p)}, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
