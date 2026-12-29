"""Install or uninstall SlicerMRIMetry module paths in 3D Slicer.

Run inside 3D Slicer Python console:

    exec(open("/path/to/install_mrimetry.py").read())

or from the command line:

    Slicer --no-main-window --python-script install_mrimetry.py
    Slicer --no-main-window --python-script install_mrimetry.py -- --uninstall

The installer writes the MRIMetry module folder to Slicer's revision settings
file (for example Slicer-34621.ini), backs up the previous file, and prompts
you to restart 3D Slicer.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def find_extension_root(explicit: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    file_name = globals().get("__file__")
    if file_name:
        candidates.append(Path(file_name).resolve().parent)
    candidates.append(Path.cwd())
    for c in candidates:
        root = c.expanduser().resolve()
        if (root / "MRIMetry" / "MRIMetry.py").is_file() and (root / "MRIMetryLib").is_dir():
            return root
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Register or unregister SlicerMRIMetry in 3D Slicer.")
    parser.add_argument("--source", type=Path, default=None, help="Path to SlicerMRIMetry repository root.")
    parser.add_argument("--uninstall", action="store_true", help="Remove SlicerMRIMetry from Additional module paths.")
    args, _ = parser.parse_known_args(argv)

    import qt
    import slicer

    root = find_extension_root(args.source)
    if root is None and not args.uninstall:
        raise SystemExit("Could not locate SlicerMRIMetry root (expected MRIMetry/MRIMetry.py and MRIMetryLib/).")

    settings = slicer.app.revisionUserSettings()
    ini_path = Path(settings.fileName())
    if ini_path.is_file():
        backup = ini_path.with_name(ini_path.stem + "_before_mrimetry" + ini_path.suffix)
        if not backup.is_file():
            shutil.copy2(ini_path, backup)

    existing = settings.value("Modules/AdditionalPaths") or []
    if isinstance(existing, str):
        paths = [existing] if existing else []
    else:
        paths = [str(p) for p in existing if p]

    if args.uninstall:
        new_paths = [p for p in paths if "SlicerMRIMetry" not in p and not p.endswith("/MRIMetry")]
        settings.setValue("Modules/AdditionalPaths", new_paths)
        settings.sync()
        print("Removed SlicerMRIMetry from", ini_path)
        return 0

    mod_dir = str((root / "MRIMetry").resolve())
    if mod_dir not in paths:
        paths.append(mod_dir)
    settings.setValue("Modules/AdditionalPaths", paths)
    settings.sync()
    print("Registered SlicerMRIMetry module path:", mod_dir)
    print("Updated settings file:", ini_path)
    print("Restart 3D Slicer to load the MRI-metry module (Quantification category).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
