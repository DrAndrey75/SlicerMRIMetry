from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import qt
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)

REQUIRED_PACKAGES = [
    ("nibabel", "nibabel>=5.0"),
    ("scipy", "scipy>=1.10"),
    ("skimage", "scikit-image>=0.20"),
    ("yaml", "pyyaml>=6.0"),
    ("matplotlib", "matplotlib>=3.7"),
    ("requests", "requests>=2.30"),
    ("SimpleITK", "SimpleITK>=2.2"),
]


def _ensure_lib_on_path() -> Path | None:
    """Locate MRIMetryLib next to this module (installed layout) or in parent (source tree)."""
    here = Path(__file__).resolve().parent
    for base in (here, here.parent):
        lib_dir = base / "MRIMetryLib"
        if lib_dir.is_dir():
            if str(lib_dir) not in sys.path:
                sys.path.insert(0, str(lib_dir))
            if str(base) not in sys.path:
                sys.path.insert(0, str(base))
            return lib_dir
    return None


def get_missing_dependencies() -> list[tuple[str, str]]:
    missing: list[tuple[str, str]] = []
    for mod_name, pip_spec in REQUIRED_PACKAGES:
        try:
            __import__(mod_name)
        except ImportError:
            missing.append((mod_name, pip_spec))
    return missing


def ensure_dependencies(interactive: bool = True) -> bool:
    """Ensure required pure-Python packages are installed in Slicer's Python environment."""
    missing = get_missing_dependencies()
    if not missing:
        return True

    specs = [spec for _, spec in missing]
    names = ", ".join(mod for mod, _ in missing)

    if interactive and not slicer.app.commandOptions().noMainWindow:
        ok = slicer.util.confirmOkCancelDisplay(
            f"SlicerMRIMetry requires the following Python packages:\n\n"
            f"  {', '.join(specs)}\n\n"
            f"Install them now into 3D Slicer's Python environment using pip?",
            windowTitle="SlicerMRIMetry — Install Dependencies",
        )
        if not ok:
            return False
    elif not interactive:
        raise RuntimeError(
            f"Missing Python packages in Slicer environment ({names}). "
            f"Install with: slicer.util.pip_install({' '.join(specs)!r})"
        )

    slicer.util.pip_install(" ".join(specs))
    still_missing = get_missing_dependencies()
    if still_missing:
        raise RuntimeError(
            "Failed to import packages after pip_install: "
            + ", ".join(m for m, _ in still_missing)
        )
    return True


class MRIMetry(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "MRI-metry (Shoulder Morphometry)"
        self.parent.categories = ["Quantification"]
        self.parent.dependencies = []
        self.parent.contributors = ["Andrey Zhilyakov (Ural State Medical University)"]
        self.parent.helpText = (
            "Automated shoulder MRI morphometry from multi-class segmentations "
            "(shoulder_master_v3, labels 0-37). Computes humeral head diameter, "
            "glenoid version (Friedman) and inclination (Maurer), subluxation (Walch/SHSI), "
            "AHD (2D/3D), acromion PCA-axis oblique-sagittal reformat Bigliani type/slope/curvature, "
            "LAA, CSA, Y-view, Zanetti tangent sign, Thomazeau occupation ratio, "
            "T1 Goutallier/GFDI proxy, and bone/muscle volumes.<br><br>"
            "<b>Research use only.</b> Not a certified medical device. "
            "No segmentation model weights are distributed with this extension."
        )
        self.parent.acknowledgementText = (
            "Developed at Ural State Medical University. Licensed under Apache-2.0."
        )
        icon_path = Path(__file__).resolve().parent / "Resources" / "Icons" / "MRIMetry.png"
        if icon_path.is_file():
            self.parent.icon = qt.QIcon(str(icon_path))


class MRIMetryWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = MRIMetryLogic()
        self._last_out_dir: str | None = None

        settings = qt.QSettings()
        saved_monai = settings.value("MRIMetry/monaiUrl", "")
        saved_model = settings.value("MRIMetry/monaiModel", "task11_universal")
        saved_nnunet = settings.value("MRIMetry/nnunetDir", "")
        saved_use_ext = str(settings.value("MRIMetry/useExternalPython", "false")).lower() == "true"
        saved_py = settings.value("MRIMetry/pythonPath", "")

        # --- 1. Input data ---
        ioBox = qt.QGroupBox("Input MRI & Segmentation")
        self.layout.addWidget(ioBox)
        ioForm = qt.QFormLayout(ioBox)

        self.volumeSelector = slicer.qMRMLNodeComboBox()
        self.volumeSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.volumeSelector.selectNodeUponCreation = True
        self.volumeSelector.addEnabled = False
        self.volumeSelector.removeEnabled = False
        self.volumeSelector.noneEnabled = True
        self.volumeSelector.setMRMLScene(slicer.mrmlScene)
        self.volumeSelector.setToolTip("Input shoulder MRI scalar volume (T1, PD-FS, T2, etc.).")
        ioForm.addRow("MRI volume:", self.volumeSelector)

        self.maskSelector = slicer.qMRMLNodeComboBox()
        self.maskSelector.nodeTypes = ["vtkMRMLLabelMapVolumeNode", "vtkMRMLSegmentationNode"]
        self.maskSelector.selectNodeUponCreation = False
        self.maskSelector.addEnabled = False
        self.maskSelector.removeEnabled = False
        self.maskSelector.noneEnabled = True
        self.maskSelector.setMRMLScene(slicer.mrmlScene)
        self.maskSelector.setToolTip(
            "Existing multi-class segmentation or labelmap using shoulder_master_v3 labels (0-37)."
        )
        ioForm.addRow("Mask / Segmentation:", self.maskSelector)

        self.sideCombo = qt.QComboBox()
        self.sideCombo.addItem("Auto-detect (from mask)", "auto")
        self.sideCombo.addItem("Right (R)", "R")
        self.sideCombo.addItem("Left (L)", "L")
        ioForm.addRow("Side:", self.sideCombo)

        self.modeCombo = qt.QComboBox()
        self.modeCombo.addItem("Use existing mask in scene (offline)", "existing_masks")
        self.modeCombo.addItem("MONAI Label server (largest_cc=False)", "monailabel")
        self.modeCombo.addItem("Local nnU-Net v2 model folder", "local_nnunet")
        self.modeCombo.currentIndexChanged.connect(self._updateBackendVisibility)
        ioForm.addRow("Segmentation backend:", self.modeCombo)

        self.monaiUrlEdit = qt.QLineEdit(str(saved_monai or ""))
        self.monaiUrlEdit.setPlaceholderText("http://<server-host>:8111")
        self.monaiUrlEdit.setToolTip("URL of your own MONAI Label server serving a shoulder_master_v3 model.")
        ioForm.addRow("MONAI Label URL:", self.monaiUrlEdit)

        self.monaiModelEdit = qt.QLineEdit(str(saved_model or "task11_universal"))
        self.monaiModelEdit.setToolTip("Model endpoint name on the MONAI Label server.")
        ioForm.addRow("MONAI model name:", self.monaiModelEdit)

        self.nnunetDirEdit = qt.QLineEdit(str(saved_nnunet or ""))
        self.nnunetDirEdit.setPlaceholderText("Path to local nnUNet_results trainer directory")
        self.nnunetDirEdit.setToolTip("Optional local nnU-Net v2 model folder (requires nnunetv2 & torch).")
        ioForm.addRow("Local nnU-Net dir:", self.nnunetDirEdit)

        self.showMarkupsChk = qt.QCheckBox("Display landmarks, axes & planes (Markups)")
        self.showMarkupsChk.setChecked(True)
        ioForm.addRow(self.showMarkupsChk)

        # --- 2. Advanced (optional external Python subprocess) ---
        self.advBox = qt.QGroupBox("Advanced (Optional External Python)")
        self.advBox.setCheckable(True)
        self.advBox.setChecked(saved_use_ext)
        self.layout.addWidget(self.advBox)
        advForm = qt.QFormLayout(self.advBox)

        self.pythonPathEdit = qt.QLineEdit(str(saved_py or ""))
        self.pythonPathEdit.setPlaceholderText("/path/to/python (leave unchecked to run inside Slicer)")
        self.pythonPathEdit.setToolTip(
            "By default SlicerMRIMetry runs directly inside 3D Slicer's Python using MRIMetryLib. "
            "Enable this section only if you want to delegate execution to an external Python environment."
        )
        advForm.addRow("External Python:", self.pythonPathEdit)

        self.checkDepsBtn = qt.QPushButton("Check / Install Slicer Python Dependencies")
        self.checkDepsBtn.clicked.connect(self.onCheckDepsClicked)
        advForm.addRow(self.checkDepsBtn)

        # --- 3. Actions ---
        btnRow = qt.QHBoxLayout()
        self.oneStepBtn = qt.QPushButton("Segment + Measure")
        self.oneStepBtn.setToolTip(
            "Run segmentation using the selected backend (largest_cc=False), load the labelmap, and compute morphometry."
        )
        self.oneStepBtn.clicked.connect(self.onOneStepClicked)
        btnRow.addWidget(self.oneStepBtn)

        self.segBtn = qt.QPushButton("Segment Only")
        self.segBtn.clicked.connect(self.onSegmentClicked)
        btnRow.addWidget(self.segBtn)

        self.runBtn = qt.QPushButton("Compute Morphometry")
        self.runBtn.setStyleSheet("font-weight: bold;")
        self.runBtn.clicked.connect(self.onRunClicked)
        btnRow.addWidget(self.runBtn)
        self.layout.addLayout(btnRow)

        self.statusLabel = qt.QLabel("Ready. Research use only — not a diagnostic device.")
        self.statusLabel.setWordWrap(True)
        self.layout.addWidget(self.statusLabel)

        # --- 4. Results table ---
        self.table = qt.QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["Metric", "Value", "Unit", "QC", "Notes"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.setMinimumHeight(240)
        self.layout.addWidget(self.table)

        # --- 5. Draft report ---
        repBox = qt.QGroupBox("Structured Draft Report (Research / Template Only)")
        self.layout.addWidget(repBox)
        repLayout = qt.QVBoxLayout(repBox)
        self.reportEdit = qt.QPlainTextEdit()
        self.reportEdit.setReadOnly(True)
        self.reportEdit.setMinimumHeight(160)
        repLayout.addWidget(self.reportEdit)

        # --- 6. Export ---
        expRow = qt.QHBoxLayout()
        self.exportBtn = qt.QPushButton("Export JSON / CSV / Registry / QC Images...")
        self.exportBtn.setEnabled(False)
        self.exportBtn.clicked.connect(self.onExportClicked)
        expRow.addWidget(self.exportBtn)
        self.layout.addLayout(expRow)

        self.layout.addStretch(1)
        self._updateBackendVisibility()

    def _updateBackendVisibility(self):
        mode = self.modeCombo.currentData
        self.monaiUrlEdit.setEnabled(mode == "monailabel")
        self.monaiModelEdit.setEnabled(mode == "monailabel")
        self.nnunetDirEdit.setEnabled(mode == "local_nnunet")

    def _saveSettings(self):
        settings = qt.QSettings()
        settings.setValue("MRIMetry/monaiUrl", self.monaiUrlEdit.text.strip())
        settings.setValue("MRIMetry/monaiModel", self.monaiModelEdit.text.strip())
        settings.setValue("MRIMetry/nnunetDir", self.nnunetDirEdit.text.strip())
        settings.setValue("MRIMetry/useExternalPython", "true" if self.advBox.isChecked() else "false")
        settings.setValue("MRIMetry/pythonPath", self.pythonPathEdit.text.strip())

    def _externalPythonOrNone(self) -> str | None:
        if self.advBox.isChecked():
            p = self.pythonPathEdit.text.strip()
            if p:
                return p
        return None

    def onCheckDepsClicked(self):
        try:
            missing = get_missing_dependencies()
            if not missing:
                slicer.util.infoDisplay("All required Python dependencies are installed in 3D Slicer.")
                return
            if ensure_dependencies(interactive=True):
                slicer.util.infoDisplay("Dependencies installed successfully.")
        except Exception as exc:
            slicer.util.errorDisplay(f"Dependency installation failed:\n{exc}")

    def onOneStepClicked(self):
        volNode = self.volumeSelector.currentNode()
        if volNode is None:
            slicer.util.errorDisplay("Please select an input MRI volume.")
            return
        self._saveSettings()
        mode = self.modeCombo.currentData
        if mode == "existing_masks":
            if self.maskSelector.currentNode() is not None:
                self.onRunClicked()
                return
            slicer.util.errorDisplay(
                "Select a MONAI Label or Local nnU-Net backend to run segmentation, "
                "or select an existing mask in the scene."
            )
            return

        ext_py = self._externalPythonOrNone()
        if ext_py is None and not ensure_dependencies(interactive=True):
            return

        monai_url = self.monaiUrlEdit.text.strip()
        monai_model = self.monaiModelEdit.text.strip() or "task11_universal"
        nnunet_dir = self.nnunetDirEdit.text.strip()
        side = self.sideCombo.currentData

        self.statusLabel.setText("Step 1/2: Running segmentation (largest_cc=False)...")
        slicer.app.processEvents()
        try:
            labelNode = self.logic.runSegmentation(
                volumeNode=volNode,
                mode=mode,
                monaiUrl=monai_url,
                monaiModel=monai_model,
                nnunetDir=nnunet_dir,
                externalPython=ext_py,
            )
            self.maskSelector.setCurrentNode(labelNode)
            self.statusLabel.setText("Step 2/2: Computing shoulder morphometry...")
            slicer.app.processEvents()
            out = self.logic.runMorphometry(
                volumeNode=volNode,
                maskNode=labelNode,
                mode="existing_masks",
                side=side,
                monaiUrl=monai_url,
                monaiModel=monai_model,
                nnunetDir=nnunet_dir,
                externalPython=ext_py,
            )
            self._showResult(out, prefix="Done (1-step)")
        except Exception as exc:
            self.statusLabel.setText(f"Pipeline error: {exc}")
            slicer.util.errorDisplay(f"MRI-metry pipeline error:\n{exc}")

    def onSegmentClicked(self):
        volNode = self.volumeSelector.currentNode()
        if volNode is None:
            slicer.util.errorDisplay("Please select an input MRI volume.")
            return
        self._saveSettings()
        mode = self.modeCombo.currentData
        if mode == "existing_masks":
            slicer.util.errorDisplay("Choose MONAI Label or Local nnU-Net as the segmentation backend.")
            return

        ext_py = self._externalPythonOrNone()
        if ext_py is None and not ensure_dependencies(interactive=True):
            return

        self.statusLabel.setText("Running segmentation (largest_cc=False)...")
        slicer.app.processEvents()
        try:
            labelNode = self.logic.runSegmentation(
                volumeNode=volNode,
                mode=mode,
                monaiUrl=self.monaiUrlEdit.text.strip(),
                monaiModel=self.monaiModelEdit.text.strip() or "task11_universal",
                nnunetDir=self.nnunetDirEdit.text.strip(),
                externalPython=ext_py,
            )
            self.maskSelector.setCurrentNode(labelNode)
            self.modeCombo.setCurrentIndex(0)
            self.statusLabel.setText(f"Segmentation complete: {labelNode.GetName()}")
        except Exception as exc:
            self.statusLabel.setText(f"Segmentation error: {exc}")
            slicer.util.errorDisplay(f"Segmentation error:\n{exc}")

    def onRunClicked(self):
        volNode = self.volumeSelector.currentNode()
        if volNode is None:
            slicer.util.errorDisplay("Please select an input MRI volume.")
            return
        self._saveSettings()
        ext_py = self._externalPythonOrNone()
        if ext_py is None and not ensure_dependencies(interactive=True):
            return

        mode = self.modeCombo.currentData
        maskNode = self.maskSelector.currentNode()
        if maskNode is not None:
            mode = "existing_masks"
        elif mode == "existing_masks":
            slicer.util.errorDisplay("Please select an existing mask/segmentation node, or choose a segmentation backend.")
            return

        self.statusLabel.setText("Computing shoulder MRI morphometry...")
        slicer.app.processEvents()
        try:
            out = self.logic.runMorphometry(
                volumeNode=volNode,
                maskNode=maskNode,
                mode=mode,
                side=self.sideCombo.currentData,
                monaiUrl=self.monaiUrlEdit.text.strip(),
                monaiModel=self.monaiModelEdit.text.strip() or "task11_universal",
                nnunetDir=self.nnunetDirEdit.text.strip(),
                externalPython=ext_py,
            )
            self._showResult(out, prefix="Done")
        except Exception as exc:
            self.statusLabel.setText(f"Morphometry error: {exc}")
            slicer.util.errorDisplay(f"Morphometry error:\n{exc}")

    def _showResult(self, out: dict, prefix: str = "Done"):
        self._last_out_dir = out["output_dir"]
        metrics = out["payload"].get("metrics", [])
        self._populateTable(metrics)
        self.reportEdit.setPlainText(out.get("draft_report_ru", ""))
        if self.showMarkupsChk.isChecked():
            self.logic.displayMarkups(out.get("landmarks", {}))
        self.exportBtn.setEnabled(True)
        meta = out["payload"].get("meta", {})
        self.statusLabel.setText(
            f"{prefix}: {meta.get('visit_id')} (side: {meta.get('side')}, metrics: {len(metrics)})"
        )

    def _populateTable(self, metrics: list):
        rows = [m for m in metrics if not isinstance(m.get("value"), dict)]
        self.table.setRowCount(len(rows))
        qc_colors = {
            "PASS": qt.QColor(215, 245, 220),
            "WARN": qt.QColor(255, 243, 205),
            "FAIL": qt.QColor(250, 215, 215),
        }
        for i, m in enumerate(rows):
            val = m.get("value")
            val_str = "null" if val is None else str(val)
            qc = m.get("qc", "PASS")
            note = m.get("reason") or m.get("caveat") or ""
            items = [
                qt.QTableWidgetItem(str(m.get("param_id", ""))),
                qt.QTableWidgetItem(val_str),
                qt.QTableWidgetItem(str(m.get("unit", ""))),
                qt.QTableWidgetItem(qc),
                qt.QTableWidgetItem(note),
            ]
            bg = qc_colors.get(qc)
            for col, it in enumerate(items):
                if bg is not None:
                    it.setBackground(bg)
                self.table.setItem(i, col, it)
        self.table.resizeColumnsToContents()

    def onExportClicked(self):
        if not self._last_out_dir:
            return
        dest = qt.QFileDialog.getExistingDirectory(self.parent, "Select export folder")
        if not dest:
            return
        dest_p = Path(dest)
        copied = []
        for fn in (
            "morphometry.json",
            "morphometry.csv",
            "registry_pathways_v1_1.json",
            "registry_pathways_v1_1.csv",
            "landmarks.json",
            "draft_report_ru.txt",
            "qc_axial.png",
            "qc_coronal.png",
            "qc_yview.png",
        ):
            src = Path(self._last_out_dir) / fn
            if src.is_file():
                shutil.copy2(src, dest_p / fn)
                copied.append(fn)
        slicer.util.infoDisplay(f"Exported {len(copied)} files to:\n{dest}\n\n" + ", ".join(copied))


class MRIMetryLogic(ScriptedLoadableModuleLogic):
    def _exportVolumeToNifti(self, node, out_path: Path) -> Path:
        ok = slicer.util.saveNode(node, str(out_path))
        if not ok or not out_path.is_file():
            raise RuntimeError(f"Failed to export node {node.GetName()} to {out_path}")
        return out_path

    def _exportMaskNode(self, maskNode, refVolumeNode, out_path: Path) -> Path:
        if maskNode.IsA("vtkMRMLLabelMapVolumeNode"):
            return self._exportVolumeToNifti(maskNode, out_path)
        if maskNode.IsA("vtkMRMLSegmentationNode"):
            tmp_lm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "__mrimetry_tmp_lm")
            try:
                slicer.modules.segmentations.logic().ExportVisibleSegmentsToLabelmapNode(
                    maskNode, tmp_lm, refVolumeNode
                )
                return self._exportVolumeToNifti(tmp_lm, out_path)
            finally:
                slicer.mrmlScene.RemoveNode(tmp_lm)
        raise ValueError(f"Unsupported mask node type: {maskNode.GetClassName()}")

    def _buildConfig(self, mode: str, monaiUrl: str, monaiModel: str, nnunetDir: str, work_dir: Path) -> dict:
        _ensure_lib_on_path()
        from shoulder_morpho.config import load_config

        cfg = load_config()
        cfg.setdefault("paths", {})["cache_dir"] = str(work_dir / "cache")
        inf = cfg.setdefault("inference", {})
        inf["mode"] = mode
        inf["largest_cc"] = False
        if monaiUrl:
            inf.setdefault("monailabel_urls", {})["task11"] = monaiUrl.strip()
        if monaiModel:
            inf["active_model"] = monaiModel.strip()
        if nnunetDir:
            loc = inf.setdefault("local_nnunet", {})
            loc["task11_model_dir"] = nnunetDir.strip()
            p = Path(nnunetDir.strip())
            if p.parent.parent.is_dir():
                loc["nnunet_results_dir"] = str(p.parent.parent)
        return cfg

    def runSegmentation(
        self,
        volumeNode,
        mode: str = "monailabel",
        monaiUrl: str = "",
        monaiModel: str = "task11_universal",
        nnunetDir: str = "",
        externalPython: str | None = None,
    ):
        work_dir = Path(tempfile.mkdtemp(prefix="slicer_mrimetry_seg_"))
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in volumeNode.GetName()) or "volume"
        in_nii = work_dir / f"{safe_name}.nii.gz"
        out_nii = work_dir / f"{safe_name}_mask.nii.gz"
        self._exportVolumeToNifti(volumeNode, in_nii)

        if externalPython:
            cmd = [
                externalPython, "-m", "shoulder_morpho.cli", "segment",
                "-i", str(in_nii),
                "-o", str(out_nii),
                "--mode", mode,
            ]
            if monaiUrl:
                cmd.extend(["--server-url", monaiUrl])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr[-800:] or proc.stdout[-800:] or f"Exit code {proc.returncode}")
        else:
            cfg = self._buildConfig(mode, monaiUrl, monaiModel, nnunetDir, work_dir)
            from shoulder_morpho.inference import SegmentationBackend

            backend = SegmentationBackend(cfg)
            pred_path = backend.get_or_predict_mask(in_nii, existing_mask_path=None)
            shutil.copy2(pred_path, out_nii)

        labelNode = slicer.util.loadLabelVolume(str(out_nii))
        labelNode.SetName(f"{volumeNode.GetName()}_Mask")
        return labelNode

    def runMorphometry(
        self,
        volumeNode,
        maskNode,
        mode: str = "existing_masks",
        side: str = "auto",
        monaiUrl: str = "",
        monaiModel: str = "task11_universal",
        nnunetDir: str = "",
        externalPython: str | None = None,
    ) -> dict:
        work_dir = Path(tempfile.mkdtemp(prefix="slicer_mrimetry_run_"))
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in volumeNode.GetName()) or "volume"
        in_nii = work_dir / f"{safe_name}.nii.gz"
        out_dir = work_dir / "out"
        self._exportVolumeToNifti(volumeNode, in_nii)

        mask_nii: Path | None = None
        if maskNode is not None:
            mask_nii = work_dir / f"{safe_name}_mask.nii.gz"
            self._exportMaskNode(maskNode, volumeNode, mask_nii)

        if externalPython:
            cmd = [
                externalPython, "-m", "shoulder_morpho.cli", "run",
                "-i", str(in_nii),
                "-o", str(out_dir),
                "--visit-id", safe_name,
                "--side", side,
                "--mode", mode,
            ]
            if monaiUrl:
                cmd.extend(["--server-url", monaiUrl])
            if mask_nii is not None:
                cmd.extend(["-m", str(mask_nii)])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr[-1000:] or proc.stdout[-1000:] or f"Exit code {proc.returncode}")
        else:
            cfg = self._buildConfig(mode, monaiUrl, monaiModel, nnunetDir, work_dir)
            from shoulder_morpho.pipeline import load_visit_from_paths, run_visit_morphometry

            visit = load_visit_from_paths(
                input_path=in_nii,
                mask_path=mask_nii,
                visit_id=safe_name,
                side=side,
                cfg=cfg,
            )
            run_visit_morphometry(visit, out_dir, cfg=cfg)

        payload = json.loads((out_dir / "morphometry.json").read_text(encoding="utf-8"))
        landmarks = json.loads((out_dir / "landmarks.json").read_text(encoding="utf-8"))
        draft_ru = (
            (out_dir / "draft_report_ru.txt").read_text(encoding="utf-8")
            if (out_dir / "draft_report_ru.txt").is_file()
            else ""
        )
        return {
            "output_dir": str(out_dir),
            "payload": payload,
            "landmarks": landmarks,
            "draft_report_ru": draft_ru,
        }

    def displayMarkups(self, landmarks: dict):
        """Display 3D landmarks, axes, and anatomical planes in the Slicer scene (RAS coordinates)."""
        for name in (
            "MRIMetry_Landmarks",
            "MRIMetry_AHD_2D_Line",
            "MRIMetry_Zanetti_Tangent",
            "MRIMetry_FossaFloor_Line",
            "MRIMetry_Glenoid_Plane",
            "MRIMetry_Acromion_Axis",
            "MRIMetry_Acromion_Reformat_Plane",
            "MRIMetry_Jin2026_Glenoid_Height",
            "MRIMetry_Jin2026_Glenoid_Width",
            "MRIMetry_Jin2026_Glenoid_Depth",
            "MRIMetry_Jin2026_Containment_Angle",
        ):
            existing = slicer.mrmlScene.GetFirstNodeByName(name)
            if existing is not None:
                slicer.mrmlScene.RemoveNode(existing)

        fid = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "MRIMetry_Landmarks")
        fid.GetDisplayNode().SetPointLabelsVisibility(True)
        fid.GetDisplayNode().SetSelectedColor(0.1, 0.8, 1.0)
        point_keys = [
            ("glenoid_origin", "O_G (Glenoid)"),
            ("head_center", "O_H (Head)"),
            ("glenoid_superior", "G_sup"),
            ("glenoid_inferior", "G_inf"),
            ("acromion_lateral_csa", "A_lat (CSA)"),
            ("acromion_centroid", "O_A (Acromion)"),
        ]
        for key, label in point_keys:
            pt = landmarks.get(key)
            if isinstance(pt, list) and len(pt) == 3:
                fid.AddControlPoint([float(pt[0]), float(pt[1]), float(pt[2])], label)

        def _add_line(node_name: str, k1: str, k2: str, color):
            p1, p2 = landmarks.get(k1), landmarks.get(k2)
            if isinstance(p1, list) and isinstance(p2, list) and len(p1) == 3 and len(p2) == 3:
                ln = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", node_name)
                ln.AddControlPoint([float(x) for x in p1])
                ln.AddControlPoint([float(x) for x in p2])
                ln.GetDisplayNode().SetSelectedColor(*color)

        _add_line("MRIMetry_AHD_2D_Line", "ahd_2d_acromion", "ahd_2d_head", (0.0, 0.9, 1.0))
        _add_line("MRIMetry_Zanetti_Tangent", "zanetti_p_spine", "zanetti_p_cor", (1.0, 0.3, 0.8))
        _add_line("MRIMetry_FossaFloor_Line", "fossa_floor_med", "fossa_floor_lat", (0.2, 0.9, 0.3))
        _add_line("MRIMetry_Acromion_Axis", "acromion_axis_p0", "acromion_axis_p1", (1.0, 0.6, 0.1))
        _add_line("MRIMetry_Jin2026_Glenoid_Height", "jin2026_height_sup", "jin2026_height_inf", (0.95, 0.25, 0.25))
        _add_line("MRIMetry_Jin2026_Glenoid_Width", "jin2026_width_ant", "jin2026_width_post", (0.25, 0.85, 0.95))
        _add_line("MRIMetry_Jin2026_Glenoid_Depth", "jin2026_depth_deepest_pt", "jin2026_depth_foot_pt", (0.95, 0.9, 0.2))

        pF, pG, pH = landmarks.get("jin2026_containment_F"), landmarks.get("jin2026_containment_G"), landmarks.get("jin2026_containment_H")
        if all(isinstance(p, list) and len(p) == 3 for p in (pF, pG, pH)):
            ang = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsAngleNode", "MRIMetry_Jin2026_Containment_Angle")
            ang.AddControlPoint([float(x) for x in pG])
            ang.AddControlPoint([float(x) for x in pF])
            ang.AddControlPoint([float(x) for x in pH])
            ang.GetDisplayNode().SetSelectedColor(0.85, 0.4, 1.0)

        og = landmarks.get("glenoid_origin")
        ng = landmarks.get("glenoid_normal")
        if isinstance(og, list) and isinstance(ng, list) and len(og) == 3 and len(ng) == 3:
            pl = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsPlaneNode", "MRIMetry_Glenoid_Plane")
            pl.SetOrigin([float(x) for x in og])
            pl.SetNormal([float(x) for x in ng])
            pl.SetSize(35.0, 35.0)
            pl.GetDisplayNode().SetOpacity(0.25)
            pl.GetDisplayNode().SetSelectedColor(1.0, 0.85, 0.2)
            pl.SetLocked(True)

        oa = landmarks.get("acromion_centroid")
        na = landmarks.get("acromion_reformat_normal")
        if isinstance(oa, list) and isinstance(na, list) and len(oa) == 3 and len(na) == 3:
            apl = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsPlaneNode", "MRIMetry_Acromion_Reformat_Plane")
            apl.SetOrigin([float(x) for x in oa])
            apl.SetNormal([float(x) for x in na])
            apl.SetSize(45.0, 45.0)
            apl.GetDisplayNode().SetOpacity(0.22)
            apl.GetDisplayNode().SetSelectedColor(1.0, 0.55, 0.1)
            apl.SetLocked(True)


class MRIMetryTest(ScriptedLoadableModuleTest):
    """Self-test using a synthetic 3D shoulder phantom (no patient data)."""

    def setUp(self):
        slicer.mrmlScene.Clear()

    def runTest(self):
        self.setUp()
        self.test_SyntheticPhantomMorphometry()

    def test_SyntheticPhantomMorphometry(self):
        self.delayDisplay("Starting SlicerMRIMetry synthetic phantom test")
        _ensure_lib_on_path()
        ensure_dependencies(interactive=False)

        import nibabel as nib
        import numpy as np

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

        # Humeral head (label 16), R=24 mm centered at (28, 0, 0)
        dist_h = np.sqrt((xg - 28.0) ** 2 + yg ** 2 + zg ** 2)
        m16 = (dist_h <= 24.0) & (zg >= -17.3)
        msk[m16] = 16

        # Glenoid (label 17) with -10 deg retroversion
        rad_v = np.radians(-10.0)
        n_g = np.array([np.cos(rad_v), np.sin(rad_v), 0.0])
        d_plane = xg * n_g[0] + yg * n_g[1]
        m17 = (np.abs(d_plane) <= 3.0) & ((yg ** 2) / (13.0 ** 2) + (zg ** 2) / (17.0 ** 2) <= 1.0)
        msk[m17] = 17

        # Scapula body (label 2)
        m2 = (xg >= -62.0) & (xg <= -3.0) & (np.abs(yg) <= 3.0) & (zg >= -25.0) & (zg <= 15.0)
        msk[m2 & (msk == 0)] = 2
        m2_spine = (xg >= -50.0) & (xg <= -5.0) & (yg >= -18.0) & (yg <= -3.0) & (zg >= 10.0) & (zg <= 22.0)
        msk[m2_spine & (msk == 0)] = 2

        # Acromion (label 19), AHD ~ 8 mm above humeral head top (z=24)
        m19 = (xg >= 10.0) & (xg <= 48.0) & (yg >= -15.0) & (yg <= 15.0) & (zg >= 32.0) & (zg <= 38.0)
        msk[m19 & (msk == 0)] = 19

        # Coracoid (label 20) and lateral clavicle M_20mm (label 18)
        m20 = (xg >= -8.0) & (xg <= 8.0) & (yg >= 14.0) & (yg <= 32.0) & (zg >= 6.0) & (zg <= 16.0)
        msk[m20 & (msk == 0)] = 20
        m18 = (xg >= -15.0) & (xg <= 5.0) & (yg >= 6.0) & (yg <= 18.0) & (zg >= 34.0) & (zg <= 42.0)
        msk[m18 & (msk == 0)] = 18

        # Supraspinatus muscle (label 4)
        m4 = (xg >= -45.0) & (xg <= 0.0) & (yg >= -8.0) & (yg <= 12.0) & (zg >= 6.0) & (zg <= 26.0)
        msk[m4 & (msk == 0)] = 4

        img[msk == 4] = 220.0
        img[(msk >= 16) & (msk <= 20)] = 120.0

        tmp = Path(tempfile.mkdtemp(prefix="slicer_mrimetry_test_"))
        vol_path = tmp / "phantom_T1_cor.nii.gz"
        msk_path = tmp / "phantom_mask.nii.gz"
        nib.save(nib.Nifti1Image(img, aff), str(vol_path))
        nib.save(nib.Nifti1Image(msk, aff), str(msk_path))

        volNode = slicer.util.loadVolume(str(vol_path))
        maskNode = slicer.util.loadLabelVolume(str(msk_path))

        logic = MRIMetryLogic()
        out = logic.runMorphometry(volumeNode=volNode, maskNode=maskNode, mode="existing_masks", side="R")
        by_id = {m["param_id"]: m for m in out["payload"]["metrics"]}

        self.assertIn("humeral_head_diameter_mm", by_id)
        self.assertIsNotNone(by_id["humeral_head_diameter_mm"]["value"])
        self.assertLess(abs(by_id["humeral_head_diameter_mm"]["value"] - 48.0), 1.5)

        self.assertIn("glenoid_version_friedman_2d_deg", by_id)
        self.assertIsNotNone(by_id["glenoid_version_friedman_2d_deg"]["value"])
        self.assertLess(abs(by_id["glenoid_version_friedman_2d_deg"]["value"] - (-10.0)), 3.5)

        self.assertIn("ahd_3d_mm", by_id)
        self.assertIsNotNone(by_id["ahd_3d_mm"]["value"])
        self.assertLess(abs(by_id["ahd_3d_mm"]["value"] - 8.0), 1.5)

        logic.displayMarkups(out["landmarks"])
        self.assertIn("glenoid_index_jin2026", by_id)
        self.assertIsNotNone(by_id["glenoid_index_jin2026"]["value"])
        self.assertIn("humeral_head_containment_angle_jin2026_deg", by_id)
        self.assertIsNotNone(by_id["humeral_head_containment_angle_jin2026_deg"]["value"])
        self.assertIsNotNone(slicer.mrmlScene.GetFirstNodeByName("MRIMetry_Landmarks"))
        self.assertIsNotNone(slicer.mrmlScene.GetFirstNodeByName("MRIMetry_Jin2026_Glenoid_Height"))
        self.assertIsNotNone(slicer.mrmlScene.GetFirstNodeByName("MRIMetry_Jin2026_Containment_Angle"))
        self.delayDisplay("SlicerMRIMetry synthetic phantom test passed!")
