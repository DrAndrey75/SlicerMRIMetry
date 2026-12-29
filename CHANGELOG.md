# Changelog

All notable changes to **SlicerMRIMetry** are documented in this file.

## [1.3.0] - 2026-12-29
### Added
- Full Jin et al. (JSES 2026, doi:10.1016/j.jse.2026.09.013) 3D glenoid morphometry family (`*_jin2026`): glenoid height, width, Glenoid Index (GI), version, inclination, axial glenoid depth, humeral head containment angle, inferior two-thirds glenoid circle diameter, and humeral head-to-glenoid diameter ratio (D/d).
- 3D Slicer Markups for Jin 2026 measurements: height line, width line, depth line, and containment angle (`vtkMRMLMarkupsAngleNode`).
- Explicit `ct_definition_on_mri` QC flag, thick-slice `WARN`, and medial scapula FOV-crop flag (`scapular_spine_surrogate_fov_cropped`).
- Concave glenoid synthetic phantom tests in `tests/test_synthetic.py` and `MRIMetryTest`.

## [1.2.1] - 2026-12-29
### Added
- Screenshots of the MRI-metry module and of the slice/3D views with landmark markups, captured on a synthetic shoulder phantom (no patient data).
- Screenshot URLs in the extension metadata and in the README.

## [1.2.0] - 2026-12-29
### Added
- Packaged as a standalone, self-contained 3D Slicer extension (`CMakeLists.txt`, `MRIMetryLib/`, `Resources/`, `MRIMetry/`, Apache-2.0 license, `CITATION.cff`, `extensions-index/SlicerMRIMetry.json`).
- In-process execution inside 3D Slicer's Python with automatic `slicer.util.pip_install` confirmation dialog (no external conda environment required).
- Offline mode for existing LabelMap/Segmentation nodes, configurable MONAI Label server URL, optional local nnU-Net v2 folder, and optional advanced external Python subprocess mode.
- Bundled `shoulder_master_v3.json` label schema (labels 0–37).
- Acromion morphometry via 7 oblique-sagittal MPR reformats along the acromion's own PCA axis, multi-plane volume fusion, continuous metrics (concavity depth, curvature κ, anterior hook angle), borderline Bigliani flag, and 3D Markups visualization of the acromion axis and reformat plane.
- Self-contained `MRIMetryTest` using a synthetic 3D shoulder phantom (no patient data).

## [1.1.0] - 2026-12-29
### Fixed
- Corrected oblique coronal vs. oblique sagittal plane disambiguation.
- Moved landmark extraction to a 1 mm isotropic grid and added MPR fallback for Y-view localization.
- Improved glenoid inclination supraspinatus fossa floor detection and 1-step segment + measure workflow.

## [1.0.0] - 2026-12-29
### Added
- Initial P0 shoulder MRI morphometry pipeline (`bones.py`, `acromion.py`, `muscles.py`, `qc_viz.py`, `registry.py`, `report.py`), CLI, and 3D Slicer scripted module.
