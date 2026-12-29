# SlicerMRIMetry

**SlicerMRIMetry** is an open-source 3D Slicer extension for automated shoulder MRI morphometry from multi-class anatomical segmentations (`shoulder_master_v3`, labels `0–37`).

> **Research Use Only — Not a Medical Device.**
> All measurements and structured draft reports produced by SlicerMRIMetry are intended solely for research and educational use. They are **not** clinical diagnoses, **not** cleared for clinical decision-making, and require verification by a qualified specialist.

- **Homepage & source:** https://github.com/DrAndrey75/SlicerMRIMetry
- **Maintainer:** GitHub [@DrAndrey75](https://github.com/DrAndrey75)
- **Author:** Andrey Zhilyakov, Ural State Medical University
- **License:** Apache-2.0 (see [LICENSE](LICENSE))
- **Model weights:** **Not distributed.** SlicerMRIMetry contains code, label schema, and configuration only. You can run it offline on any existing segmentation/labelmap in 3D Slicer or connect your own MONAI Label server / local nnU-Net v2 model.

---


![MRI-metry module with the results table and QC colours on a synthetic shoulder phantom](Screenshots/mrimetry_module_phantom.png)

![Slice and 3D views with landmark, axis, and plane markups on the same synthetic phantom](Screenshots/mrimetry_landmarks_phantom_views.png)

The screenshots use a synthetic phantom only. They contain no patient data.

## Features & Computed Metrics

SlicerMRIMetry builds an anatomical scapular coordinate system on a 1 mm isotropic grid and computes bone, acromion, and rotator-cuff muscle morphometry:

### 1. Glenohumeral & Bone Morphometry (`bones.py`)
| Parameter ID | Description & Method / Reference | Unit |
|---|---|---|
| `humeral_head_diameter_mm`, `humeral_head_radius_mm` | Robust 3D sphere fit to humeral head (label 16) | mm |
| `glenoid_version_friedman_2d_deg`, `glenoid_version_3d_deg` | Glenoid version relative to Friedman scapular axis (2D axial & 3D PCA plane) | deg |
| `glenoid_inclination_maurer_beta_deg`, `glenoid_inclination_3d_deg`, `rsa_angle_deg` | Glenoid inclination (Maurer β-angle against supraspinatus fossa floor, 3D inclination, Reverse Shoulder Arthroplasty angle) | deg |
| `glenoid_height_mm`, `glenoid_width_mm` | Superoinferior height and anteroposterior width of glenoid (label 17) | mm |
| `subluxation_walch_ghsi_pct`, `subluxation_terrier_shsi_pct`, `superior_migration_mm` | Posterior humeral head subluxation (Walch GHSI, Terrier SHSI) and superior migration Δ_SI | %, mm |
| `ahd_2d_cor_mm`, `ahd_3d_mm` | Acromiohumeral distance (2D coronal projection and 3D minimum surface distance) | mm |
| `chd_3d_mm` | Coracohumeral distance (3D minimum distance between coracoid and humeral head) | mm |
| `bone_volumes_cm3` | Volumes of bone structures and fragments (labels 1–3, 16–20; lateral clavicle `M_20mm`) | cm³ |


### 1b. 3D Glenoid Morphometry — Jin et al. (JSES 2026) Family (`glenoid_jin2026.py`)

Implemented following Jin H, Pang L, Chen S, Zhang G, Li J, Huang Y, Tang X, *"Association between glenohumeral bony morphology and anterior shoulder instability: an advanced three-dimensional analysis"*, **J Shoulder Elbow Surg** 2026 (doi:10.1016/j.jse.2026.09.013).

> **CT-to-MRI Caveat:** These six parameters were defined on 1 mm 3D CT reconstructions. When applied to MRI masks, every metric carries the `ct_definition_on_mri` QC flag, thick clinical slices (> 2.5 mm) trigger `WARN`, and cropped medial scapular borders flag the scapular spine surrogate (`scapular_spine_surrogate_fov_cropped`). Literature values below are **CT control cohort statistics quoted for reference only** and must **not** be used as normative MRI thresholds.

| Parameter ID | Article Definition & Implementation | Unit | CT Control Reference (Jin et al., 2026) |
|---|---|---|---|
| `glenoid_height_mm_jin2026`, `glenoid_width_mm_jin2026`, `glenoid_index_jin2026` | En-face maximal SI height (h), maximal AP width (w), and Glenoid Index GI = h/w (Fig. 1a) | mm, ratio | GI: 1.32 ± 0.10 |
| `glenoid_inclination_jin2026_deg` | Angle θ − 90° between glenoid pole line l_C and scapular spine/fossa axis l_AB in posterior scapular view; positive = superior tilt (Fig. 1b) | deg | 6.0° (IQR 4.1°–7.8°) |
| `glenoid_version_jin2026_deg` | Friedman axial glenoid version α − 90°; positive = anteversion, negative = retroversion (Fig. 2a) | deg | −1.4° (IQR −3.0° to +1.1°) |
| `humeral_head_containment_angle_jin2026_deg` | Angle ∠GFH on the standardized axial plane from humeral head center F to anterior (G) and posterior (H) glenoid rims (Fig. 2b) | deg | 60.8° ± 2.2° |
| `glenoid_depth_mm_jin2026` | Maximum perpendicular distance d from anterior–posterior rim chord l_IJ to the deepest point on the axial glenoid concavity (Fig. 2c) | mm | 3.6 ± 0.9 mm |
| `glenoid_inferior_circle_diameter_mm_jin2026`, `head_to_glenoid_diameter_ratio_jin2026` | Best-fit circle diameter d of the inferior two-thirds of the glenoid rim and humeral head sphere-to-glenoid diameter ratio D/d (Fig. 3) | mm, ratio | D/d: 1.71 (IQR 1.61–1.79) |

### 2. Acromion Morphometry (`acromion.py`)
| Parameter ID | Description & Method / Reference | Unit |
|---|---|---|
| `bigliani_type`, `bigliani_borderline` | Bigliani type (I flat / II curved / III hooked) computed from **7 oblique-sagittal MPR reformats along the acromion's own PCA axis** (median across reformats) with borderline flag | category / bool |
| `acromion_slope_deg` | Acromion inferior surface slope along the PCA-axis oblique-sagittal reformats | deg |
| `acromion_concavity_depth_mm` | Continuous undersurface concavity depth | mm |
| `acromion_curvature_1_per_m` | Continuous undersurface curvature κ (radius `R = 1000 / |κ|` mm) | 1/m |
| `acromion_hook_angle_deg` | Anterior hook inflection angle | deg |
| `laa_banas_deg` | Lateral acromion angle (Banas, RANSAC fit to acromion undersurface) | deg |
| `csa_3d_deg` | Critical shoulder angle (Moor, 3D projection onto scapular plane) | deg |

### 3. Rotator Cuff Muscle Morphometry (`muscles.py`)
| Parameter ID | Description & Method / Reference | Unit |
|---|---|---|
| `y_view_found` | Automated scapular Y-view localization with 1 mm MPR reformat fallback | bool |
| `tangent_sign_zanetti` | Zanetti tangent sign on Y-view | positive / negative |
| `occupation_ratio_thomazeau` | Thomazeau supraspinatus occupation ratio on Y-view | ratio |
| `y_ssp_area_mm2`, `y_fossa_area_mm2` | Cross-sectional area of supraspinatus and supraspinatus fossa on Y-view | mm² |
| `goutallier_proxy_ssp/isp/ssc/tm`, `gfdi_proxy` | Quantitative T1-weighted fatty infiltration proxy (Goutallier/Fuchs grade & GFDI; N4ITK bias-corrected, automatically disabled on fat-suppressed sequences) | grade |
| `muscle_volumes_cm3` | 3D volumes of segmented shoulder muscles (labels 4–15, 36–37) | cm³ |

### 4. Outputs & 3D Visualization
- **3D Slicer Markups:** Glenoid center & plane, humeral head center, AHD line, Zanetti tangent, fossa floor, acromion PCA axis & reformat plane.
- **Exports:** `morphometry.json`, `morphometry.csv`, `landmarks.json`, `qc_axial.png`, `qc_coronal.png`, `qc_yview.png`, optional Pathways Shoulder v1.1 registry mapping (`registry_pathways_v1_1.json/csv`), and a deterministic template-based Russian draft report (`draft_report_ru.txt`).

---

## Quality Control (QC) Semantics

- **`null ≠ 0`:** Whenever a structure is missing, cropped out of the field of view, or fails geometric sanity checks, its metric value is emitted as `null` (empty in CSV), **never** `0`.
- **QC flags:** Every metric carries an explicit status:
  - `PASS` — reliable geometry and sequence type.
  - `WARN` — computed, but with a documented caveat (e.g., thick slices > 4.5 mm, borderline Bigliani classification, limited medial scapula coverage, or single-plane input).
  - `FAIL` — measurement suppressed (`value: null`) with a human-readable `reason`.
- **Fat-suppressed MRI safeguard:** T1 Goutallier/GFDI proxies are automatically refused on PD-FS / T2-FS / STIR volumes.

---

## Installation

### Option 1: Install from the Slicer Extensions Manager
Once listed in the 3D Slicer Extensions Catalog:
1. Open 3D Slicer 5.12 (or newer).
2. Open **View → Extensions Manager**, search for **SlicerMRIMetry**, and click **Install**.
3. Restart 3D Slicer. The module appears under **Quantification → MRI-metry (Shoulder Morphometry)**.

### Option 2: Quick Install from Source
No CMake compilation is required for scripted modules:
```bash
git clone https://github.com/DrAndrey75/SlicerMRIMetry.git
cd SlicerMRIMetry
Slicer --no-main-window --python-script install_mrimetry.py
```
Restart 3D Slicer. Use `--uninstall` to remove the module path.

### Option 3: Manual Source Path
1. Clone this repository.
2. In 3D Slicer, open **Edit → Application Settings → Modules → Additional module paths**.
3. Add the `MRIMetry` folder from the repository (keep `MRIMetryLib/` and `Resources/` beside it).
4. Restart 3D Slicer.

### Python Dependencies
SlicerMRIMetry runs **directly inside 3D Slicer's embedded Python** — no external conda environment or PyTorch installation is required for morphometry or MONAI Label inference.
On first run, if any pure-Python dependency (`nibabel`, `scipy`, `scikit-image`, `pyyaml`, `matplotlib`, `requests`, `SimpleITK`) is missing, the module asks for your confirmation and installs it via `slicer.util.pip_install`.

---

## Usage

### 1. Offline Mode (Existing Segmentation / Labelmap)
1. Load a shoulder MRI volume and its corresponding `shoulder_master_v3` LabelMap or Segmentation node into 3D Slicer.
2. Open **Quantification → MRI-metry (Shoulder Morphometry)**.
3. Select the **MRI volume** and **Mask / Segmentation**, keep **Use existing mask in scene (offline)**, and click **Compute Morphometry**.

### 2. Using Your Own MONAI Label Server
No segmentation model weights are bundled with this repository. To run one-step segmentation + morphometry with your own server:
1. Deploy a MONAI Label server exposing a `shoulder_master_v3` model (e.g., `/infer/<model_name>`) that accepts `largest_cc=false`.
   - **Important:** `largest_cc` **must** be `false` so that `os acromiale` and bony fragments are preserved.
2. In the module UI, choose **MONAI Label server**, enter your server URL (e.g. `http://<your-server>:8111`) and model name, then click **Segment + Measure**.

### 3. Local nnU-Net v2 Backend (Optional)
If you have `nnunetv2` and `torch` installed and your own trained `shoulder_master_v3` weights, select **Local nnU-Net v2 model folder** and point to the trainer directory.

### 4. Standalone Tests (Synthetic Phantom)
Run the synthetic phantom test suite with pytest or inside Slicer:
```bash
# Standalone Python
pytest tests/test_synthetic.py

# Inside 3D Slicer
Slicer --no-main-window --additional-module-paths /path/to/SlicerMRIMetry/MRIMetry \
  --python-code "import MRIMetry; t = MRIMetry.MRIMetryTest(); t.runTest(); slicer.util.exit(0)"
```

---

## Label Schema (`shoulder_master_v3`, labels 0–37)

The full machine-readable schema (IDs, names, groups, colors, and whole-bone unions) is shipped in [`Resources/label_schemas/shoulder_master_v3.json`](Resources/label_schemas/shoulder_master_v3.json).

- **`0`**: Background
- **`1–3`**: Bone remainders outside sub-structures (`humerus_rest`, `scapula_rest`, `clavicle_rest`)
- **`4–15`**: Shoulder & arm muscles (supraspinatus `4`, infraspinatus `5`, subscapularis `6`, deltoid `7`, biceps `8`, brachialis `9`, coracobrachialis `10`, latissimus dorsi `11`, pectoralis major `12`, teres major `13`, teres minor `14`, triceps `15`)
- **`16–20`**: Bone sub-structures (`humeral_head_to_surgical_neck` `16`, `glenoid` `17`, `lateral_clavicle_20mm` `18` using the `M_20mm` boundary, `acromion` `19`, `coracoid` `20`)
- **`21–28`**: Rotator cuff tendons (intramuscular & extramuscular)
- **`29–32, 35`**: Rotator cuff tears & complete LHB tear *(reserved in schema; tear morphometry is deferred in v1.2)*
- **`33–34`**: Long head of biceps tendon (intra- / extra-articular)
- **`36–37`**: Biceps short head & long head belly

---

## Known Limitations on Thick Clinical Slices

- **Thick-slice clinical MRI (3.5–5 mm):** Although v1.2 computes landmarks on a 1 mm isotropic grid and evaluates acromion shape across 7 PCA-axis oblique-sagittal reformats, anterior acromion hook angles and borderline Bigliani types remain sensitive to through-plane partial volume averaging. Borderline cases are explicitly flagged (`bigliani_borderline = true`).
- **Limited field of view:** If the medial scapular border is outside the FOV, Y-view localization and Friedman version may be marked `WARN` or `FAIL` (`null`).
- **Single-series vs. multi-series visits:** Running inside the Slicer UI on a single series may flag metrics belonging to other anatomical planes; multi-series visit fusion is supported via the Python library / CLI (`MRIMetryLib/shoulder_morpho/cli.py`).

---

## Citation & License

Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).

```bibtex
@software{zhilyakov2026slicermrimetry,
  author       = {Zhilyakov, Andrey},
  title        = {SlicerMRIMetry: Automated Shoulder MRI Morphometry Extension for 3D Slicer},
  year         = {2026},
  version      = {1.2.0},
  institution  = {Ural State Medical University},
  url          = {https://github.com/DrAndrey75/SlicerMRIMetry}
}
```

---

## Краткое описание на русском

**SlicerMRIMetry** — расширение 3D Slicer для автоматической МРТ-морфометрии плечевого сустава по многоклассовым сегментациям (`shoulder_master_v3`, метки `0–37`). Поддерживает расчёт по уже загруженной в сцену маске (полностью офлайн), через собственный сервер MONAI Label (с `largest_cc=False`) или локальную модель nnU-Net v2. Веса нейросетей и данные пациентов в репозиторий не включены. Расширение предназначено исключительно для исследовательских целей и не является медицинским изделием.
