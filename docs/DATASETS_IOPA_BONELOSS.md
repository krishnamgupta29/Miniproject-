# DENTRACE Phase A — IOPA Dataset Audit (`DenPAR` & `RCT-PEARL`)

**Audit Date:** 2026-11-26  
**Seed:** `42` (`docs/denpar_splits_seed42.json`, `docs/rct_pearl_splits_seed42.json`)  
**Audit Script:** `ml/iopa/audit_iopa_datasets.py`  
**Visual Overlays:** `C:\temp_iopa\audit\denpar\` (`12` random overlays) & `C:\temp_iopa\audit\rctpearl\` (`12` random overlays)

---

## 0. Physical Storage & Host Verification

Windows API (`GetFinalPathNameByHandleW`, `GetDiskFreeSpaceExW`) confirmed prior to processing:
- `D:\mini` -> `\\?\C:\mini` (NTFS junction to physical `C:`)
- `D:\mini\datasets` -> `\\?\C:\mini\ml\datasets` (physical `C:`)
- **Physical `C:` free space:** `76.00 GB / 456.42 GB`
- **Physical `D:` free space:** `0.58 GB / 19.53 GB` (untouched; all runs, checkpoints, derived YOLO datasets, and previews stored strictly on `C:\`)

---

## 1. Dataset 1 — DenPAR (`DenPAR Radiographs Dataset`)

### 1.1 Inventory, File Counts & Image Properties
- **Folder Path:** `D:\mini\datasets\DenPAR Radiographs Dataset\Dataset` (`1,000` usable radiographs; passes `>= 200` gate)
- **Author Subfolders:** `Training` (`650`), `Validation` (`150`), `Testing` (`200`)
- **Image Format / Bit Depth:** All `1,000` files are 8-bit RGB JPEGs (`mode=RGB`, `bit_depth=8`).
- **Dimensions:** `191` unique pixel sizes (`W x H`). Top resolutions: `1171x886` (`392`), `885x1167` (`152`), `1168x883` (`123`), `1168x886` (`77`), `886x1171` (`33`), `885x1168` (`15`).
- **EXIF Metadata:** Only `Orientation` tag on `2` images; top-right stamp zones and patient identifiers are blurred/scrubbed in pixel data.
- **Bundled Licence Files:** No `LICENSE`, `README`, or `.txt` notice exists inside `DenPAR Radiographs Dataset`; COCO JSON `licenses` fields are `None`. Academic citation & Zenodo attribution (Rasnayaka et al., "DenPAR: Annotated Intra-Oral Periapical Radiographs Dataset for Machine Learning", *Scientific Data* (2025); Zenodo record 16645076) notes CC BY 4.0.

### 1.2 Annotation Formats, Classes & Tooth Identity Storage
Each radiograph `<id>` has up to five annotation artifacts plus an Excel workbook (`Characteristics of radiographs included.xlsx`, `1,000` rows):
1. `Key Points Annotations/{id}.json`:
   - `bboxes`: unordered list of `[x1, y1, x2, y2]` tooth boxes (`4,402` total across `1,000` images).
   - `CEJ_Points`: flat radiograph-level array of `[x, y]` cementoenamel junction points (`6,119` total), **not grouped or keyed per tooth**.
   - `Apex_Points`: flat radiograph-level array of `[x, y]` root apex points (`4,490` total; multi-rooted molars carry 2–3 apex points), **not grouped or keyed per tooth**.
2. `Bone Level Annotations/{id}.json` + merged `coco_format_bonelines_{train,val,test}.json`:
   - `Bone_Lines`: flat array of `3,386` interproximal alveolar crest polylines (`13,510` vertices total), each tracing the bone ridge from one root surface across the interproximal space to the adjacent root (or radiograph margin for terminal edentulous spans). Merged COCO class: `[{"id": 1, "name": "bone"}]` (`2,208 + 519 + 658 = 3,385` polyline strips).
3. `Masks (Tooth-wise)/coco_format_instances_{train,valid,test}.json` + per-tooth PNG masks:
   - COCO class `[{"id": 1, "name": "tooth"}]` contains **`4,402`** polygon masks matching `Key Points Annotations` `bboxes` `1:1` in exact order (verified on 50 sampled images: `212/212` count match).
   - Folder `Masks (Tooth-wise)/{id}/` holds `4,401` individual PNGs (`Training/803` has `4` bboxes / `4` COCO polygons but `3` PNG mask files).
4. `Masks (Radiograph-wise)/{id}.png`: Semantic union tooth masks (`1,000` PNGs).
5. **Tooth Identity & Anatomical Position:** Per-tooth FDI labels are **NOT** bound to individual bounding boxes or masks. Only radiograph-level metadata (`Arch`: `Lower=590`, `Upper=410`; `Site`: `Right=398`, `Left=380`, `Anterior=222`; comma-separated `FDI notation of fully/partially visible teeth`) is stored in `Characteristics of radiographs included.xlsx`.

### 1.3 Data Integrity, Duplicates & Grouped Splits (`seed=42`)
- **Corrupt / Missing / Unparsable Files:** `0` corrupt JPEGs, `0` missing keypoint/boneline JSONs, `0` unparsable files (`1` missing individual mask PNG in `Training/803`, fully present in COCO JSON).
- **Duplicate Leakage Found in Author Splits:** Connected-component clustering (exact MD5 + perceptual 64-bit dHash Hamming distance `<= 2` at equal `W x H`) found **`13` duplicate/near-duplicate pairs** (`987` unique clusters across `1,000` images), including **`9` exact MD5 pairs**, of which **`4` exact MD5 pairs crossed the authors' `Training / Validation / Testing` split boundaries**.
- **Cleaned 70/15/15 Split (`docs/denpar_splits_seed42.json`):** Grouped by MD5/dHash cluster (since no patient ID exists in metadata or EXIF): **`700 train / 150 val / 150 test`** with zero duplicate leakage across splits.

### 1.4 Tooth-to-Landmark Assignment & Ground-Truth RBL Sanity Check
Initial naive bounding-box matching suffered cross-tooth CEJ steals on tilted molars where bounding boxes overlap. Switching to **tooth-polygon Voronoi assignment** (`cv2.pointPolygonTest` signed distance across `coco_format_instances` polygons, max exterior margin `22–24 px`, splitting `left` vs `right` by tooth polygon centroid and picking the primary apical tip along root centerline) produced clean anatomical pairing verified by eye across all `12` random overlays in `C:\temp_iopa\audit\denpar\`:
- `4,402` total teeth: `3,275` (`74.4%`) have paired apex, `3,786` (`86.0%`) have `>=1` CEJ, `2,194` both CEJs, `3,782` `>=1` bone crest, `2,189` both crests, **`1,653` teeth (`37.6%`)** carry all 5 landmarks simultaneously (`cej_left, cej_right, crest_left, crest_right, apex`).
- **Side-Level Raw Euclidean RBL (`dist(CEJ, crest) / dist(CEJ, apex) * 100`, `n = 4,565` side pairs):**
  - Raw min `0.0001%`, median `13.14%`, mean `18.87%`, max `160.63%`.
  - Stage counts across all `4,565` raw side measurements: `<15%`: `2,575` (`56.4%`), `15–33%`: `1,228` (`26.9%`), `>33%`: `762` (`16.7%`).
  - **Flagged Impossible / Coronal Values:** **`309 / 4,565` (`6.8%`)** had negative projection along the CEJ-to-apex vector (`proj_pct < 0`, range `-91.36%` to `0%`, median `-4.58%`, with `163/309 >= -5.0%`), occurring when healthy intact bone crest annotation points sit slightly coronal to CEJ or beside a tilted/submerged tooth ridge. All **`3` raw values `> 100%`** (`max 160.63%`) came from those negative coronal-ridge anomalies; when restricted to non-coronal vectors (`proj >= 0`), **`0` pairs exceeded `100%`**.
  - **Tooth-Level Max Valid Side (`n = 2,770` teeth with `proj >= 0`):** `min = 0.00%`, `median = 14.94%`, `max = 100.00%`; bands `<15%`: `1,391`, `15–33%`: `826`, `>33%`: `553`.

### 1.5 Step 2 Architecture Choice Justification (`YOLOv8-pose`)
`YOLOv8-pose` (`kpt_shape: [5, 3]`, keypoints `[cej_left, cej_right, crest_left, crest_right, apex]`, `flip_idx: [1, 0, 3, 2, 4]`) is selected over a plain whole-image heatmap network because:
1. Periapical radiographs contain multiple tilted, overlapping teeth (`4.4` per radiograph on average). Unconditioned whole-image heatmaps cannot uniquely group interproximal CEJs and crests to tooth instance $k$ vs $k+1$ across edentulous gaps or overlapping roots.
2. `YOLOv8-pose` predicts each tooth instance bbox jointly with its own anatomical keypoints, naturally handles partial keypoint visibility (`v=0` loss masking for edge teeth missing one side crest or cut-off apex), and supports exact symmetric horizontal flip augmentation via `flip_idx=[1, 0, 3, 2, 4]`.

---

## 2. Dataset 2 — RCT-PEARL (`D:\mini\datasets\Dataset`)

### 2.1 Inventory, File Counts & Image Properties
- **Folder Path:** `D:\mini\datasets\Dataset` (`1,311` usable radiographs; passes `>= 200` gate)
- **Author Subfolders:** `Training` (`852`), `Validation` (`197`), `Testing` (`262`)
- **Image Format / Bit Depth:** All `1,311` files are 8-bit RGB JPEGs (`mode=RGB`, `bit_depth=8`).
- **Dimensions:** `29` unique dimensions (`885x1167` [534], `1171x886` [399], `1168x883` [116], `1168x886` [78], `886x1171` [46]).
- **EXIF Metadata:** `ImageWidth/ImageLength/Orientation/ExifOffset` on `2` images only; patient stamps top-right blurred out.
- **Bundled Licence Files:** No `LICENSE` or `README` file inside folder; Zenodo record `24033967` metadata records CC BY 4.0.

### 2.2 Annotation Schema & Visual Audit Notes
Each JSON (`Annotations/{id}.json`) matches `Image Wise Masks` and `Treated Tooth Wise Masks`:
- **Structural Entities:**
  - `treated_teeth`: `1,585` polygons + `bbox` (`0` empty polygons), per-tooth `labels.coronal_restoration`.
  - `fillings`: `2,241` canal filling polygons + `bbox` (`0` empty polygons), per-filling `labels`: `obturation_length`, `lateral_adaptation`, `preparation_irregularities`, `voids`.
  - `root_apex_points`: `2,257` `[x, y]` apex coordinates (`1.42` apexes per treated tooth, pixel-accurate on visually audited images).
  - `separated_instruments`: `42` small elongated canal polygons.
  - `missed_canals`: `8` polygons.
- **Visual Audit (`C:\temp_iopa\audit\rctpearl\`):** Ground-truth polygons and apex points trace roots and gutta-percha cleanly; however, occasional partially cropped peripheral treated molars (e.g., left molar on `#445`) are unannotated in source JSONs.

### 2.3 Duplicates & Cross-Dataset Overlap
- **Duplicate Leakage Found in Author Splits:** Cluster analysis (MD5 + dHash `<= 2`, equal `W x H`) found **`79` duplicate pairs** (`1,232` unique clusters across `1,311` images), **`78` exact MD5 pairs**, of which **`35` exact MD5 pairs crossed original `Training / Validation / Testing` split boundaries**.
- **Cross-Dataset Overlap (`DenPAR` vs `RCT-PEARL`):** **`0`** exact byte MD5 matches, **`11`** exact perceptual dHash (`64-bit`) image matches across the two datasets, confirming shared clinic radiograph sources across the Zenodo releases.
- **Cleaned 70/15/15 Split (`docs/rct_pearl_splits_seed42.json`):** Cluster-grouped: **`918 train / 197 val / 196 test`** (`1,311` total, zero duplicate leakage across splits).

### 2.4 Class & Quality Attribute Distributions (`seed=42` Splits) & Step 3 Eligibility

Rule from project specification: train/evaluate attribute classification **only when at least 30 positives exist in BOTH `train` and `test`** (never call anything "failure"; output label prefix `"suspected inadequate obturation (<attribute>)"`).

| Entity / Attribute | Value / Class | Total (`n=1311` imgs) | Train (`918`) | Val (`197`) | Test (`196`) | Eligible (`>=30` train & test)? |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Instance** `treated_tooth` | Polygon | 1,585 | 1,097 | 246 | 242 | **YES** (YOLOv8-seg class 0) |
| **Instance** `root_filling` | Polygon | 2,241 | 1,564 | 334 | 343 | **YES** (YOLOv8-seg class 1) |
| **Point** `root_apex_points` | Keypoint | 2,257 | 1,560 | 344 | 353 | Optional (`2,257` vs `2,241` fillings) |
| **Instance** `separated_instruments` | Polygon | 42 | 30 | 5 | **7** | **NO — Not measured** (`7 < 30` test) |
| **Instance** `missed_canals` | Polygon | 8 | **4** | 1 | **3** | **NO — Not measured** (`4 < 30` train, `3 < 30` test) |
| **Tooth** `coronal_restoration` | `Inadequate` (pos) | 981 | 685 | 150 | 146 | **YES** (`Adequate`: 412 / 96 / 96) |
| **Filling** `obturation_length` | `Underfilled` | 795 | 556 | 111 | 128 | **YES** (or combined Inadequate) |
| **Filling** `obturation_length` | `Overfilled` | 181 | 129 | 28 | **24** | **NO per-class** (`24 < 30` test); combined `!= Correct` = **157 test (`YES`)** |
| **Filling** `obturation_length` | `Undefined` | 33 | 26 | 2 | **5** | Excluded/merged into non-`Correct` check |
| **Filling** `lateral_adaptation` | `Incorrect` (pos) | 496 | 340 | 82 | 74 | **YES** (`Correct`: 1,224 / 252 / 269) |
| **Filling** `voids` | `Present` (pos) | 569 | 390 | 92 | 87 | **YES** (`Absent`: 1,174 / 242 / 256) |
| **Filling** `preparation_irregularities` | `Present` (pos) | 182 | 127 | 28 | **27** | **NO — Not measured** (`27 < 30` test) |
