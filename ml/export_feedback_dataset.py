"""Export clinician-reviewed feedback events into an anonymized local YOLO dataset.

Requires explicit confirmation and warns that burned-in pixel text on radiographs
must be visually inspected before any sharing. Strips patient identifiers, study IDs,
reviewer names, and DICOM/PNG metadata headers during export.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import settings

YOLO_SEG_CLASSES = ["impacted_tooth", "caries", "periapical_lesion", "deep_caries"]
CLASS_TO_IDX = {name: i for i, name in enumerate(YOLO_SEG_CLASSES)}


def confirm_export_prompt(force_yes: bool = False) -> bool:
    if force_yes:
        return True
    print(
        "\n[WARNING] Exported images will have metadata & patient IDs stripped, "
        "but burned-in text painted onto radiograph pixels MUST be visually inspected before sharing."
    )
    reply = input("Type 'EXPORT' to proceed with writing anonymized training samples: ").strip()
    return reply == "EXPORT"


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def geometry_to_yolo_line(cls_idx: int, geom_ref: dict | None, img_w: int, img_h: int) -> str | None:
    if not geom_ref or img_w <= 0 or img_h <= 0:
        return None
    poly = geom_ref.get("polygon")
    if isinstance(poly, list) and len(poly) >= 3:
        coords = []
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                coords.append(f"{_clamp01(pt[0] / img_w):.6f}")
                coords.append(f"{_clamp01(pt[1] / img_h):.6f}")
        if len(coords) >= 6:
            return f"{cls_idx} " + " ".join(coords)

    bbox = geom_ref.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x1, y1, x2, y2 = [float(x) for x in bbox]
        if x2 <= x1 or y2 <= y1:
            return None
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        coords = [
            f"{_clamp01(px / img_w):.6f} {_clamp01(py / img_h):.6f}"
            for px, py in corners
        ]
        return f"{cls_idx} " + " ".join(coords)
    return None


def export_feedback_dataset(
    output_dir: Path,
    db_path: Path | None = None,
    storage_dir: Path | None = None,
    confirmed: bool = False,
) -> dict:
    if not confirm_export_prompt(confirmed):
        raise RuntimeError("Export aborted: explicit user confirmation was not provided.")

    db = db_path or settings.SQLITE_DB_PATH
    store = storage_dir or settings.DATA_DIR
    alt_store = settings.STORAGE_DIR
    preview_store = settings.PREVIEW_DIR
    output_dir = Path(output_dir)
    images_out = output_dir / "images"
    labels_out = output_dir / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT
                fe.study_id,
                fe.original_class,
                fe.original_fdi,
                fe.geometry_ref,
                fe.decision,
                fe.corrected_class,
                fe.corrected_fdi,
                r.storage_rel_path,
                r.preview_rel_path,
                r.width_px,
                r.height_px
            FROM feedback_events fe
            JOIN radiographs r ON r.study_id = fe.study_id
            ORDER BY fe.timestamp ASC
            """
        ).fetchall()
    finally:
        conn.close()

    # Group strictly by anonymous image source key (never emit study_id, patient_id, reviewer, or filename)
    grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        grouped[row["study_id"]].append(row)

    manifest_items = []
    idx_counter = 0

    for _internal_study_id, study_rows in grouped.items():
        first = study_rows[0]
        candidates = []
        for rel in (first["storage_rel_path"], first["preview_rel_path"]):
            if rel:
                for base in (store, alt_store, preview_store):
                    candidates.append((base / rel).resolve())
        src_path = next((p for p in candidates if p.exists()), None)
        if not src_path:
            continue

        idx_counter += 1
        sample_stem = f"sample_{idx_counter:04d}"
        out_img = images_out / f"{sample_stem}.png"
        out_lbl = labels_out / f"{sample_stem}.txt"

        # Strip all image metadata chunks by re-encoding raw RGB pixels to fresh PNG
        with Image.open(src_path) as im:
            rgb = im.convert("RGB")
            img_w, img_h = rgb.size
            rgb.save(out_img, format="PNG")

        yolo_lines: list[str] = []
        decision_counts = {"confirmed": 0, "corrected": 0, "dismissed": 0}
        for r in study_rows:
            dec = r["decision"]
            decision_counts[dec] = decision_counts.get(dec, 0) + 1
            if dec == "dismissed":
                # Dismissed predictions stay excluded from positive lesion labels
                continue
            target_cls = r["corrected_class"] or r["original_class"]
            cls_idx = CLASS_TO_IDX.get(target_cls)
            if cls_idx is None:
                continue
            geom = json.loads(r["geometry_ref"]) if r["geometry_ref"] else None
            line = geometry_to_yolo_line(cls_idx, geom, img_w, img_h)
            if line:
                yolo_lines.append(line)

        out_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        manifest_items.append(
            {
                "sample_id": sample_stem,
                "image": f"images/{sample_stem}.png",
                "label": f"labels/{sample_stem}.txt",
                "width": img_w,
                "height": img_h,
                "positive_label_count": len(yolo_lines),
                "decisions": decision_counts,
            }
        )

    # Write Ultralytics data.yaml
    yaml_text = (
        f"path: {output_dir.resolve().as_posix()}\n"
        f"train: images\n"
        f"val: images\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(YOLO_SEG_CLASSES))
    )
    (output_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    manifest = {
        "schema": "dentrace_feedback_export_v1",
        "exported_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "phi_policy": "Patient IDs, study IDs, names, policy numbers, reviewer names, and EXIF/PNG/DICOM headers stripped.",
        "burned_in_text_warning": "Burned-in text inside radiograph pixel buffers is NOT removed automatically; inspect images before sharing.",
        "classes": YOLO_SEG_CLASSES,
        "sample_count": len(manifest_items),
        "samples": manifest_items,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(manifest_items)} de-identified feedback samples to {output_dir}")
    print("WARNING: Visually inspect radiograph images for burned-in text before external sharing.")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export de-identified clinician feedback dataset.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Target export folder (prefer C:\\).")
    parser.add_argument("--db-path", type=Path, default=None, help="Optional SQLite DB override.")
    parser.add_argument("--storage-dir", type=Path, default=None, help="Optional radiograph storage dir.")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt.")
    args = parser.parse_args()
    export_feedback_dataset(
        output_dir=args.output_dir,
        db_path=args.db_path,
        storage_dir=args.storage_dir,
        confirmed=args.yes,
    )


if __name__ == "__main__":
    main()
