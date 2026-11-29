"""Run full IOPA flow on the 5 held-out test images in samples/iopa/ via the real HTTP API:
upload -> analyze -> assign FDI & confirm -> export PDF -> save PDFs and overlay images to C:\\temp_iopa\\e2e_demo\\.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import httpx
import numpy as np

BASE = "http://127.0.0.1:8000/api/v1"
SAMPLES_DIR = Path(r"D:\mini\samples\iopa")
OUT_DIR = Path(r"C:\temp_iopa\e2e_demo")


def draw_iopa_overlay(img_path: Path, findings: list[dict], out_path: Path) -> None:
    img = cv2.imread(str(img_path))
    for f in findings:
        bbox = f.get("bbox")
        if bbox:
            x1, y1, x2, y2 = int(bbox["x_min"]), int(bbox["y_min"]), int(bbox["x_max"]), int(bbox["y_max"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 2)
        poly = f.get("polygon")
        if poly and poly.get("points"):
            pts = np.array(poly["points"], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], True, (255, 0, 220), 2)
        iopa = f.get("iopa_data") or {}
        if iopa.get("kind") == "iopa_bone_level" and iopa.get("keypoints"):
            kpts = iopa["keypoints"]
            sides = iopa.get("rbl_sides") or {}
            ap = kpts.get("apex")
            if ap and ap["conf"] >= 0.65:
                cv2.circle(img, (int(ap["x"]), int(ap["y"])), 5, (255, 0, 220), -1)
            for sk in ("left", "right"):
                cp = kpts.get(f"cej_{sk}")
                crp = kpts.get(f"crest_{sk}")
                sinfo = sides.get(sk) or {}
                if not sinfo.get("abstained") and cp and crp:
                    cv2.line(img, (int(cp["x"]), int(cp["y"])), (int(crp["x"]), int(crp["y"])), (255, 220, 0), 2)
                    cv2.circle(img, (int(cp["x"]), int(cp["y"])), 4, (0, 220, 0), -1)
                    cv2.circle(img, (int(crp["x"]), int(crp["y"])), 4, (0, 140, 255), -1)
                    cv2.putText(
                        img,
                        f"{sk[0].upper()} {sinfo['rbl_pct']}% (suspected)",
                        (int(cp["x"]) - 20, max(16, int(cp["y"]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 220, 0),
                        1,
                    )
        if iopa.get("kind") == "iopa_root_filling" and bbox:
            attrs = iopa.get("attributes") or {}
            if "obturation_length_inadequate" in attrs:
                p_pct = attrs["obturation_length_inadequate"]["probability_pct"]
                cv2.putText(
                    img,
                    f"len_inad={p_pct}% (advisory)",
                    (int(bbox["x_min"]), max(16, int(bbox["y_min"]) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    1,
                )
    cv2.putText(img, "Draft for dentist review. Not a diagnosis. | FDI #46 (demo: tooth number chosen manually)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
    cv2.imwrite(str(out_path), img)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    imgs = sorted(SAMPLES_DIR.glob("*.jpg"))
    assert len(imgs) == 5, f"Expected 5 demo images, got {len(imgs)}"

    summary = []
    with httpx.Client(timeout=60.0) as client:
        avail = client.get(f"{BASE}/models/iopa-availability").json()
        assert avail["available"] is True, avail

        for img_p in imgs:
            with open(img_p, "rb") as f:
                up = client.post(
                    f"{BASE}/studies/upload",
                    files={"file": (img_p.name, f, "image/jpeg")},
                    data={"patient_anonymous_id": f"DEMO-{img_p.stem}", "modality": "intraoral_periapical"},
                )
            up.raise_for_status()
            study_id = up.json()["study_id"]

            an = client.post(f"{BASE}/studies/{study_id}/analyze", json={"model_id": "iopa-periapical-screener", "conf_threshold": 0.25})
            an.raise_for_status()
            anal = an.json()
            findings = anal["findings"]

            # Dentist assigns FDI #46 and confirms findings
            for f in findings:
                rv = client.post(
                    f"{BASE}/clinical/studies/{study_id}/findings/{f['finding_id']}/review",
                    json={
                        "reviewer_name": "Dr. Demo, DDS",
                        "license_number": "LIC-DEMO-01",
                        "decision": "modified",
                        "confirmed_fdi": 46,
                        "clinical_notes": "demo: tooth number chosen manually",
                    },
                )
                rv.raise_for_status()

            pdf_r = client.post(f"{BASE}/insurance/studies/{study_id}/claim-pack/pdf", json={"selected_fdi": 46})
            pdf_r.raise_for_status()
            pdf_out = OUT_DIR / f"{img_p.stem}.pdf"
            pdf_out.write_bytes(pdf_r.content)

            ov_out = OUT_DIR / f"{img_p.stem}_overlay.png"
            draw_iopa_overlay(img_p, findings, ov_out)

            summary.append({
                "image": img_p.name,
                "study_id": study_id,
                "findings_count": anal["findings_count"],
                "latency_ms": anal["execution_time_ms"],
                "pdf_bytes": len(pdf_r.content),
                "pdf_path": str(pdf_out),
                "overlay_path": str(ov_out),
            })
            client.delete(f"{BASE}/studies/{study_id}?hard_delete=true")

    (OUT_DIR / "demo_e2e_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
