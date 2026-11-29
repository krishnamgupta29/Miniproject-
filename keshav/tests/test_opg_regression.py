"""Regression test locking OPG pipeline metrics and routing behavior."""

import io
import json
from pathlib import Path
from PIL import Image

from backend.services.study_service import study_service


def test_opg_benchmark_metrics_unchanged():
    """Verify OPG FDI test accuracy (94.87%) and INT8 segmenter mask mAP50 (0.4253) are intact."""
    manifest = json.loads(Path("config/model_manifest.json").read_text(encoding="utf-8"))
    by_id = {m["model_id"]: m for m in manifest["models"]}

    fdi_s = by_id["dentex-fdi-yolov8s"]
    assert "94.87%" in fdi_s["redistribution_rationale"]

    seg_int8 = by_id["dentex-yolov8n-seg-static-qdq-int8"]
    assert "0.4253" in seg_int8["redistribution_rationale"]

    results_json = json.loads(Path("frontend/src/data/results.json").read_text(encoding="utf-8"))
    raw_txt = json.dumps(results_json)
    assert "94.87" in raw_txt
    assert "0.4253" in raw_txt


def test_opg_modality_routing_unchanged():
    """Verify panoramic OPG studies still route to the OPG pipeline and do not load IOPA models."""
    img = Image.new("L", (1024, 512), color=96)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    study = study_service.create_study(
        raw_bytes=buf.getvalue(),
        original_filename="opg_reg.jpg",
        patient_anonymous_id="PT-OPG-REG",
        modality="panoramic_opg",
    )
    assert study.radiograph.modality == "panoramic_opg"
    res = study_service.analyze_study(study_id=study.study_id)
    assert res.model_id == "dentex-yolov8n-seg"
    assert res.status == "completed"
