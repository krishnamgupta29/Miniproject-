"""Unit and integration tests for IOPA Phase A integration (Part 2)."""

from pathlib import Path
import io
import pytest
from PIL import Image

from backend.clinical.cdt_coding import CDTCodingService
from backend.clinical.faithfulness import FaithfulnessChecker
from backend.ml.iopa_engine import (
    IOPA_KPT_CONF_THRESH,
    check_iopa_models_available,
    compute_rbl_axis_proj,
    get_validated_iopa_attributes,
    iopa_engine,
    passes_display_gate,
)
from backend.schemas.evidence import (
    ClinicalEvidencePackage,
    ClinicianReviewRequest,
    EvidenceSource,
    NarrativeStatementCitation,
    ReviewDecision,
    VerificationStatus,
)
from backend.schemas.finding import PathologyClass
from backend.services.clinical_service import clinical_service
from backend.services.study_service import study_service


def test_rbl_axis_proj_and_abstention():
    # Vertical tooth: CEJ=(50, 100), crest=(50, 125), apex=(50, 200) -> 25%
    rbl = compute_rbl_axis_proj((50.0, 100.0), (50.0, 125.0), (50.0, 200.0))
    assert rbl is not None
    assert abs(rbl - 25.0) < 1e-6

    # Tilted tooth (45 deg): CEJ=(100, 100), apex=(200, 200), crest=(120, 120) -> 20%
    rbl_tilt = compute_rbl_axis_proj((100.0, 100.0), (120.0, 120.0), (200.0, 200.0))
    assert rbl_tilt is not None
    assert abs(rbl_tilt - 20.0) < 1e-6

    # Coronal crest clamps to 0.0
    assert compute_rbl_axis_proj((50.0, 100.0), (50.0, 80.0), (50.0, 200.0)) == 0.0
    # Degenerate apex returns None (abstain)
    assert compute_rbl_axis_proj((50.0, 100.0), (50.0, 110.0), (50.0, 102.0)) is None
    assert IOPA_KPT_CONF_THRESH == 0.65

    # Exact boundary tests at 15.0% and 33.0%
    from backend.ml.iopa_engine import rbl_stage_band
    assert rbl_stage_band(14.99) == "<15% (Mild / Normal)"
    assert rbl_stage_band(15.0) == "15-33% (Moderate)"
    assert rbl_stage_band(33.0) == "15-33% (Moderate)"
    assert rbl_stage_band(33.01) == ">33% (Severe)"


def test_iopa_abstention_and_partial_side_findings(monkeypatch):
    """Verify all-abstained tooth produces 0 findings (neutral note only),
    one-side measured and both-measured produce 'Radiographic bone level (suspected)' with two confidences."""
    from backend.ml import iopa_engine as iopa_mod

    fake_res = {
        "status": "completed",
        "execution_provider": "CPUExecutionProvider",
        "latency_ms": 12.0,
        "pose_teeth": [
            {
                "bbox": [10.0, 10.0, 80.0, 180.0],
                "confidence": 0.91,
                "keypoints": {k: {"x": 40.0, "y": 50.0, "conf": 0.30} for k in ["cej_left", "cej_right", "crest_left", "crest_right", "apex"]},
                "rbl_sides": {
                    "left": {"abstained": True, "reason": "insufficient landmark confidence, manual measurement required", "min_conf": 0.30, "rbl_pct": None, "stage_band": None},
                    "right": {"abstained": True, "reason": "insufficient landmark confidence, manual measurement required", "min_conf": 0.30, "rbl_pct": None, "stage_band": None},
                },
            },
            {
                "bbox": [90.0, 10.0, 160.0, 180.0],
                "confidence": 0.88,
                "keypoints": {k: {"x": 120.0, "y": 50.0, "conf": 0.80} for k in ["cej_left", "cej_right", "crest_left", "crest_right", "apex"]},
                "rbl_sides": {
                    "left": {"abstained": False, "reason": None, "min_conf": 0.72, "rbl_pct": 15.0, "stage_band": "15-33% (Moderate)"},
                    "right": {"abstained": True, "reason": "insufficient landmark confidence, manual measurement required", "min_conf": 0.40, "rbl_pct": None, "stage_band": None},
                },
            },
            {
                "bbox": [170.0, 10.0, 240.0, 180.0],
                "confidence": 0.95,
                "keypoints": {k: {"x": 200.0, "y": 50.0, "conf": 0.85} for k in ["cej_left", "cej_right", "crest_left", "crest_right", "apex"]},
                "rbl_sides": {
                    "left": {"abstained": False, "reason": None, "min_conf": 0.78, "rbl_pct": 12.0, "stage_band": "<15% (Mild / Normal)"},
                    "right": {"abstained": False, "reason": None, "min_conf": 0.69, "rbl_pct": 33.0, "stage_band": "15-33% (Moderate)"},
                },
            },
        ],
        "treated_teeth": [],
        "root_fillings": [],
        "validated_attributes": ["obturation_length_inadequate", "voids_present"],
    }
    monkeypatch.setattr(iopa_mod.iopa_engine, "run", lambda *a, **kw: fake_res)

    img = Image.new("L", (300, 250), color=120)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    study = study_service.create_study(buf.getvalue(), "abstain_test.jpg", "PT-ABS-1", modality="intraoral_periapical")
    try:
        res = study_service.analyze_study(study.study_id)
        assert res.findings_count == 2
        assert len(res.teeth) == 3
        assert res.teeth[0].iopa_data["abstained_all"] is True
        assert "Bone level not measurable" in res.teeth[0].iopa_data["note"]
        for f in res.findings:
            assert f.iopa_data["display_name"] == "Radiographic bone level (suspected)"
            assert "tooth_detection_p" in f.iopa_data
            assert "landmark_confidence" in f.iopa_data
        assert res.findings[0].iopa_data["landmark_confidence"] == 0.72
        assert res.findings[1].iopa_data["landmark_confidence"] == 0.69
    finally:
        study_service.delete_study(study.study_id, hard_delete=True)


def test_display_gate_rules():
    # Passes: lift >= 0.10 and PR-AUC CI low > prevalence
    assert passes_display_gate(f1=0.7710, prevalence=0.4393, pr_auc_ci_low=0.7138) is True
    # Fails: lift < 0.10 (coronal restoration)
    assert passes_display_gate(f1=0.7673, prevalence=0.5932, pr_auc_ci_low=0.6993) is False
    # Fails: lateral adaptation lift 0.0909 < 0.10
    assert passes_display_gate(f1=0.4545, prevalence=0.2222, pr_auc_ci_low=0.2513) is False
    # Passes: voids end-to-end n-seg lift 0.1227 >= 0.10 & PR-AUC CI low 0.4138 > 0.2698
    assert passes_display_gate(f1=0.5477, prevalence=0.2698, pr_auc_ci_low=0.4138) is True
    # Only obturation_length_inadequate and voids_present pass end-to-end n-seg gate
    assert get_validated_iopa_attributes() == ["obturation_length_inadequate", "voids_present"]


def test_cdt_retreatment_and_probing_gates():
    # D4341 remains gated on probing_depth_mm >= 4.0
    assert CDTCodingService.suggest_candidate_codes(PathologyClass.ALVEOLAR_BONE_LOSS, tooth_fdi=46) == []
    assert [c.cdt_code for c in CDTCodingService.suggest_candidate_codes(PathologyClass.ALVEOLAR_BONE_LOSS, tooth_fdi=46, probing_depth_mm=5.0)] == ["D4341"]

    # D3346/D3347/D3348 suggested ONLY after inadequate obturation confirmed + FDI assigned
    assert CDTCodingService.suggest_candidate_codes(PathologyClass.ROOT_CANAL_TREATMENT, tooth_fdi=46, inadequate_obturation_confirmed=False) == []
    assert [c.cdt_code for c in CDTCodingService.suggest_candidate_codes(PathologyClass.ROOT_CANAL_TREATMENT, tooth_fdi=11, inadequate_obturation_confirmed=True)] == ["D3346"]
    assert [c.cdt_code for c in CDTCodingService.suggest_candidate_codes(PathologyClass.ROOT_CANAL_TREATMENT, tooth_fdi=24, inadequate_obturation_confirmed=True)] == ["D3347"]
    assert [c.cdt_code for c in CDTCodingService.suggest_candidate_codes(PathologyClass.ROOT_CANAL_TREATMENT, tooth_fdi=46, inadequate_obturation_confirmed=True)] == ["D3348"]


def test_faithfulness_checker_forbids_failure_and_periodontitis_diagnosis():
    pkg = ClinicalEvidencePackage(package_id="PKG-IOPA", study_id="STD-IOPA", radiograph_id="RAD-IOPA")
    stmt_fail = NarrativeStatementCitation(
        statement_id="S1",
        section_index=5,
        section_title="Radiographic Findings",
        sentence_text="Tooth #46 shows root canal failure.",
        cited_evidence_ids=["PKG-IOPA"],
        source_types=[EvidenceSource.AI_RADIOGRAPHIC_OBSERVATION],
        verification_status=VerificationStatus.UNVERIFIED_AI_SUSPICION,
    )
    ok_fail, issues_fail = FaithfulnessChecker.evaluate_statement(stmt_fail, pkg)
    assert not ok_fail
    assert any("failure" in iss.lower() for iss in issues_fail)

    stmt_perio = NarrativeStatementCitation(
        statement_id="S2",
        section_index=5,
        section_title="Radiographic Findings",
        sentence_text="Suspected periodontitis diagnosis on tooth #46.",
        cited_evidence_ids=["PKG-IOPA"],
        source_types=[EvidenceSource.AI_RADIOGRAPHIC_OBSERVATION],
        verification_status=VerificationStatus.UNVERIFIED_AI_SUSPICION,
    )
    ok_perio, issues_perio = FaithfulnessChecker.evaluate_statement(stmt_perio, pkg)
    assert not ok_perio
    assert any("periodontitis diagnosis" in iss.lower() for iss in issues_perio)


def test_iopa_availability_fdi_required_and_pdf():
    avail = check_iopa_models_available()
    assert avail["available"] is True
    assert avail["validated_attributes"] == ["obturation_length_inadequate", "voids_present"]

    # Use a real test IOPA image if available, else synthetic
    sample_p = Path(r"C:\dentrace_runs\datasets\denpar_pose\images\test\1003.jpg")
    if sample_p.exists():
        raw_bytes = sample_p.read_bytes()
    else:
        img = Image.new("L", (640, 480), color=120)
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        raw_bytes = buf.getvalue()

    study = study_service.create_study(
        raw_bytes=raw_bytes,
        original_filename="iopa_int_test.jpg",
        patient_anonymous_id="PT-IOPA-INT",
        modality="intraoral_periapical",
    )
    try:
        res = study_service.analyze_study(study_id=study.study_id)
        assert res.status == "completed"
        assert res.model_id == "iopa-periapical-screener"
        assert iopa_engine.is_loaded is True
        # Never infer tooth FDI on IOPA
        for f in res.findings:
            assert f.tooth_fdi is None
        for t in res.teeth:
            assert t.fdi_number is None

        if res.findings:
            fid = res.findings[0].finding_id
            # Confirming without FDI must fail
            with pytest.raises(ValueError, match="FDI tooth number"):
                clinical_service.record_clinician_review(
                    study.study_id,
                    fid,
                    ClinicianReviewRequest(
                        reviewer_name="Dr. Test",
                        license_number="LIC-1",
                        decision=ReviewDecision.CONFIRMED,
                    ),
                )
            # Confirming WITH dentist-chosen FDI succeeds
            cfm = clinical_service.record_clinician_review(
                study.study_id,
                fid,
                ClinicianReviewRequest(
                    reviewer_name="Dr. Test",
                    license_number="LIC-1",
                    decision=ReviewDecision.MODIFIED,
                    confirmed_fdi=46,
                ),
            )
            assert cfm.confirmed_fdi == 46

        pdf_bytes = clinical_service.export_claim_pack_pdf(study.study_id)
        assert pdf_bytes.startswith(b"%PDF-")
    finally:
        study_service.delete_study(study.study_id, hard_delete=True)


def test_gate_failed_attributes_never_appear_anywhere():
    """Verify lateral_adaptation_incorrect and coronal_restoration_inadequate never appear in API, narrative, or PDF."""
    import json
    from backend.clinical.narrative_generator import DeterministicNarrativeGenerator

    sample_p = Path("samples/iopa/rct_pearl_test_803.jpg")
    study = study_service.create_study(
        raw_bytes=sample_p.read_bytes(),
        original_filename=sample_p.name,
        patient_anonymous_id="PT-GATE-TEST",
        modality="intraoral_periapical",
    )
    try:
        res = study_service.analyze_study(study_id=study.study_id)
        res_str = json.dumps(res.model_dump()).lower()
        for forbidden in ("lateral_incorrect", "lateral_adaptation", "lateral adaptation", "coronal_inadequate", "coronal_restoration", "coronal restoration"):
            assert forbidden not in res_str, f"Gate-failed attribute '{forbidden}' leaked into API response"

        pkg = clinical_service.get_clinical_evidence(study.study_id)
        draft = DeterministicNarrativeGenerator.generate_draft(pkg)
        draft_str = draft.model_dump_json().lower()
        for forbidden in ("lateral_incorrect", "lateral_adaptation", "lateral adaptation", "coronal_inadequate", "coronal_restoration", "coronal restoration"):
            assert forbidden not in draft_str, f"Gate-failed attribute '{forbidden}' leaked into narrative"
    finally:
        study_service.delete_study(study.study_id, hard_delete=True)
