"""Unit and integration tests for patient intake fields and schema migration."""

import io
from PIL import Image
from fastapi.testclient import TestClient
from backend.main import app
from backend.services.clinical_service import clinical_service
from backend.database.migrations import run_migrations

client = TestClient(app)


def create_dummy_png():
  img = Image.new("RGB", (1000, 500), color=(128, 128, 128))
  buf = io.BytesIO()
  img.save(buf, format="PNG")
  buf.seek(0)
  return buf.getvalue()


def test_migration_runs():
  """Assert that Alembic migrations run cleanly to head."""
  res = run_migrations()
  assert res >= 0


def test_upload_study_with_all_intake_fields():
  """Test creating study with all new optional patient intake fields."""
  png_bytes = create_dummy_png()

  response = client.post(
      "/api/v1/studies/upload",
      files={"file": ("test_opg.png", png_bytes, "image/png")},
      data={
          "patient_anonymous_id": "PT-INTAKE-TEST",
          "patient_name": "Eleanor Vance",
          "patient_age": "42",
          "patient_sex": "female",
          "referring_dentist": "Dr. Sarah Lin",
          "insurer": "Delta Dental Premier",
          "policy_number": "POL-987654321",
          "chief_complaint": "Persistent dull throbbing on lower right jaw",
          "symptoms": "pain, swelling, sensitivity",
          "clinical_indication": "Evaluation for molar pain",
          "modality": "panoramic_opg",
      },
  )

  assert response.status_code == 201
  data = response.json()
  study_id = data["study_id"]
  assert data["patient_name"] == "Eleanor Vance"
  assert data["patient_age"] == "42"
  assert data["patient_sex"] == "female"
  assert data["referring_dentist"] == "Dr. Sarah Lin"
  assert data["insurer"] == "Delta Dental Premier"
  assert data["policy_number"] == "POL-987654321"
  assert data["chief_complaint"] == "Persistent dull throbbing on lower right jaw"
  assert data["symptoms"] == "pain, swelling, sensitivity"

  # Verify GET /api/v1/studies/{study_id} retrieves all intake fields
  detail_res = client.get(f"/api/v1/studies/{study_id}")
  assert detail_res.status_code == 200
  detail = detail_res.json()
  assert detail["patient_name"] == "Eleanor Vance"
  assert detail["insurer"] == "Delta Dental Premier"
  assert detail["policy_number"] == "POL-987654321"

  # Verify PDF claim pack renders with these intake fields without errors
  pdf_bytes = clinical_service.export_claim_pack_pdf(study_id)
  assert pdf_bytes is not None
  assert len(pdf_bytes) > 1000
  assert pdf_bytes.startswith(b"%PDF")
