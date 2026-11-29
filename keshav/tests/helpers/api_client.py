"""FastAPI Backend Test Client for DENTRACE integration suites.

Interfaces with local FastAPI backend at http://127.0.0.1:8000/api/v1.
Zero cloud egress: connects strictly over localhost loopback.
Features automatic in-process fallback to TestClient(app) when background uvicorn is not running.
"""

from typing import Any, Optional
import httpx

API_BASE_URL = "http://127.0.0.1:8000/api/v1"
DEFAULT_TIMEOUT = 35.0


class DentraceAPIClient:
  """Client for DENTRACE REST API endpoints."""

  def __init__(self, base_url: str = API_BASE_URL):
    self.base_url = base_url
    self._live_available: Optional[bool] = None
    self._test_client = None
    self.force_in_process: bool = False

  def _is_live(self) -> bool:
    if self.force_in_process:
      return False
    try:
      with httpx.Client(timeout=0.3) as c:
        r = c.get(f"{self.base_url}/health")
        self._live_available = r.status_code == 200
    except Exception:
      self._live_available = False
    return self._live_available

  def _request(self, method: str, path: str, **kwargs) -> Any:
    clean_path = path if path.startswith("/") else f"/{path}"

    import os
    from backend.config import settings

    token = os.environ.get("DENTRACE_API_KEY") or getattr(settings, "LOCAL_API_KEY", None)
    if token:
      headers = kwargs.setdefault("headers", {})
      if "X-DENTRACE-TOKEN" not in headers:
        headers["X-DENTRACE-TOKEN"] = token

    if self._is_live():
      url = f"{self.base_url}{clean_path}"
      timeout = kwargs.pop("timeout", DEFAULT_TIMEOUT)
      with httpx.Client(timeout=timeout) as client:
        return client.request(method, url, **kwargs)

    if self._test_client is None:
      from fastapi.testclient import TestClient
      from backend.main import app

      self._test_client = TestClient(app)
    url = f"/api/v1{clean_path}"
    kwargs.pop("timeout", None)
    return self._test_client.request(method, url, **kwargs)

  def get_health(self) -> dict[str, Any]:
    try:
      r = self._request("GET", "/health", timeout=3.0)
      if r.status_code == 200:
        return r.json()
    except Exception as exc:
      return {"status": "offline", "error": str(exc)}
    return {"status": "error"}

  def get_readiness(self) -> dict[str, Any]:
    try:
      r = self._request("GET", "/readiness", timeout=3.0)
      if r.status_code == 200:
        return r.json()
    except Exception as exc:
      return {"status": "not_ready", "error": str(exc)}
    return {"status": "error"}

  def list_models(self) -> list[dict[str, Any]]:
    try:
      r = self._request("GET", "/models", timeout=5.0)
      if r.status_code == 200:
        return r.json().get("models", [])
    except Exception:
      pass
    return []

  def get_model_status(self, model_id: str) -> dict[str, Any]:
    try:
      r = self._request("GET", f"/models/{model_id}/status", timeout=5.0)
      if r.status_code == 200:
        return r.json()
    except Exception as exc:
      return {"error": str(exc)}
    return {}

  def list_studies(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
    try:
      r = self._request("GET", f"/studies?limit={limit}&offset={offset}", timeout=5.0)
      if r.status_code == 200:
        return r.json().get("studies", [])
    except Exception:
      pass
    return []

  def get_study(self, study_id: str) -> Optional[dict[str, Any]]:
    try:
      r = self._request("GET", f"/studies/{study_id}", timeout=5.0)
      if r.status_code == 200:
        return r.json()
    except Exception:
      pass
    return None

  def upload_study(
      self,
      file_bytes: bytes,
      filename: str,
      patient_anonymous_id: Optional[str] = None,
      clinical_indication: Optional[str] = None,
  ) -> dict[str, Any]:
    data = {}
    if patient_anonymous_id:
      data["patient_anonymous_id"] = patient_anonymous_id
    if clinical_indication:
      data["clinical_indication"] = clinical_indication

    files = {"file": (filename, file_bytes)}
    try:
      r = self._request("POST", "/studies/upload", data=data, files=files, timeout=15.0)
      if r.status_code in (200, 201):
        return {"success": True, "data": r.json()}
      return {"success": False, "error": r.text, "status_code": r.status_code}
    except Exception as exc:
      return {"success": False, "error": str(exc)}

  def get_preview_bytes(self, study_id: str) -> Optional[bytes]:
    try:
      r = self._request("GET", f"/studies/{study_id}/preview", timeout=10.0)
      if r.status_code == 200:
        return r.content
    except Exception:
      pass
    return None

  def delete_study(self, study_id: str) -> bool:
    try:
      r = self._request("DELETE", f"/studies/{study_id}?hard_delete=true", timeout=5.0)
      return r.status_code in (200, 204)
    except Exception:
      return False

  def analyze_study(
      self,
      study_id: str,
      model_id: Optional[str] = None,
      conf_threshold: Optional[float] = None,
      iou_threshold: Optional[float] = None,
  ) -> dict[str, Any]:
    try:
      params = {}
      if model_id:
        params["model_id"] = model_id
      payload = None
      if conf_threshold is not None or iou_threshold is not None:
        payload = {
            "conf_threshold": conf_threshold if conf_threshold is not None else 0.25,
            "iou_threshold": iou_threshold if iou_threshold is not None else 0.35,
            "model_id": model_id,
        }
      r = self._request(
          "POST",
          f"/studies/{study_id}/analyze",
          params=params or None,
          json=payload,
          timeout=DEFAULT_TIMEOUT,
      )
      if r.status_code == 200:
        return {"success": True, "data": r.json()}
      return {"success": False, "error": r.text, "status_code": r.status_code}
    except Exception as exc:
      return {"success": False, "error": str(exc)}

  def get_clinical_evidence(self, study_id: str) -> Optional[dict[str, Any]]:
    try:
      r = self._request("GET", f"/clinical/studies/{study_id}/evidence", timeout=5.0)
      if r.status_code == 200:
        return r.json()
    except Exception:
      pass
    return None

  def submit_clinician_review(
      self,
      study_id: str,
      finding_id: str,
      decision: str,
      reviewer_name: str,
      license_number: str,
      confirmed_fdi: Optional[int] = None,
      confirmed_pathology: Optional[str] = None,
      clinical_notes: Optional[str] = None,
  ) -> dict[str, Any]:
    payload = {
        "reviewer_name": reviewer_name,
        "license_number": license_number,
        "decision": decision,
        "confirmed_fdi": confirmed_fdi,
        "confirmed_pathology": confirmed_pathology,
        "clinical_notes": clinical_notes,
    }
    try:
      r = self._request(
          "POST",
          f"/clinical/studies/{study_id}/findings/{finding_id}/review",
          json=payload,
          timeout=5.0,
      )
      if r.status_code == 200:
        return {"success": True, "data": r.json()}
      return {"success": False, "error": r.text}
    except Exception as exc:
      return {"success": False, "error": str(exc)}

  def record_examination(
      self,
      study_id: str,
      tooth_fdi: Optional[int],
      pulp_vitality: Optional[str],
      percussion_sensitivity: Optional[bool] = None,
      palpation_sensitivity: Optional[bool] = None,
      pocket_depth_mm: Optional[float] = None,
      clinical_notes: Optional[str] = None,
  ) -> dict[str, Any]:
    payload = {
        "tooth_fdi": tooth_fdi,
        "pulp_vitality": pulp_vitality,
        "percussion_sensitivity": percussion_sensitivity,
        "palpation_sensitivity": palpation_sensitivity,
        "pocket_depth_mm": pocket_depth_mm,
        "clinical_notes": clinical_notes,
    }
    try:
      r = self._request("POST", f"/clinical/studies/{study_id}/examination", json=payload, timeout=5.0)
      if r.status_code == 200:
        return {"success": True, "data": r.json()}
      return {"success": False, "error": r.text}
    except Exception as exc:
      return {"success": False, "error": str(exc)}

  def record_symptom(
      self,
      study_id: str,
      symptom_description: str,
      tooth_fdi: Optional[int] = None,
      duration_days: Optional[int] = None,
      severity: Optional[str] = None,
  ) -> dict[str, Any]:
    payload = {
        "tooth_fdi": tooth_fdi,
        "symptom_description": symptom_description,
        "duration_days": duration_days,
        "severity": severity,
    }
    try:
      r = self._request("POST", f"/clinical/studies/{study_id}/symptoms", json=payload, timeout=5.0)
      if r.status_code == 200:
        return {"success": True, "data": r.json()}
      return {"success": False, "error": r.text}
    except Exception as exc:
      return {"success": False, "error": str(exc)}

  def select_procedure(
      self,
      study_id: str,
      procedure_name: str,
      clinician_rationale: str,
      tooth_fdi: Optional[int] = None,
      suggested_cdt_code: Optional[str] = None,
      cdt_code_verified: bool = False,
      urgency: str = "routine",
      selected_by: Optional[str] = None,
  ) -> dict[str, Any]:
    payload = {
        "procedure_name": procedure_name,
        "tooth_fdi": tooth_fdi,
        "suggested_cdt_code": suggested_cdt_code,
        "cdt_code_verified_by_dentist": cdt_code_verified,
        "clinician_rationale": clinician_rationale,
        "urgency": urgency,
        "selected_by": selected_by,
    }
    try:
      r = self._request("POST", f"/clinical/studies/{study_id}/procedure", json=payload, timeout=5.0)
      if r.status_code == 200:
        return {"success": True, "data": r.json()}
      return {"success": False, "error": r.text}
    except Exception as exc:
      return {"success": False, "error": str(exc)}

  def get_preflight(self, study_id: str) -> Optional[dict[str, Any]]:
    try:
      r = self._request("GET", f"/clinical/studies/{study_id}/readiness", timeout=5.0)
      if r.status_code == 200:
        return r.json()
    except Exception:
      pass
    return None

  def generate_draft(
      self,
      study_id: str,
      force_deterministic: bool = False,
      model_tag: str = "qwen2.5:3b",
      force_regenerate: bool = True,
  ) -> dict[str, Any]:
    try:
      tag = "deterministic" if force_deterministic else model_tag
      r = self._request(
          "POST",
          f"/insurance/studies/{study_id}/draft?force_regenerate={str(force_regenerate).lower()}&model_tag={tag}",
          timeout=DEFAULT_TIMEOUT,
      )
      if r.status_code == 200:
        res_data = r.json()
        draft_obj = res_data.get("draft", res_data)
        metrics_obj = res_data.get("performance_metrics", {})
        return {
            "success": True,
            "data": draft_obj,
            "draft": draft_obj,
            "performance_metrics": metrics_obj,
        }
      return {"success": False, "error": r.text}
    except Exception as exc:
      return {"success": False, "error": str(exc)}

  def generate_narrative_draft(self, study_id: str, **kwargs) -> dict[str, Any]:
    return self.generate_draft(study_id, **kwargs)

  def update_draft(
      self,
      study_id: str,
      updated_sections: dict[str, str],
      reviewer_name: str,
      license_number: str,
  ) -> dict[str, Any]:
    payload = {
        "dentist_name": reviewer_name,
        "license_number": license_number,
        **updated_sections,
    }
    try:
      r = self._request("PUT", f"/insurance/studies/{study_id}/draft", json=payload, timeout=5.0)
      if r.status_code == 200:
        return {"success": True, "data": r.json()}
      return {"success": False, "error": r.text}
    except Exception as exc:
      return {"success": False, "error": str(exc)}

  def export_pdf(self, study_id: str) -> Optional[bytes]:
    try:
      r = self._request("GET", f"/insurance/studies/{study_id}/claim-pack/pdf", timeout=15.0)
      if r.status_code == 200:
        return r.content
    except Exception:
      pass
    return None

  def get_audit_trail(self, study_id: str) -> list[dict[str, Any]]:
    try:
      r = self._request("GET", f"/clinical/studies/{study_id}/audit-trail", timeout=5.0)
      if r.status_code == 200:
        return r.json()
    except Exception:
      pass
    return []


api_client = DentraceAPIClient()
