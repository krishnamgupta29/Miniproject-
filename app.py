"""Hugging Face Gradio Space entrypoint hosting DENTRACE FastAPI + ONNX backend."""

import os
import urllib.request
import zipfile
from pathlib import Path

# Configure writable storage before importing backend settings
os.environ.setdefault("DENTRACE_DEV_MODE", "0")
os.environ.setdefault("DENTRACE_DATA_DIR", "/tmp/dentrace_data")

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ["DENTRACE_DATA_DIR"])
(DATA_DIR / "storage").mkdir(parents=True, exist_ok=True)
(DATA_DIR / "previews").mkdir(parents=True, exist_ok=True)
(ROOT / "models" / "checkpoints").mkdir(parents=True, exist_ok=True)

RELEASE_BASE = os.environ.get(
    "MODEL_RELEASE_BASE_URL",
    "https://github.com/krishnamgupta29/Miniproject-/releases/download/v1.0",
)


def ensure_models() -> None:
    """Download and extract ONNX model archives from GitHub Release v1.0 if missing."""
    primary_weight = ROOT / "models" / "checkpoints" / "dentex_fdi_yolov8s_best.onnx"
    if primary_weight.exists():
        return

    for zip_name, required in [
        ("dentrace_models_default_v1.0.zip", True),
        ("dentrace_models_optional_iopa_v1.0.zip", False),
    ]:
        url = f"{RELEASE_BASE}/{zip_name}"
        tmp_zip = Path("/tmp") / zip_name
        try:
            print(f"[DENTRACE] Downloading {url} ...")
            urllib.request.urlretrieve(url, tmp_zip)
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                zf.extractall(ROOT)
            tmp_zip.unlink(missing_ok=True)
            print(f"[DENTRACE] Extracted {zip_name}")
        except Exception as exc:
            print(f"[DENTRACE] Warning: could not fetch {zip_name}: {exc}")
            if required:
                raise


ensure_models()

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402
from backend.main import app as fastapi_app  # noqa: E402

with gr.Blocks(title="DENTRACE Backend API") as demo:
    gr.Markdown(
        "# DENTRACE Backend API\n"
        "FastAPI + ONNX Runtime service is running.\n\n"
        "- Health check: `/api/v1/health`\n"
        "- Models list: `/api/v1/models`\n"
        "- Academic prototype only. Draft for dentist review. Not a diagnosis."
    )

app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
