"""Generate frontend/src/data/build_meta.json and frontend/src/data/licences.json from real repo metadata."""

from __future__ import annotations

import importlib.metadata as ilm
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "frontend" / "src" / "data"


def _run_git(args: list[str]) -> str:
    res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def read_app_version() -> str:
    cfg = (ROOT / "backend" / "config.py").read_text(encoding="utf-8")
    m = re.search(r'APP_VERSION\s*(?::\s*str\s*)?=\s*["\']([^"\']+)["\']', cfg)
    return m.group(1) if m else "0.1.0"


def build_meta() -> dict:
    commit_hash = _run_git(["rev-parse", "--short", "HEAD"])
    log_raw = _run_git(["log", "--pretty=format:%h|%ad|%s", "--date=short", "-n", "20"])
    commits = []
    for line in log_raw.splitlines():
        parts = line.split("|", 2)
        if len(parts) == 3:
            commits.append({"hash": parts[0], "date": parts[1], "subject": parts[2]})

    has_license_file = (ROOT / "LICENSE").exists() or (ROOT / "LICENSE.md").exists()
    contact_email = os.environ.get("VITE_CONTACT_EMAIL") or None
    repo_url = (os.environ.get("VITE_REPO_URL") or "").strip().rstrip("/") or None
    issues_url = f"{repo_url}/issues" if repo_url else None

    return {
        "app_name": "DENTRACE",
        "version": read_app_version(),
        "commit_hash": commit_hash,
        "build_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "latest_commit_date": commits[0]["date"] if commits else "2026-11-26",
        "team": "Team XYNPASE, GLA University",
        "repo_url": repo_url,
        "issues_url": issues_url,
        "contact_email": contact_email,
        "has_license_file": has_license_file,
        "commits": commits,
    }


def _read_npm_pkg_license(pkg_name: str, declared_version: str | None = None) -> dict:
    nm_path = ROOT / "frontend" / "node_modules" / Path(*pkg_name.split("/")) / "package.json"
    version = declared_version or "unknown"
    license_id = "See upstream package"
    repo = None
    if nm_path.exists():
        meta = json.loads(nm_path.read_text(encoding="utf-8"))
        version = str(meta.get("version") or version)
        lic = meta.get("license")
        if isinstance(lic, str):
            license_id = lic
        elif isinstance(lic, dict) and lic.get("type"):
            license_id = str(lic["type"])
        r = meta.get("repository")
        if isinstance(r, str):
            repo = r
        elif isinstance(r, dict) and r.get("url"):
            repo = str(r["url"])
    return {
        "name": pkg_name,
        "version": version,
        "license": license_id,
        "ecosystem": "npm",
        "url": repo,
    }


def build_licences() -> dict:
    fe_pkg = json.loads((ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "frontend" / "package-lock.json").read_text(encoding="utf-8"))
    npm_lock_count = sum(1 for k in lock.get("packages", {}) if k.startswith("node_modules/"))

    direct_npm = []
    for section in ("dependencies", "devDependencies"):
        for pkg_name, spec in sorted(fe_pkg.get(section, {}).items()):
            # Skip deprecated v3 fonts once removed from package.json, or read all declared deps accurately
            entry = _read_npm_pkg_license(pkg_name, spec)
            entry["role"] = "runtime" if section == "dependencies" else "dev/verification"
            direct_npm.append(entry)

    # Read key Python packages from runtime environment
    target_py = {
        "fastapi",
        "uvicorn",
        "pydantic",
        "sqlalchemy",
        "pydicom",
        "pillow",
        "opencv-python-headless",
        "onnxruntime",
        "numpy",
        "reportlab",
        "httpx",
        "pytest",
    }
    py_items = []
    all_dists = list(ilm.distributions())
    by_name = {}
    for dist in all_dists:
        name = (dist.metadata.get("Name") or "").lower()
        if name:
            by_name[name] = dist
    for name in sorted(target_py):
        dist = by_name.get(name)
        if not dist:
            continue
        lic = dist.metadata.get("License") or dist.metadata.get("License-Expression") or ""
        if not lic or lic == "UNKNOWN":
            classifiers = [v for k, v in dist.metadata.items() if k == "Classifier" and "License ::" in v]
            lic = classifiers[-1].split("::")[-1].strip() if classifiers else "See upstream PyPI metadata"
        if len(lic) > 80:
            lic = lic.splitlines()[0][:77] + "..."
        py_items.append(
            {
                "name": dist.metadata.get("Name") or name,
                "version": dist.version,
                "license": lic,
                "ecosystem": "python",
            }
        )

    fonts = [
        {
            "family": "Source Serif 4",
            "package": "@fontsource-variable/source-serif-4",
            "license": "OFL-1.1",
            "usage": "Headings and dentrace wordmark",
        },
        {
            "family": "Source Sans 3",
            "package": "@fontsource-variable/source-sans-3",
            "license": "OFL-1.1",
            "usage": "Clinical body text and UI labels",
        },
        {
            "family": "IBM Plex Mono",
            "package": "@fontsource/ibm-plex-mono",
            "license": "OFL-1.1",
            "usage": "FDI numbers, CDT codes, timings, and tabular values",
        },
    ]

    assets_and_models = [
        {
            "name": "BodyParts3D Dental Arch (frontend/public/models/teeth.glb)",
            "source": "BodyParts3D / Anatomography v4.3 (FMA 3.0), adapted by OrganUI",
            "license": "CC-BY-SA-2.1-JP",
            "notes": "Attribution required; 28 named tooth meshes + 4 third molar derivatives.",
        },
        {
            "name": "Internal Tooth Cutaway (frontend/public/models/tooth-cutaway.glb)",
            "source": "Local repository asset",
            "license": "Academic Prototype (see docs/MODELS.md)",
            "notes": "Used in Studio 3D Tooth Cutaway View.",
        },
        {
            "name": "DENTEX Dataset & Trained YOLOv8 Checkpoints",
            "source": "DENTEX Challenge 2023 / MICCAI — Zenodo record 7812323 (arXiv:2305.19112, 2303.06500)",
            "license": "Zenodo record 7812323 lists CC BY 4.0; some project pages list CC BY-NC-SA; this project follows the stricter terms: attribution, non-commercial use, share-alike.",
            "notes": "Weights derived from non-commercial data; non-commercial academic use only. See NOTICE.md.",
        },
        {
            "name": "Secondary Screener (best.onnx) & Optional Weight (8024.onnx)",
            "source": "liodon-panoramic-screener (YOLO11n) & nsitnov-8024-seg (YOLOv8x-seg)",
            "license": "CC-BY-NC 4.0 (liodon) / Apache-2.0 (nsitnov-8024-seg)",
            "notes": "best.onnx outputs bbox only; 8024.onnx excluded from default pipeline.",
        },
        {
            "name": "Local Narrative SLM (qwen2.5:3b via Ollama)",
            "source": "Alibaba Qwen2.5 3B Chat (GGUF)",
            "license": "Qwen Research License Agreement (Non-Commercial; verified via ollama show qwen2.5:3b --license)",
            "notes": "Non-commercial research license; runs locally on 127.0.0.1:11434.",
        },
    ]

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "npm_lock_total_packages": npm_lock_count,
        "python_installed_total": len(by_name),
        "npm_direct": direct_npm,
        "python_core": py_items,
        "fonts": fonts,
        "models_and_assets": assets_and_models,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = build_meta()
    lic = build_licences()
    (OUT_DIR / "build_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "licences.json").write_text(json.dumps(lic, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote build_meta.json (commit {meta['commit_hash']}) and licences.json ({len(lic['npm_direct'])} npm direct, {lic['npm_lock_total_packages']} lock total, {len(lic['python_core'])} python core)")


if __name__ == "__main__":
    main()
