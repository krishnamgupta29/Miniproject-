"""Verify that every image file under frontend/public/assets and samples/
is strictly in the approved allowlist (DENTEX/IOPA samples and generated UI captures).
Fails with exit code 1 if any unauthorized or PHI-containing image exists.
"""

import hashlib
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}

ALLOWED_GENERATED_SCREENSHOTS = {
    "story_intake_light.webp",
    "story_intake_dark.webp",
    "story_studio_light.webp",
    "story_studio_dark.webp",
    "story_review_light.webp",
    "story_review_dark.webp",
    "story_pdf_light.webp",
    "story_pdf_dark.webp",
    "hero_poster_light.webp",
    "hero_poster_dark.webp",
    "crop_caries.webp",
    "crop_deep_caries.webp",
    "crop_impacted_tooth.webp",
    "iopa_step1_intake_light.webp",
    "iopa_step1_intake_dark.webp",
    "iopa_step2_measured_light.webp",
    "iopa_step2_measured_dark.webp",
    "iopa_step3_abstained_light.webp",
    "iopa_step3_abstained_dark.webp",
    "iopa_step4_pdf_light.webp",
    "iopa_step4_pdf_dark.webp",
}

ALLOWED_IOPA_SAMPLES = {
    "denpar_test_75.jpg",
    "denpar_test_991.jpg",
    "denpar_test_1276.jpg",
    "rct_pearl_test_444.jpg",
    "rct_pearl_test_803.jpg",
}

CLAIM_PAGE_RE = re.compile(r"^claim_page_[1-9]\d*\.webp$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    expected_samples = {}
    for name in ("sample_opg_1.png", "sample_opg_2.png", "sample_opg_3.png"):
        p = SAMPLES_DIR / name
        if p.exists():
            expected_samples[name] = sha256_file(p)

    check_dirs = [
        ROOT / "frontend" / "public" / "assets",
        SAMPLES_DIR,
    ]

    violations = []
    checked = 0

    for d in check_dirs:
        if not d.exists():
            continue
        for f in d.rglob("*"):
            if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS:
                continue
            checked += 1
            rel = f.relative_to(ROOT).as_posix()

            if f.parent == SAMPLES_DIR and f.name in expected_samples:
                continue
            elif f.parent == SAMPLES_DIR / "iopa" and f.name in ALLOWED_IOPA_SAMPLES:
                continue
            elif f.parent == ROOT / "frontend" / "public" / "assets" and f.name in expected_samples:
                if sha256_file(f) != expected_samples[f.name]:
                    violations.append(f"{rel} (hash mismatch with samples/{f.name})")
            elif f.parent == ROOT / "frontend" / "public" / "assets" / "screenshots" and (
                f.name in ALLOWED_GENERATED_SCREENSHOTS or CLAIM_PAGE_RE.match(f.name)
            ):
                continue
            else:
                violations.append(f"{rel} (not in allowlist)")

    if violations:
        print("ASSET ALLOWLIST CHECK FAILED:")
        for v in violations:
            print(f"  - {v}")
        sys.exit(1)

    print(f"Asset allowlist verified ({checked} image(s) checked, 0 violations).")
    sys.exit(0)


if __name__ == "__main__":
    main()
