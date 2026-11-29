import json
from pathlib import Path
import pypdfium2 as pdfium
from PIL import Image
import requests

BASE = "http://127.0.0.1:8000"
SCREEN_DIR = Path(r"D:\mini\frontend\public\assets\screenshots")
SCREEN_DIR.mkdir(parents=True, exist_ok=True)


def make_study(img_path: str, pid: str):
    with open(img_path, "rb") as f:
        r = requests.post(
            f"{BASE}/api/v1/studies/upload",
            files={"file": (Path(img_path).name, f, "image/jpeg")},
            data={"patient_anonymous_id": pid, "modality": "intraoral_periapical"},
            timeout=30,
        )
        r.raise_for_status()
        sid = r.json()["study_id"]
    an = requests.post(
        f"{BASE}/api/v1/studies/{sid}/analyze",
        json={"model_id": "iopa-periapical-screener", "conf_threshold": 0.25},
        timeout=60,
    )
    an.raise_for_status()
    return sid, an.json()


sid1, res1 = make_study(r"samples/iopa/denpar_test_75.jpg", "DEMO-IOPA-MEAS")
sid2, res2 = make_study(r"samples/iopa/rct_pearl_test_803.jpg", "DEMO-IOPA-RCT")

if res1["findings"]:
    fid = res1["findings"][0]["finding_id"]
    requests.post(
        f"{BASE}/api/v1/clinical/studies/{sid1}/findings/{fid}/review",
        json={
            "reviewer_name": "Dr. Demo",
            "license_number": "LIC-DEMO",
            "decision": "modified",
            "confirmed_fdi": 46,
            "clinical_notes": "demo: tooth number chosen manually",
        },
        timeout=30,
    ).raise_for_status()

pdf_r = requests.post(
    f"{BASE}/api/v1/insurance/studies/{sid1}/claim-pack/pdf",
    json={"selected_fdi": 46},
    timeout=30,
)
pdf_r.raise_for_status()
pdf_p = Path(r"C:\temp_ui\iopa_demo_claim.pdf")
pdf_p.write_bytes(pdf_r.content)
doc = pdfium.PdfDocument(str(pdf_p))
p1 = doc[0].render(scale=2.4).to_pil()
p2 = doc[1].render(scale=2.4).to_pil() if len(doc) > 1 else p1
for theme, bg_hex in [("light", (244, 247, 247)), ("dark", (10, 20, 24))]:
    canvas = Image.new("RGB", (2400, 1500), bg_hex)
    pad = 75
    th = 1500 - pad * 2
    s1 = p1.resize((int(p1.width * th / p1.height), th), Image.Resampling.LANCZOS)
    s2 = p2.resize((int(p2.width * th / p2.height), th), Image.Resampling.LANCZOS)
    x0 = (2400 - (s1.width + 48 + s2.width)) // 2
    canvas.paste(s1, (x0, pad))
    canvas.paste(s2, (x0 + s1.width + 48, pad))
    canvas.save(SCREEN_DIR / f"iopa_step4_pdf_{theme}.webp", "WEBP", quality=90)

print(json.dumps({"sid1": sid1, "sid2": sid2}))
