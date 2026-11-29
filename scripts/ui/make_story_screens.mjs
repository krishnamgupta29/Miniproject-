import { createRequire } from 'module';
import { execSync, execFileSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '../../');
const OUT_DIR = path.resolve(ROOT_DIR, 'frontend/public/assets/screenshots');
const DATA_DIR = path.resolve(ROOT_DIR, 'frontend/src/data');
const TEMP_DIR = 'C:\\temp_ui';

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.mkdirSync(TEMP_DIR, { recursive: true });

const require = createRequire(path.resolve(ROOT_DIR, 'frontend/package.json'));
const { chromium } = require('@playwright/test');

async function seedDemoStudyAndCrops() {
  console.log('Seeding clean DEMO-001 study, rendering all PDF pages, and extracting sample crops...');
  const pyScript = `
import json, sys, requests, pypdfium2 as pdfium
from pathlib import Path
from PIL import Image

sys.path.insert(0, r"${ROOT_DIR.replace(/\\/g, '\\\\')}")
from backend.services.study_service import study_service
from backend.services.clinical_service import clinical_service

out_dir = Path(r"${OUT_DIR.replace(/\\/g, '\\\\')}")
data_dir = Path(r"${DATA_DIR.replace(/\\/g, '\\\\')}")

# 1. Remove any stale claim_page_*.webp before rendering fresh real pages
for old in out_dir.glob("claim_page_*.webp"):
    old.unlink()

# 2. Reuse or create DEMO-001 from samples/sample_opg_1.png
existing = [s for s in study_service.list_studies(limit=50).items if s.patient_anonymous_id == "DEMO-001"]
target_id = None
for s in existing:
    if s.radiograph and "sample_opg_1" in (s.radiograph.original_filename or "") and s.status == "analyzed":
        target_id = s.study_id
        break

if not target_id:
    with open("samples/sample_opg_1.png", "rb") as f:
        r = requests.post(
            "http://127.0.0.1:8000/api/v1/studies/upload",
            files={"file": ("sample_opg_1.png", f, "image/png")},
            data={
                "patient_anonymous_id": "DEMO-001",
                "patient_name": "Demo Patient",
                "patient_age": "36",
                "patient_sex": "female",
                "referring_dentist": "Dr. A. Mehta",
                "insurer": "Sample Dental Plan",
                "chief_complaint": "Evaluation of lower molar sensitivity",
                "symptoms": "sensitivity",
                "modality": "panoramic_opg",
            },
            timeout=30,
        )
        r.raise_for_status()
        target_id = r.json()["study_id"]
    ar = requests.post(f"http://127.0.0.1:8000/api/v1/studies/{target_id}/analyze", timeout=60)
    ar.raise_for_status()

# 3. Export real multi-page Claim Pack PDF for DEMO-001 and render ALL pages
pdf_bytes = clinical_service.export_claim_pack_pdf(target_id)
pdf_path = Path(r"C:\\temp_ui\\demo_claim_pack.pdf")
pdf_path.write_bytes(pdf_bytes)

doc = pdfium.PdfDocument(str(pdf_path))
page_count = len(doc)
pages_meta = []
for idx in range(page_count):
    pil_page = doc[idx].render(scale=2.2).to_pil()
    fname = f"claim_page_{idx + 1}.webp"
    pil_page.save(out_dir / fname, "WEBP", quality=90)
    pages_meta.append({
        "page": idx + 1,
        "url": f"/assets/screenshots/{fname}",
        "width": pil_page.width,
        "height": pil_page.height,
    })

manifest = {
    "study_id": target_id,
    "patient_anonymous_id": "DEMO-001",
    "source_radiograph": "samples/sample_opg_1.png",
    "page_count": page_count,
    "pages": pages_meta,
}
(data_dir / "claim_pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n", encoding="utf-8")
print(f"Rendered all {page_count} real Claim Pack PDF pages -> {out_dir}")

# Also refresh story_pdf spread (pages 1 & 2) using v3 sunlit & night clinic backgrounds
p1 = doc[0].render(scale=2.6).to_pil()
p2 = doc[1].render(scale=2.6).to_pil() if page_count > 1 else p1
for theme, bg_hex in [("light", (244, 247, 247)), ("dark", (10, 20, 24))]:
    canvas = Image.new("RGB", (2400, 1500), bg_hex)
    pad = 75
    th = 1500 - pad * 2
    s1 = p1.resize((int(p1.width * th / p1.height), th), Image.Resampling.LANCZOS)
    s2 = p2.resize((int(p2.width * th / p2.height), th), Image.Resampling.LANCZOS)
    x0 = (2400 - (s1.width + 48 + s2.width)) // 2
    canvas.paste(s1, (x0, pad))
    canvas.paste(s2, (x0 + s1.width + 48, pad))
    canvas.save(out_dir / f"story_pdf_{theme}.webp", "WEBP", quality=90)

# 4. Extract real detection crops from samples/ via demo_findings.json (no faked crops)
demo = json.loads((data_dir / "demo_findings.json").read_text(encoding="utf-8"))
sample_entries = demo.get("samples", [])
best_by_cond = {}
for s in sample_entries:
    s_id = s.get("id")
    img_path = Path("samples") / f"{s_id}.png"
    if not img_path.exists():
        continue
    for f in s.get("findings", []):
        cond = f.get("condition")
        conf = float(f.get("confidence", 0))
        if cond and (cond not in best_by_cond or conf > best_by_cond[cond]["conf"]):
            best_by_cond[cond] = {"img": img_path, "bbox": f["bbox"], "conf": conf, "tooth": f.get("tooth_fdi"), "sample": s_id}

for cond in ("caries", "deep_caries", "impacted_tooth"):
    info = best_by_cond.get(cond)
    if not info:
        continue
    with Image.open(info["img"]) as im:
        im_rgb = im.convert("RGB")
        w, h = im_rgb.size
        x1, y1, x2, y2 = info["bbox"]
        bw, bh = max(80.0, x2 - x1), max(80.0, y2 - y1)
        pad_x, pad_y = bw * 0.55, bh * 0.45
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(w, int(x2 + pad_x))
        cy2 = min(h, int(y2 + pad_y))
        crop = im_rgb.crop((cx1, cy1, cx2, cy2))
        crop.save(out_dir / f"crop_{cond}.webp", "WEBP", quality=92)
        print(f"Saved real crop_{cond}.webp from {info['sample']} tooth #{info['tooth']} (conf={info['conf']:.3f})")

print("DEMO_STUDY_ID=" + target_id)
`;
  const tmpPy = path.join(TEMP_DIR, 'seed_demo_v3.py');
  fs.writeFileSync(tmpPy, pyScript);
  const out = execSync(`"${path.join(ROOT_DIR, '.venv/Scripts/python.exe')}" "${tmpPy}"`, {
    cwd: ROOT_DIR,
    encoding: 'utf8',
  });
  console.log(out.trim());
  const match = out.match(/DEMO_STUDY_ID=([A-Z0-9-]+)/);
  if (!match) throw new Error('Failed to parse DEMO_STUDY_ID');
  return match[1];
}

function pngToWebp(pngPath, webpPath) {
  execFileSync(
    path.join(ROOT_DIR, '.venv/Scripts/python.exe'),
    ['-c', 'import sys; from PIL import Image; Image.open(sys.argv[1]).save(sys.argv[2], "WEBP", quality=90)', pngPath, webpPath],
    { cwd: ROOT_DIR }
  );
  fs.unlinkSync(pngPath);
}

async function hideToasts(page) {
  await page.evaluate(() => {
    document.querySelectorAll('[role="alert"], .toast, [data-toast]').forEach((el) => {
      if (el.textContent && !el.textContent.includes('Draft for dentist review')) {
        el.style.display = 'none';
      }
    });
  });
}

async function run() {
  const demoStudyId = await seedDemoStudyAndCrops();
  const browser = await chromium.launch({ headless: true });

  try {
    for (const theme of ['light', 'dark']) {
      console.log(`\nCapturing full uncropped 1600x1000@2x stories for theme: ${theme}...`);
      const context = await browser.newContext({
        viewport: { width: 1600, height: 1000 },
        deviceScaleFactor: 2,
      });
      await context.addInitScript((t) => localStorage.setItem('dentrace_theme', t), theme);
      const page = await context.newPage();

      // 1. Capture Intake Form (uncropped at top=0, DEMO-001 + sample_opg_1.png attached from production :8000)
      await page.goto('http://127.0.0.1:8000/intake', { waitUntil: 'networkidle' });
      await page.fill('#patientAnonymousId', 'DEMO-001');
      await page.fill('#patientName', 'Demo Patient');
      await page.fill('#insurer', 'Sample Dental Plan');
      await page.fill('#chiefComplaint', 'Evaluation of lower molar sensitivity');
      const loadBtn = page.locator('text=Load Sample OPG 1');
      await loadBtn.click();
      await page.waitForSelector('.file-preview-card', { timeout: 5000 });
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.waitForTimeout(350);
      await hideToasts(page);

      const intakePng = path.join(TEMP_DIR, `tmp_intake_${theme}.png`);
      await page.screenshot({ path: intakePng });
      pngToWebp(intakePng, path.join(OUT_DIR, `story_intake_${theme}.webp`));
      console.log(`  Saved 1600x1000@2x WebP: story_intake_${theme}.webp`);

      // 2. Capture Studio with DEMO-001 (DENTEX only, full uncropped from production :8000)
      await page.goto(`http://127.0.0.1:8000/studio?studyId=${demoStudyId}`, { waitUntil: 'domcontentloaded' });
      await page.waitForSelector('img[alt="Dental Radiograph"]', { timeout: 12000 }).catch(() => {});
      await page.waitForFunction(
        () => !document.body.innerText.includes('Loading 3D Anatomy Model'),
        null,
        { timeout: 14000 }
      ).catch(() => {});
      await page.waitForTimeout(1200);
      await hideToasts(page);

      const studioPng = path.join(TEMP_DIR, `tmp_studio_${theme}.png`);
      await page.screenshot({ path: studioPng });
      pngToWebp(studioPng, path.join(OUT_DIR, `story_studio_${theme}.webp`));
      console.log(`  Saved 1600x1000@2x WebP: story_studio_${theme}.webp`);

      // 3. Open Pre-Authorization Claim Studio modal & wait for narrative to finish before capture
      const reportBtn = page.getByRole('button', { name: /Download Claim Pack PDF/i });
      await reportBtn.click();
      await page.waitForFunction(
        () => {
          const modalText = document.body.innerText || '';
          const ta = document.querySelector('textarea');
          return (
            !modalText.includes('Drafting via local Ollama') &&
            ta &&
            ta.value.trim().length > 40
          );
        },
        null,
        { timeout: 65000 }
      ).catch(() => {});
      await page.waitForTimeout(500);
      await hideToasts(page);

      const reviewPng = path.join(TEMP_DIR, `tmp_review_${theme}.png`);
      await page.screenshot({ path: reviewPng });
      pngToWebp(reviewPng, path.join(OUT_DIR, `story_review_${theme}.webp`));
      console.log(`  Saved 1600x1000@2x WebP: story_review_${theme}.webp`);

      await context.close();
    }

    // Verify asset allowlist
    console.log('\nRunning asset allowlist check...');
    const checkOut = execSync(
      `"${path.join(ROOT_DIR, '.venv/Scripts/python.exe')}" "${path.join(ROOT_DIR, 'scripts/check_asset_allowlist.py')}"`,
      { cwd: ROOT_DIR, encoding: 'utf8' }
    );
    console.log(checkOut.trim());
  } finally {
    await browser.close();
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
