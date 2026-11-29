import { createRequire } from 'module';
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { execSync } from 'child_process';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '../../');
const SCREEN_DIR = path.resolve(ROOT_DIR, 'frontend/public/assets/screenshots');
const TEMP_DIR = 'C:\\temp_ui';

fs.mkdirSync(SCREEN_DIR, { recursive: true });
fs.mkdirSync(TEMP_DIR, { recursive: true });

const require = createRequire(path.resolve(ROOT_DIR, 'frontend/package.json'));
const { chromium } = require('@playwright/test');
const AXE_PATH = path.resolve(ROOT_DIR, 'frontend/node_modules/axe-core/axe.min.js');

const BASE = 'http://127.0.0.1:8000';

async function setTheme(page, theme) {
  await page.evaluate((t) => {
    localStorage.setItem('dentrace_theme', t);
    document.documentElement.setAttribute('data-theme', t);
  }, theme);
}

async function captureIopaWorkflowAndTests(browser) {
  console.log('[1/5] Capturing IOPA workflow screens & testing FDI-required UI guard...');
  // Create 2 IOPA studies via API: denpar_test_75.jpg (measured) & rct_pearl_test_803.jpg (RCT + pose)
  const seedOut = execSync(`.venv\\Scripts\\python.exe scripts\\ui\\seed_iopa_demo_for_ui.py`, { cwd: ROOT_DIR, encoding: 'utf-8' });
  const { sid1, sid2 } = JSON.parse(seedOut.trim().split('\n').pop());

  for (const theme of ['light', 'dark']) {
    const ctx = await browser.newContext({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 2 });
    const page = await ctx.newPage();
    await page.addInitScript((t) => { localStorage.setItem('dentrace_theme', t); }, theme);

    // 1. Intake with IOPA card selected
    await page.goto(`${BASE}/intake`, { waitUntil: 'domcontentloaded' });
    await page.locator('.modality-card', { hasText: 'Intraoral Periapical (IOPA)' }).waitFor({ state: 'visible', timeout: 15000 });
    await page.locator('.modality-card', { hasText: 'Intraoral Periapical (IOPA)' }).click();
    await page.waitForTimeout(300);
    const intakeP = path.join(SCREEN_DIR, `iopa_step1_intake_${theme}.webp`);
    await page.screenshot({ path: intakeP, type: 'jpeg', quality: 90 });
    fs.copyFileSync(intakeP, path.join(TEMP_DIR, `iopa_step1_intake_${theme}.png`));

    // 2. Studio measured case (sid2) + test FDI required before confirm on sid2
    await page.goto(`${BASE}/studio?studyId=${sid2}`, { waitUntil: 'domcontentloaded' });
    await page.locator('button', { hasText: /^Confirm$/ }).first().waitFor({ state: 'visible', timeout: 15000 });
    await page.waitForTimeout(800);
    // Click Confirm on first finding without selecting FDI -> assert error banner appears!
    const confirmBtn = page.locator('button', { hasText: /^Confirm$/ }).first();
    await confirmBtn.click();
    await page.waitForTimeout(400);
    const errVisible = await page.locator('text=FDI tooth number must be selected').count();
    if (errVisible === 0) throw new Error('Expected FDI-required error when confirming IOPA finding without FDI');

    const measP = path.join(SCREEN_DIR, `iopa_step2_measured_${theme}.webp`);
    await page.screenshot({ path: measP, type: 'jpeg', quality: 90 });
    fs.copyFileSync(measP, path.join(TEMP_DIR, `iopa_step2_measured_${theme}.png`));

    // 3. Studio abstained/RCT case (sid1)
    await page.goto(`${BASE}/studio?studyId=${sid1}`, { waitUntil: 'domcontentloaded' });
    await page.waitForTimeout(1500);
    const absP = path.join(SCREEN_DIR, `iopa_step3_abstained_${theme}.webp`);
    await page.screenshot({ path: absP, type: 'jpeg', quality: 90 });
    fs.copyFileSync(absP, path.join(TEMP_DIR, `iopa_step3_abstained_${theme}.png`));

    await ctx.close();
  }

  // Cleanup temp studies
  execSync(`.venv\\Scripts\\python.exe -c "import requests; requests.delete('${BASE}/api/v1/studies/${sid1}?hard_delete=true'); requests.delete('${BASE}/api/v1/studies/${sid2}?hard_delete=true')"`, { cwd: ROOT_DIR });
}

async function captureHeroSequenceAndVideos(browser) {
  console.log('[2/5] Capturing Hero scroll sequence (0..100%) and webm videos in both themes...');
  const pcts = [0, 10, 25, 40, 55, 70, 85, 100];
  for (const theme of ['light', 'dark']) {
    const ctx = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      recordVideo: { dir: TEMP_DIR, size: { width: 1440, height: 900 } },
    });
    const page = await ctx.newPage();
    await page.addInitScript((t) => { localStorage.setItem('dentrace_theme', t); }, theme);
    await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(1400);

    const trackBox = await page.locator('.hero-pin-track-v5').boundingBox();
    const maxScroll = Math.max(100, (trackBox?.height || 2340) - 900);
    for (const p of pcts) {
      await page.evaluate((y) => window.scrollTo(0, y), Math.round((p / 100) * maxScroll));
      await page.waitForTimeout(350);
      await page.screenshot({ path: path.join(TEMP_DIR, `hero_seq_${theme}_${String(p).padStart(3, '0')}.png`) });
    }
    const vidPath = await page.video().path();
    await ctx.close();
    fs.renameSync(vidPath, path.join(TEMP_DIR, `hero_intro_${theme}.webm`));

    // Workflow stepper video
    const wCtx = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      recordVideo: { dir: TEMP_DIR, size: { width: 1440, height: 900 } },
    });
    const wPage = await wCtx.newPage();
    await wPage.addInitScript((t) => { localStorage.setItem('dentrace_theme', t); }, theme);
    await wPage.goto(`${BASE}/`, { waitUntil: 'networkidle' });
    await wPage.locator('#workflow').scrollIntoViewIfNeeded();
    await wPage.waitForTimeout(600);
    for (let i = 0; i < 4; i++) {
      await wPage.locator('.workflow-rail-item').nth(i).click();
      await wPage.waitForTimeout(450);
    }
    await wPage.locator('button[role="tab"]', { hasText: /^IOPA$/ }).click();
    await wPage.waitForTimeout(600);
    const wVid = await wPage.video().path();
    await wCtx.close();
    fs.renameSync(wVid, path.join(TEMP_DIR, `workflow_stepper_${theme}.webm`));
  }
}

async function captureSectionsAndAudit(browser) {
  console.log('[3/5] Capturing changed sections at 1440x900 and 390x844, plus axe-core & network audit...');
  const viewports = [
    { name: '1440x900', width: 1440, height: 900 },
    { name: '390x844', width: 390, height: 844 },
  ];
  const sections = [
    ['intended', '#intended-use'],
    ['workflow', '#workflow'],
    ['validation', '#validation'],
    ['models', '#models'],
    ['closing', '#get-started'],
    ['footer', 'footer'],
  ];

  const auditReport = { axe: {}, network_violations: [], broken_links: [] };

  for (const theme of ['light', 'dark']) {
    for (const vp of viewports) {
      const ctx = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
      const page = await ctx.newPage();
      await page.addInitScript((t) => { localStorage.setItem('dentrace_theme', t); }, theme);
      const nonLocal = [];
      page.on('request', (req) => {
        const u = req.url();
        if (!u.startsWith('http://127.0.0.1:8000') && !u.startsWith('data:') && !u.startsWith('blob:')) {
          nonLocal.push(u);
        }
        if (u.includes('/@vite') || u.includes('/src/')) {
          nonLocal.push(`VITE_DEV:${u}`);
        }
      });

      await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
      await page.waitForTimeout(800);

      for (const [sname, sel] of sections) {
        const el = page.locator(sel).first();
        await el.scrollIntoViewIfNeeded();
        await page.waitForTimeout(300);
        await el.screenshot({ path: path.join(TEMP_DIR, `sec_${sname}_${theme}_${vp.name}.png`) });
      }

      if (vp.name === '1440x900') {
        const axeSource = fs.readFileSync(AXE_PATH, 'utf8');
        await page.evaluate(axeSource);
        const axeRes = await page.evaluate(async () => await window.axe.run({ runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa'] } }));
        const serious = axeRes.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
        auditReport.axe[theme] = { total_violations: axeRes.violations.length, serious_or_critical: serious.length, ids: serious.map((s) => s.id) };

        // Check all nav and footer internal links
        const hrefs = await page.evaluate(() => {
          return Array.from(document.querySelectorAll('header a, footer a'))
            .map((a) => a.getAttribute('href'))
            .filter((h) => h && h.startsWith('/'));
        });
        for (const h of [...new Set(hrefs)]) {
          const r = await page.request.get(`${BASE}${h}`);
          if (r.status() >= 400) auditReport.broken_links.push({ href: h, status: r.status() });
        }
      }

      if (nonLocal.length > 0) auditReport.network_violations.push({ theme, vp: vp.name, nonLocal });
      await ctx.close();
    }
  }

  fs.writeFileSync(path.join(TEMP_DIR, 'part_c_audit.json'), JSON.stringify(auditReport, null, 2));
  console.log('Part C audit:', JSON.stringify(auditReport));
  for (const theme of ['light', 'dark']) {
    if (auditReport.axe[theme].serious_or_critical > 0) {
      throw new Error(`axe-core serious/critical violations in ${theme}: ${JSON.stringify(auditReport.axe[theme])}`);
    }
  }
  if (auditReport.network_violations.length > 0) throw new Error('Non-local or Vite dev requests detected');
  if (auditReport.broken_links.length > 0) throw new Error('Broken links detected');
}

async function main() {
  const browser = await chromium.launch({ headless: true });
  try {
    await captureIopaWorkflowAndTests(browser);
    await captureHeroSequenceAndVideos(browser);
    await captureSectionsAndAudit(browser);
  } finally {
    await browser.close();
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
