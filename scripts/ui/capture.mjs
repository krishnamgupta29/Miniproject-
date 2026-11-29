import { createRequire } from 'module';
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '../../');
const OUT_DIR = 'C:\\temp_ui\\v5_verify';
const BASE_URL = 'http://127.0.0.1:8000';

fs.mkdirSync(OUT_DIR, { recursive: true });

const require = createRequire(path.resolve(ROOT_DIR, 'frontend/package.json'));
const { chromium } = require('@playwright/test');

const DOC_ROUTES = [
  '/privacy',
  '/terms',
  '/licences',
  '/accessibility',
  '/security',
  '/changelog',
  '/models',
  '/clinical-notice',
];

async function runAxe(page, label) {
  const axePath = path.resolve(ROOT_DIR, 'frontend/node_modules/axe-core/axe.min.js');
  const axeSource = fs.readFileSync(axePath, 'utf8');
  await page.evaluate(axeSource);
  const violations = await page.evaluate(async () => {
    const results = await window.axe.run({
      runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa'] },
    });
    return results.violations.filter((v) => v.impact === 'critical' || v.impact === 'serious');
  });
  console.log(`[AXE] ${label}: ${violations.length} critical/serious violations`);
  if (violations.length > 0) {
    console.error(
      JSON.stringify(
        violations.map((v) => ({ id: v.id, impact: v.impact, nodes: v.nodes.length, msg: v.help })),
        null,
        2
      )
    );
  }
  return violations.length;
}

async function sampleFps(page, durationMs) {
  return page.evaluate((ms) => {
    return new Promise((resolve) => {
      const dts = [];
      let prev = performance.now();
      const start = prev;
      function step(now) {
        dts.push(now - prev);
        prev = now;
        if (now - start < ms) {
          requestAnimationFrame(step);
        } else {
          const valid = dts.slice(2);
          const avg = valid.reduce((a, b) => a + b, 0) / Math.max(valid.length, 1);
          const sortedDesc = [...valid].sort((a, b) => b - a);
          const idx1PctLow = Math.max(0, Math.floor(sortedDesc.length * 0.01));
          const dt1PctLow = sortedDesc[idx1PctLow] || avg;
          resolve({
            frames: valid.length,
            avgFps: Number((1000 / Math.max(avg, 0.1)).toFixed(2)),
            onePctLowFps: Number((1000 / Math.max(dt1PctLow, 0.1)).toFixed(2)),
            heapMB: performance.memory ? Number((performance.memory.usedJSHeapSize / 1e6).toFixed(2)) : null,
          });
        }
      }
      requestAnimationFrame(step);
    });
  }, durationMs);
}

async function runVerification() {
  console.log('='.repeat(76));
  console.log(`DENTRACE v5 PRODUCTION VERIFICATION SUITE (${BASE_URL})`);
  console.log('='.repeat(76));

  // 1. Headed Chrome FPS: Hero Idle, Hero Scroll (260vh), Pinned Workflow
  console.log('\n[1/5] Measuring Headed Chrome FPS (Hero Idle, Hero Scroll, Workflow)...');
  const headed = await chromium.launch({ headless: false });
  const fpsReport = {};
  try {
    const ctx = await headed.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await ctx.newPage();
    await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(1400);

    fpsReport.heroIdle = await sampleFps(page, 3500);
    fpsReport.heroActiveSlots = await page.evaluate(
      () => window.__DENTRACE_WEBGL__?.getActiveSlots?.() || []
    );

    const scrollPerfPromise = sampleFps(page, 3800);
    for (let s = 0; s <= 12; s++) {
      await page.evaluate((y) => window.scrollTo(0, y), s * 130);
      await page.waitForTimeout(260);
    }
    fpsReport.heroScroll = await scrollPerfPromise;

    await page.locator('#workflow').scrollIntoViewIfNeeded();
    await page.waitForTimeout(450);
    const wfPerfPromise = sampleFps(page, 3200);
    for (let step = 1; step <= 4; step++) {
      await page.getByRole('tab', { name: new RegExp(`^0${step}`) }).click();
      await page.waitForTimeout(400);
    }
    fpsReport.workflow = await wfPerfPromise;

    fpsReport.qualityLadderStage = await page.evaluate(
      () => window.__DENTRACE_WEBGL__?.getQualityStage?.() ?? -1
    );
    console.log('  FPS & Heap Report:', JSON.stringify(fpsReport, null, 2));
    await ctx.close();
  } finally {
    await headed.close();
  }

  // 2. Hero Scroll Timeline Captures (0, 25, 50, 75, 100%) across Light & Dark
  const browser = await chromium.launch({ headless: true });
  const externalRequests = [];
  const viteDevLeaks = [];
  let axeFailures = 0;
  let overflowCount = 0;
  const brokenImages = [];

  try {
    console.log('\n[2/5] Capturing Hero 260vh unroll (0, 25, 50, 75, 100%) in Light & Dark...');
    for (const theme of ['light', 'dark']) {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
      await ctx.addInitScript((t) => localStorage.setItem('dentrace_theme', t), theme);
      const page = await ctx.newPage();
      await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
      await page.waitForTimeout(1300);

      // Total pin travel = trackHeight (260vh) - stickyFrame (100vh - 52px)
      const trackTravel = await page.evaluate(() => {
        const track = document.querySelector('.hero-pin-track-v5');
        const sticky = document.querySelector('.hero-sticky-frame');
        if (!track || !sticky) return 1440;
        return Math.max(100, track.getBoundingClientRect().height - sticky.getBoundingClientRect().height);
      });

      for (const pct of [0, 25, 50, 75, 100]) {
        const y = Math.round((pct / 100) * trackTravel);
        await page.evaluate((yPos) => window.scrollTo(0, yPos), y);
        await page.waitForTimeout(320);
        await page.screenshot({ path: path.join(OUT_DIR, `hero_${theme}_scroll_${pct}.png`) });
      }
      await ctx.close();
    }

    // 3. Full Sweep of All v5 Sections, Workflow Steps, Claim Pack Pages, Validation, 1440x900 & 390x844
    console.log('\n[3/5] Capturing Statement, Intended Use, Workflow 4 steps, Clinician, Claim Pack, Validation + Axe...');
    for (const theme of ['light', 'dark']) {
      for (const vp of [
        { name: '1440x900', width: 1440, height: 900 },
        { name: '390x844', width: 390, height: 844 },
      ]) {
        const ctx = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
        await ctx.addInitScript((t) => localStorage.setItem('dentrace_theme', t), theme);
        const page = await ctx.newPage();

        page.on('request', (req) => {
          const url = req.url();
          if (url.includes(':5173') || url.includes('/node_modules/.vite') || url.includes('/@vite')) {
            viteDevLeaks.push(`${theme}/${vp.name}: ${url}`);
          }
          if (!url.startsWith('http://127.0.0.1:8000') && !url.startsWith('data:') && !url.startsWith('blob:')) {
            externalRequests.push(`${theme}/${vp.name}: ${url}`);
          }
        });

        await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
        await page.waitForTimeout(1300);
        if (await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) {
          overflowCount++;
          console.warn(`[OVERFLOW] Landing ${theme} ${vp.name}`);
        }
        await page.screenshot({ path: path.join(OUT_DIR, `sec_00_hero_${theme}_${vp.name}.png`) });

        if (vp.name === '1440x900') {
          axeFailures += await runAxe(page, `Landing (${theme})`);

          // 01 Statement (scrolled into midpoint to show swipes + circle)
          await page.locator('#statement').scrollIntoViewIfNeeded();
          await page.evaluate(() => window.scrollBy(0, 140));
          await page.waitForTimeout(450);
          await page.screenshot({ path: path.join(OUT_DIR, `sec_01_statement_${theme}.png`) });

          // 02 Intended Use (3D + Matrix)
          await page.locator('#intended-use').scrollIntoViewIfNeeded();
          await page.waitForTimeout(550);
          await page.screenshot({ path: path.join(OUT_DIR, `sec_02_intended_use_${theme}.png`) });

          // 03 What it detects
          await page.locator('#what-it-detects').scrollIntoViewIfNeeded();
          await page.waitForTimeout(550);
          await page.screenshot({ path: path.join(OUT_DIR, `sec_03_detects_${theme}.png`) });

          // 04 Workflow (all 4 steps via tabs/scroll)
          await page.locator('#workflow').scrollIntoViewIfNeeded();
          await page.waitForTimeout(400);
          for (let step = 1; step <= 4; step++) {
            await page.locator('#workflow').getByRole('tab', { name: new RegExp(`^0${step}`) }).click();
            await page.waitForTimeout(350);
            await page.screenshot({ path: path.join(OUT_DIR, `sec_04_workflow_step${step}_${theme}.png`) });
          }

          // 05 Clinician in control
          await page.locator('#clinician-control').scrollIntoViewIfNeeded();
          await page.waitForTimeout(350);
          await page.screenshot({ path: path.join(OUT_DIR, `sec_05_clinician_${theme}.png`) });

          // 06 Claim pack (Pages 1, 3, 6)
          await page.locator('#claim-pack').scrollIntoViewIfNeeded();
          await page.waitForTimeout(450);
          for (const pNum of [1, 3, 6]) {
            await page.locator('#claim-pack').getByRole('tab', { name: `Page ${pNum}` }).click();
            await page.waitForTimeout(350);
            await page.screenshot({ path: path.join(OUT_DIR, `sec_06_claim_page${pNum}_${theme}.png`) });
          }

          // 07 Validation (dot mosaic + odontogram + charts + stacked time bar)
          await page.locator('#validation .validation-hero-mosaic').scrollIntoViewIfNeeded();
          await page.waitForTimeout(1100); // wait for 900ms mosaic & bar transitions
          await page.screenshot({ path: path.join(OUT_DIR, `sec_07_validation_mosaic_${theme}.png`) });
          await page.locator('#validation figure.chart-card').first().scrollIntoViewIfNeeded();
          await page.waitForTimeout(450);
          await page.screenshot({ path: path.join(OUT_DIR, `sec_07_validation_top_${theme}.png`) });
          await page.locator('#validation .charts-grid').scrollIntoViewIfNeeded();
          await page.waitForTimeout(450);
          await page.screenshot({ path: path.join(OUT_DIR, `sec_07_validation_charts_${theme}.png`) });
          await page.locator('#validation .time-stacked-bar').scrollIntoViewIfNeeded();
          await page.waitForTimeout(350);
          await page.screenshot({ path: path.join(OUT_DIR, `sec_07_validation_time_${theme}.png`) });

          // 08 Models & 09 Privacy & Footer
          await page.locator('#privacy').scrollIntoViewIfNeeded();
          await page.waitForTimeout(750);
          await page.screenshot({ path: path.join(OUT_DIR, `sec_09_privacy_${theme}.png`) });
          await page.locator('footer.site-footer').scrollIntoViewIfNeeded();
          await page.waitForTimeout(300);
          await page.screenshot({ path: path.join(OUT_DIR, `sec_footer_${theme}.png`) });

          const privacyText = await page.locator('#privacy').innerText();
          if (privacyText.includes(':5173') || privacyText.includes('.vite') || privacyText.includes('node_modules')) {
            viteDevLeaks.push(`${theme}: Privacy inspector table leaked Vite dev path!`);
          }

          const broken = await page.evaluate(() =>
            Array.from(document.querySelectorAll('img'))
              .filter((i) => !i.complete || i.naturalWidth === 0)
              .map((i) => i.getAttribute('src'))
          );
          if (broken.length) brokenImages.push(`${theme}: ${broken.join(', ')}`);

          for (const route of DOC_ROUTES) {
            await page.goto(`${BASE_URL}${route}`, { waitUntil: 'networkidle' });
            await page.waitForTimeout(180);
            if (await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) overflowCount++;
            axeFailures += await runAxe(page, `${route} (${theme})`);
          }
        } else {
          // 390x844 mobile sweep of key bands
          await page.locator('#intended-use').scrollIntoViewIfNeeded();
          await page.waitForTimeout(300);
          await page.screenshot({ path: path.join(OUT_DIR, `mobile_intended_${theme}_390.png`) });
          await page.locator('#validation').scrollIntoViewIfNeeded();
          await page.waitForTimeout(800);
          await page.screenshot({ path: path.join(OUT_DIR, `mobile_validation_${theme}_390.png`) });
        }

        await ctx.close();
      }
    }

    // 4. Verify removed sections absent & Reduced Motion
    console.log('\n[4/5] Verifying removed Safety Gates section absence & reduced motion...');
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
      const page = await ctx.newPage();
      await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
      const removedExists = (await page.locator('#safety-gates').count()) > 0;
      console.log('  Removed #safety-gates present:', removedExists);
      if (removedExists) throw new Error('#safety-gates should have been removed!');
      await page.waitForTimeout(450);
      await page.screenshot({ path: path.join(OUT_DIR, `fallback_reduced_motion.png`) });
      await ctx.close();
    }
  } finally {
    await browser.close();
  }

  // 5. WebGL-disabled Fallback
  console.log('\n[5/5] Verifying WebGL-disabled SVG poster fallback...');
  {
    const noGl = await chromium.launch({ headless: true, args: ['--disable-webgl', '--disable-webgl2'] });
    try {
      const ctx = await noGl.newContext({ viewport: { width: 1440, height: 900 } });
      const page = await ctx.newPage();
      await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
      await page.waitForTimeout(450);
      await page.screenshot({ path: path.join(OUT_DIR, `fallback_no_webgl.png`) });
      await ctx.close();
    } finally {
      await noGl.close();
    }
  }

  console.log('\n' + '='.repeat(76));
  console.log('v5 VERIFICATION SUMMARY');
  console.log('='.repeat(76));
  console.log('Axe critical/serious violations:', axeFailures);
  console.log('Horizontal overflow viewports:', overflowCount);
  console.log('External requests count:', externalRequests.length, externalRequests);
  console.log('Vite/:5173 path leaks:', viteDevLeaks.length, viteDevLeaks);
  console.log('Broken images:', brokenImages.length, brokenImages);
  console.log('Screenshots output dir:', OUT_DIR);

  if (axeFailures > 0 || overflowCount > 0 || externalRequests.length > 0 || viteDevLeaks.length > 0 || brokenImages.length > 0) {
    console.error('VERIFICATION FAILED CHECKS!');
    process.exit(1);
  }
}

runVerification().catch((err) => {
  console.error(err);
  process.exit(1);
});
