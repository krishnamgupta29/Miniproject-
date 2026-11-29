# Hariom — Git Push Steps (PUSH 3RD / LAST)

Run in **PowerShell** after **Keshav** (1st) and **Krishnam** (2nd) have both pushed. Do **NOT** use `--author` for anyone else's commits, and use your GitHub `noreply` email.

## 1. Clone Fresh Copy (or Pull Latest `main`) & Configure Identity
```powershell
git clone <REPO_URL> dentrace_hariom
cd dentrace_hariom
git config user.name "<HARIOM_FULL_NAME>"
git config user.email "<ID+hariom-username@users.noreply.github.com>"
git pull --rebase origin main
```

## 2. Remove Obsolete Frontend/Doc Files & Copy Hand-Off Files
```powershell
# Remove obsolete docs, AGENTS.md, legacy frontend components/tests, and old screenshot scripts:
$legacyFiles = @(
  "AGENTS.md"
  "docs/CLINICAL_SAFETY.md"
  "docs/DECISIONS.md"
  "docs/DENTRACE_DESIGN_SYSTEM_REPORT.md"
  "docs/DENTRACE_FRONTEND_IMPLEMENTATION_REPORT.md"
  "docs/DENTRACE_PDF_VALIDATION.md"
  "docs/DENTRACE_WORKFLOW_VALIDATION.md"
  "docs/FRONTEND_DESIGN_SYSTEM.md"
  "docs/FRONTEND_INTEGRATION_CONTRACT.md"
  "docs/IMPLEMENTATION_ROADMAP.md"
  "docs/LEVEL_0_5_AUDIT.md"
  "docs/LEVEL_10_5_DESIGN_SYSTEM.md"
  "docs/LEVEL_10_5_FUNCTIONAL_TEST_REPORT.md"
  "docs/LEVEL_10_5_IMPLEMENTATION_REPORT.md"
  "docs/LEVEL_10_5_SCREENSHOT_REVIEW.md"
  "docs/LEVEL_10_CLINICAL_SAFETY_REVIEW.md"
  "docs/LEVEL_10_DEMO_SCRIPT.md"
  "docs/LEVEL_10_FINAL_REPORT.md"
  "docs/LEVEL_10_MODEL_EVALUATION.md"
  "docs/LEVEL_10_PS_COMPLIANCE_MATRIX.md"
  "docs/LEVEL_10_RELEASE_VALIDATION.md"
  "docs/LEVEL_11_ARCHITECTURE.md"
  "docs/LEVEL_11_FUNCTIONAL_TEST_REPORT.md"
  "docs/LEVEL_11_IMPLEMENTATION_REPORT.md"
  "docs/LEVEL_11_MIGRATION_PLAN.md"
  "docs/LEVEL_11_PS_COMPLIANCE_UPDATE.md"
  "docs/LEVEL_11_VISUAL_REVIEW.md"
  "docs/LEVEL_12_FUNCTIONAL_TEST_REPORT.md"
  "docs/LEVEL_12_IMPLEMENTATION_REPORT.md"
  "docs/LEVEL_12_VISUAL_REVIEW.md"
  "docs/LEVEL_13_ARCH_MODEL_AUDIT.md"
  "docs/LEVEL_13_CUTAWAY_MODEL_AUDIT.md"
  "docs/LEVEL_13_FDI_MAPPING_AUDIT.md"
  "docs/LEVEL_13_INTEGRATION_REPORT.md"
  "docs/LEVEL_13_LICENSE_ATTRIBUTION.md"
  "docs/LEVEL_13_TEST_REPORT.md"
  "docs/LEVEL_14_CURRENT_STATE_AUDIT.md"
  "docs/LEVEL_16_ANATOMICAL_MAPPING.md"
  "docs/LEVEL_16_IMPLEMENTATION_REPORT.md"
  "docs/LEVEL_16_MODEL_CLASS_SUPPORT.md"
  "docs/LEVEL_16_PDF_REPORT_VALIDATION.md"
  "docs/LEVEL_16_UI_TEST_REPORT.md"
  "docs/LEVEL_18_FINAL_INTEGRATION_REPORT.md"
  "docs/LEVEL_18_MODALITY_SUPPORT.md"
  "docs/LEVEL_18_PDF_VALIDATION.md"
  "docs/LEVEL_18_PRIVACY_AND_LICENSE_AUDIT.md"
  "docs/LEVEL_18_RELEASE_READINESS.md"
  "docs/LEVEL_18_SELECTED_TOOTH_VALIDATION.md"
  "docs/LEVEL_18_YELLOW_HIGHLIGHT_DEBUG_REPORT.md"
  "docs/LEVEL_19_ANATOMICAL_CORRELATION.md"
  "docs/LEVEL_19_FINAL_ACCEPTANCE.md"
  "docs/LEVEL_19_IMPLEMENTATION_REPORT.md"
  "docs/LEVEL_19_IOPA_WORKFLOW.md"
  "docs/LEVEL_19_MODEL_FEASIBILITY.md"
  "docs/LEVEL_19_PDF_VISUAL_VALIDATION.md"
  "docs/LEVEL_1_TEST_REPORT.md"
  "docs/LEVEL_20_3D_SYNCHRONIZATION_TESTS.md"
  "docs/LEVEL_20_FDI_VALIDATION.md"
  "docs/LEVEL_20_FINAL_ACCEPTANCE.md"
  "docs/LEVEL_20_IMPLEMENTATION_REPORT.md"
  "docs/LEVEL_20_OPG_MODALITY_DEBUG.md"
  "docs/LEVEL_20_PDF_VALIDATION.md"
  "docs/LEVEL_21_3D_ANATOMY_VALIDATION.md"
  "docs/LEVEL_21_FINAL_ACCEPTANCE.md"
  "docs/LEVEL_21_HOME_PAGE_UX_REPORT.md"
  "docs/LEVEL_21_IMPLEMENTATION_REPORT.md"
  "docs/LEVEL_21_PATIENT_HISTORY_VALIDATION.md"
  "docs/LEVEL_21_PDF_VISUAL_VALIDATION.md"
  "docs/LEVEL_21_XRAY_IMAGE_QUALITY_AUDIT.md"
  "docs/LEVEL_4_CLINICAL_EVIDENCE_ENGINE.md"
  "docs/LEVEL_4_INSURANCE_RULES.md"
  "docs/LEVEL_4_NARRATIVE_EVALUATION.md"
  "docs/LEVEL_4_OLLAMA_INTEGRATION.md"
  "docs/LEVEL_4_PDF_EXPORT.md"
  "docs/LEVEL_4_TEST_REPORT.md"
  "docs/LEVEL_5_COMPONENT_LIBRARY.md"
  "docs/LEVEL_5_FRONTEND_DESIGN.md"
  "docs/LEVEL_5_UI_TEST_REPORT.md"
  "docs/LEVEL_5_VISUAL_REVIEW.md"
  "docs/LEVEL_7_INTEGRATION_REPORT.md"
  "docs/LEVEL_8_DEPENDENCY_AUDIT.md"
  "docs/LEVEL_8_PERFORMANCE_REPORT.md"
  "docs/LEVEL_8_PRIVACY_AUDIT.md"
  "docs/LEVEL_8_SECURITY_AUDIT.md"
  "docs/LEVEL_8_TEST_REPORT.md"
  "docs/LEVEL_9_INSTALLER_BUILD.md"
  "docs/LEVEL_9_KNOWN_LIMITATIONS.md"
  "docs/LEVEL_9_MODEL_DISTRIBUTION.md"
  "docs/LEVEL_9_OFFLINE_VALIDATION.md"
  "docs/LEVEL_9_PACKAGING_ARCHITECTURE.md"
  "docs/LEVEL_9_RELEASE_TEST_REPORT.md"
  "docs/LEVEL_9_SECURITY_REVIEW.md"
  "docs/LEVEL_STATUS.md"
  "docs/PS_REQUIREMENTS.md"
  "docs/RELEASE_MANIFEST.md"
  "docs/RESEARCH_SOURCES.md"
  "docs/USER_INSTALLATION_GUIDE.md"
  "docs/USER_TROUBLESHOOTING.md"
  "docs/design-system/dentrace-workstation/MASTER.md"
  "docs/level_4_clinical_benchmark.json"
  "docs/level_7_performance_benchmark.json"
  "frontend/playwright.config.ts"
  "frontend/src/components/hero/HeroExactTooth3D.tsx"
  "frontend/src/components/layout/Disclaimer.tsx"
  "frontend/src/components/layout/Header.tsx"
  "frontend/src/components/layout/Shell.tsx"
  "frontend/src/components/layout/Sidebar.tsx"
  "frontend/src/components/odontogram/Odontogram2D.tsx"
  "frontend/src/context/StudyContext.tsx"
  "frontend/tests/dentrace.spec.ts"
  "frontend/tests/level_12_single_page.spec.ts"
  "scripts/capture_level_10_5_screenshots.py"
  "scripts/capture_level_11_screenshots.py"
  "scripts/capture_level_12_screenshots.py"
  "scripts/test_level_10_5_frontend.py"
  "scripts/write_level_6_1_docs.py"
)
git rm -q -f --ignore-unmatch -- $legacyFiles

# Copy C:\handoff\hariom\ contents (excluding the 3 instruction files) into repo root:
Get-ChildItem "C:\handoff\hariom" -Force |
  Where-Object { $_.Name -notin @("WHAT_THIS_DOES.md", "COMMIT_STEPS.md", "CHECKLIST.txt") } |
  ForEach-Object { Copy-Item $_.FullName -Destination "." -Recurse -Force }
```

## 3. Create 4 Logical Commits (NO `git add .` — Explicit Paths Only)

### Commit 1: Clean React + Three.js workstation frontend, assets & pruned npm packages
```powershell
git add frontend/index.html frontend/package.json frontend/package-lock.json frontend/tsconfig.json frontend/vite.config.ts frontend/public/ frontend/src/
git commit -m "feat(frontend): clean unused v3 components/fonts, fix footer links and hero animations"
```

### Commit 2: UI verification scripts, allowlist guard & metadata generators
```powershell
git add scripts/ui/ scripts/check_asset_allowlist.py scripts/generate_results_json.py scripts/generate_v4_metadata.py
git commit -m "chore(ui): align asset allowlist guard with samples/iopa and update metadata scripts"
```

### Commit 3: Public sample OPG/IOPA radiographs and upstream sample licenses
```powershell
git add samples/
git commit -m "chore(samples): keep permitted DENTEX OPG and DenPAR/RCT-PEARL IOPA samples with licenses"
```

### Commit 4: Root docs, notices, canonical launcher wrapper, `.gitignore`, and `pytest.ini`
```powershell
git add README.md NOTICE.md docs/ARCHITECTURE.md docs/PAGE_CLAIMS.md docs/DEMO_SCRIPT.md launch_dentrace.bat .gitignore pytest.ini
git commit -m "docs: rewrite README quickstart/benchmarks, add NOTICE.md, and finalize clean layout"
```

## 4. Verify Full Fresh-Clone Build & Launch, Then Rebase & Push (3rd)
```powershell
git status
cd frontend
npm install
npm run build
cd ..
git pull --rebase origin main
git push -u origin main
```
After your push, all 3 parts (`keshav -> krishnam -> hariom`) are integrated and `.\launch_dentrace.bat` + full `pytest tests/ -q` work end-to-end!
