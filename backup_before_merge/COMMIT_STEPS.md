# Keshav — Git Push Steps (PUSH 1ST)

Run these commands in **PowerShell** inside a fresh workspace directory. Do **NOT** use `--author` for anyone else's commits, and use your GitHub `noreply` email.

## 1. Clone Fresh Copy & Configure Git Identity
```powershell
git clone <REPO_URL> dentrace_keshav
cd dentrace_keshav
git config user.name "<KESHAV_FULL_NAME>"
git config user.email "<ID+keshav-username@users.noreply.github.com>"
```

## 2. Remove Obsolete Legacy Files in Your Scope & Copy Hand-Off Files
```powershell
# Remove obsolete PowerShell/Streamlit backend scripts replaced in this cleanup:
$legacyFiles = @(
  "launch_dentrace.ps1"
  "requirements.lock"
  "scripts/.gitkeep"
  "scripts/benchmark_level_4_clinical.py"
  "scripts/benchmark_level_7_system.py"
  "scripts/build_release.py"
  "scripts/eval_task0b_real_data_narratives.py"
  "scripts/installer/dentrace_setup.iss"
  "scripts/run_tests.ps1"
  "scripts/setup_env.ps1"
  "scripts/start_backend.ps1"
  "scripts/start_dentrace.ps1"
  "scripts/test_failure_paths.py"
  "scripts/test_level_10_portable_acceptance.py"
  "scripts/verify_task1_acceptance.py"
  "scripts/verify_task5_pdf_paragraph.py"
)
git rm -q -f --ignore-unmatch -- $legacyFiles

# Copy C:\handoff\keshav\ contents (excluding the 3 instruction files) into repo root:
Get-ChildItem "C:\handoff\keshav" -Force |
  Where-Object { $_.Name -notin @("WHAT_THIS_DOES.md", "COMMIT_STEPS.md", "CHECKLIST.txt") } |
  ForEach-Object { Copy-Item $_.FullName -Destination "." -Recurse -Force }
```

## 3. Create 4 Logical Commits (NO `git add .` — Explicit Paths Only)

### Commit 1: Runtime dependencies, Alembic `DENTRACE_DB_URL` support, and DB migrations
```powershell
git add requirements.txt .env.example alembic.ini alembic/
git commit -m "build(backend): slim runtime to ONNX-only deps and support DENTRACE_DB_URL in Alembic"
```

### Commit 2: FastAPI core, clinical rule layer, Ollama faithfulness checker & PDF generator
```powershell
git add backend/main.py backend/config.py backend/.gitkeep backend/api/ backend/clinical/ backend/database/ backend/reporting/ backend/schemas/ backend/services/ backend/storage/ config/settings.json config/cdt_demo.json
git commit -m "feat(backend): refine clinical rule engine, ONNX study service routing, and localhost CORS"
```

### Commit 3: Desktop launcher supervisor, dependency check, and security/feedback docs
```powershell
git add scripts/launcher/ scripts/verify_dependencies.py SECURITY.md docs/FEEDBACK_LOOP.md
git commit -m "chore(launcher): update single-port SPA preflight checks and security/feedback docs"
```

### Commit 4: Decoupled backend, clinical safety, and API integration test suite
```powershell
git add tests/
git commit -m "test(backend): decouple integration tests from legacy archive and align ONNX registry tests"
```

## 4. Verify Clean Status, Rebase & Push (1st)
```powershell
git status
git pull --rebase origin main
git push -u origin main
```
Notify **Krishnam** as soon as your push succeeds so Krishnam can pull and push 2nd.
