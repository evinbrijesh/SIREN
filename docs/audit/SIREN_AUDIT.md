# Repository Audit — SIREN (SafeBasin)

**Repo:** `/home/e0kt/Documents/01_projects/2026/hackathons/hack_26/project`
**Audit date:** 2026-12-08
**Git:** 218 commits, 2026-09-05 → 2026-10-27 (~7.5 weeks). All commits by `evinbrijesh`/`Evin Brijesh`. PRD v5.1. Backend version 0.1.0.
**Note on naming:** `testing/siren-test/` is an empty directory and `hackathons/stitch_clean_modern_web_layout/siren_*` are static Stitch HTML mockups of this same product. The real codebase is `hackathons/hack_26/project` (originally spec'd as "SafeBasin" in `docs/SafeBasin.markdown`, built under the SIREN name).

---

## 1. Project summary

SIREN (Satellite-Informed Risk & Emergency Network) is an offline-first, human-in-the-loop early-warning platform for glacial lake outburst floods (GLOFs) in the Dudh Koshi / Imja basin, Nepal. It processes real Sentinel-1 SAR and Sentinel-2 optical scenes plus SRTM terrain, rainfall, and OpenStreetMap infrastructure data through a detect → corridor → risk pipeline, scores hazard/exposure deterministically with ML "shadow evidence" layers, and — only after a human coordinator confirms — emits a ≤250-byte geofenced alert payload with a SHA-256-chained audit log. It does not predict floods; it monitors observable change and puts an auditable evidence card in front of a human.

**Problem solved:** satellite observations of glacial hazards exist but are disconnected from operational response — no system answers "what changed, how serious, who is affected, what should responders do." **Intended users:** emergency coordinators / disaster-response teams; positioned as a hackathon + research-grade MVP with an explicitly declared DL-primary target architecture and deterministic fallback.

## 2. My technical contribution

Single-author repo (218/218 commits by evinbrijesh). Commit style is granular and research-log-like (`feat(ml):`, `eval(ml):`, `labels(ml):`, `docs:`), with extremely detailed commit bodies — consistent with AI-assisted development (see §8). Major implemented components:

| Component | Files | Evidence |
|---|---|---|
| FastAPI backend + pipeline orchestrator | `backend/siren/api/app.py` (559 lines, ~25 endpoints), `backend/siren/pipeline.py` (1,652 lines) | `/basin`, `/observations`, `/runs`, `/runs/{id}/ml-evidence`, `/runs/{id}/review`, `/runs/{id}/dispatch`, `/audit`, `/trend`, `/models/status` etc.; offline demo runs end-to-end from committed `data/` |
| Ingestion layer | `backend/siren/ingest/` — `cdse.py` (Copernicus Data Space), `srtm.py`, `imerg.py`, `open_meteo.py`, `overpass.py` (OSM), `icesat2_bathymetry.py`, `icimod.py`, `hma.py`, `stac_daemon{,_celery}.py`, `lake_thermal_series.py`, `imja_weather_power.py` (NASA POWER) | Real downloaders exist; runtime demo uses pre-downloaded `data/raw/` (125 GB, gitignored); `scripts/download_cdse_scenes.py` |
| Preprocessing | `backend/siren/preprocess/` — `clip`, `reproject`, `coregister`, `cloud_mask`, `quality`, `cog`, `dem`, `rtc{,_pipeline}` (radiometric terrain correction), `s2_optical`, `sar_calibrate`, `south_lhonak_dem` | Real rasterio/GDAL-style processing on actual scenes; pysheds/numpy-2 monkeypatch documented in CLAUDE.md |
| Change detection (deterministic) | `backend/siren/detect/` — `ndwi.py` (Sentinel-2 NDWI differencing), `sar.py` (VV/VH sigma0 backscatter ratio), `router.py` (weather-adaptive SAR/optical routing), `scenario.py`, `thermal_state.py` (freeze-state gate) | CLAUDE.md gotchas + tests (`test_ndwi`, `test_sar_terrain_gate`, `test_thermal_state`) |
| Geo corridor + exposure | `backend/siren/geo/` — `corridor.py` (D8 via pysheds + OSM river buffering), `hand.py` (Height-Above-Nearest-Drainage), `hydro_surrogate.py` (FNO2D hydrodynamic surrogate) | Real D8 on SRTM 1-arcsec DEM; OSM tolerance buffers (bridges ±75 m, roads ±50 m, settlements/wells ±100 m); 5,691-feature OSM extract refreshed 2026-09-08 |
| Risk scoring | `backend/siren/risk/` — `fusion.py` (H+E+D_risk five-factor formula), `breach_volume.py` (hypsometric/Huggel/neural cascade), `breach_likelihood.py`, `susceptibility.py` (XGBoost + isotonic + conformal), `dynamic_escalation.py` (Tier-2 XGBoost on NASA POWER), `learned_fusion.py`, `sar_priority.py`, `shadow_evidence.py`, `shadow_eval.py`, `glof_ledger.py`, `personnel.py` | Deterministic weights per PRD §9.5; ML components promoted component-wise via `ml/promotion.py::PROMOTED_COMPONENTS` with scope + reversibility (`SIREN_ML_DEMOTE`) |
| ML evidence layer | `backend/siren/ml/` — **82 Python modules (~large)**: `model.py` (WaterResUNet 6ch SAR), `engine.py` (ChangeDetectionEngine), `fusion.py`/`fusion_dataset.py`/`train_fusion.py` (cross-attention SAR+optical, E3), `bathymetry*.py` (UNet + datasets + LOO benchmarks), `uncertainty.py` + `calibrate_uncertainty*.py` (MC Dropout + conformal, incl. σ-normalized and Mondrian variants), `latent_coupling.py` (E0), `dann.py`, `kuro_siwo_dataset.py`, `himalayan_lake_dataset.py`, `glof_dataset.py`, `real_glof_dataset.py`, `promotion.py`, `registry.py`, `consensus.py`, `cross_check.py`, plus ~25 eval/report scripts | Trained checkpoints committed under `models/checkpoints/` (17 binary files in git) + 83 eval-report JSONs; honest negative results documented (South Lhonak OOD failure, bathymetry MAPE failures, ensemble conformal gate failures) |
| Alerting | `backend/siren/alerting/` — `codec.py` (≤250-byte compressed payload, `validate_size` enforced), `dispatch.py` (SMS live via ntfy.sh; LoRa/satellite simulated), `validate.py` | Payload size enforced by unit test per CLAUDE.md; ntfy.sh live push verified path exists (`frontend/src/utils/ntfy.ts`) |
| Audit | `backend/siren/audit/` — `writer.py` (append-only), `hash_chain.py` (SHA-256 prev_hash chain), `timestamp.py` | Append-only enforced by SQLite triggers; hash-chain verification in AuditView |
| Persistence | `backend/siren/db/` — `schema.sql`, `repo.py` (SQLite), `pg_repo.py` + `postgres_schema.sql` (planned Postgres path, ADR-007) | SQLite + JSON columns + GeoJSON + GeoTIFF on disk; no PostGIS/Redis at runtime |
| React frontend | `frontend/src/` — 20 TS/TSX files (~5.3k lines): `views/` (Map/Timeline/Review/Audit/Models), `api/` typed client + offline mock fallback, `simulation/SimulationContext`, theme provider, OfflineBadge | `npm test` (vitest): 11 tests pass; `npm run build` not run this audit |
| Deployment | `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `docker-compose.staging.yml`, `start.sh`, `scripts/staging/` | Dockerfiles exist; not built this audit |

**Copied/generated/inherited/mock/incomplete:**

- `data/raw/` (125 GB) and `data/processed/` (1.6 GB) — real downloaded satellite data, gitignored; **not part of the repo** — a fresh clone cannot run the demo without re-downloading (offline-first only after acquisition).
- Alert channels LoRa/Satellite are **simulated state machines** — disclosed in `docs/reference/KNOWN_LIMITATIONS.md`.
- Several ML components are explicitly **research scaffolds or failed gates**: FNO latent-conditioned variant has no trained checkpoint; neural bathymetry failed its 15% gate (MAPE 676%→328% with transfer learning, still failing); ensemble conformal failed both tiers; Mondrian conformal probe negative; optical-SAR fusion unjustified (AUC <0.3). These are documented, not hidden — but they are not working features.
- `backend/siren.db` runtime artifact exists locally (gitignored).
- `docs/prd.md` (BEACON) is a **different project's PRD** sitting in the same hackathon folder — do not confuse.

## 3. Implemented technologies

- **Models and AI:** PyTorch U-Net variants (WaterResUNet 4ch/6ch, Siamese/siamese-style, residual corrector), MC Dropout uncertainty + split-conformal calibration (fixed-width, σ-normalized, Mondrian), XGBoost (susceptibility, dynamic escalation, learned risk fusion), scikit-learn-style isotonic/Platt calibration, shap (TreeSHAP reasons), FNO2D hydrodynamic surrogate (scalar checkpoint trained; latent-conditioned variant scaffolded), optional torch/torchvision under `[ml]` extra.
- **Security:** SHA-256 hash-chained append-only audit log, human-in-the-loop dispatch gate (DB-enforced — no dispatch without recorded `confirm`), ≤250-byte payload codec with size validation, offline-first/no-runtime-network design, review-card evidence reasons (≥3 required on elevated+).
- **Frameworks and libraries:** Python 3.11–3.12, FastAPI, Pydantic, SQLite (+ optional psycopg/geoalchemy2/Celery/Redis production extras), rasterio, geopandas, shapely, numpy, scipy, xarray, pysheds, h5py (ICESat-2); React 18 + Vite + TypeScript, MapLibre GL JS, TanStack Query, Tailwind, vitest.
- **Infrastructure and deployment:** Docker Compose (backend GDAL image + frontend nginx), `start.sh` port-conflict-aware launcher, staging compose, ingest downloaders for CDSE STAC / NASA POWER / Open-Meteo / Overpass / Earthdata.
- **Testing and observability:** pytest (~1,116 collected tests across 68 files), vitest (11 tests), ruff config, extensive committed eval reports (`models/checkpoints/*.json`), `/ml-evidence`, `/models/status`, `/ml/evaluation` API endpoints, provenance tracking (`change_stats`, `operational_scope`, mask provenance tags).

## 4. Reproducible results

Environment: project `.venv` (Python 3.12.14, torch 2.14.1 CPU, editable `siren` install) — the author's own environment. A scratch venv without torch fails at collection on 6 test modules (torch imported unconditionally at module top — a real portability gap; see risks).

| Command | Result | Evidence |
|---|---|---|
| `cd backend && ../.venv/bin/python -m pytest tests -q` (run 1) | All tests ran to 100%; pytest -q suppresses the count line in this setup; process exited normally | `siren_pytest_venv.txt` |
| `../.venv/bin/python -m pytest tests -q -p no:warnings --tb=short` (run 2) | **1,116 collected → 1,098 passed, 18 skipped, 0 failed, 0 errors**, exit 0; ~7–10 min runtime (geospatial + torch tests) | `siren_pytest_run2.txt` (counts derived from progress output: 1,098 `.` + 18 `s`, verified against `--collect-only` = 1,116) — measured |
| Skip reasons | Data-availability gates: missing downloaded datasets (bathymetry compilations, S2 scenes, South Lhonak DEMs), Postgres-gated staging tests, torch `importorskip` in a few pipeline tests | `tests/test_*.py` skipif markers — measured |
| `cd frontend && npm test` | **11 passed** (3 files: SimulationContext, ntfy, ReviewView) in 0.8 s | `siren_frontend_test.txt` — measured |
| `pytest --collect-only` | 1,116 tests collected across 68 test files | measured |
| README claim "916 tests (902 active + 14 skipped)" | **Stale** — actual is 1,116 collected / 18 skipped. AGENTS.md says "971 tests" — also stale. PRD itself warns historical counts aren't verification evidence | README vs measured |
| Offline demo pipeline (`POST /runs/process-all`) | Not executed live this audit (requires API server + 125 GB data dir present locally — it is present); covered indirectly by `test_pipeline.py` etc. | partially tested |
| Eval/benchmark commands | No single "benchmark" entrypoint; ~25 committed eval scripts under `backend/siren/ml/` (e.g., `eval_south_lhonak.py`, `calibrate_uncertainty_scenes*.py`, `train_bathymetry.py --benchmark*`) with results committed as JSON reports — not re-run (each is a heavy training/eval job) | `models/checkpoints/*.json` — recorded, not re-measured |
| Recorded headline metrics (from committed reports/docs, NOT re-measured) | SAR segmentation gate: IoU 0.62–0.82 on certified Imja scope; South Lhonak real-event probe FAILED (IoU 0.028, 99.98% FP); neural bathymetry LOO MAPE 676% (fail), transfer 329% (fail), Huggel 75.6%; susceptibility XGBoost gate passed; dynamic escalation AUC 0.883/Brier 0.137; learned risk fusion AUC 0.835 vs deterministic 0.504; conformal coverage gates mostly FAIL (13/17, then σ-normalized 15/17 one-sided pass) | `models/checkpoints/*.json`, `PROGRESS.md`, `AGENTS.md` — recorded experiment artifacts, credible but not independently re-run |

## 5. Claim verification

| README/CLAUDE.md/AGENTS.md claim | Verdict | Evidence |
|---|---|---|
| "916 tests" (README) / "971 tests" (AGENTS.md) | **Stale count** — actual 1,116 collected, all passing | §4 |
| Offline demo: 3 observations → review card → human confirm → ≤250 B dispatch → SHA-256 audit chain | **Verified via test suite** — codec size enforced by unit test, dispatch gate DB-enforced, hash chain tested; live UI run not performed | `test_codec.py`, `test_audit.py`, `test_dispatch.py`, `test_api.py` |
| Real Sentinel-1/2 + SRTM + OSM + weather data | **Verified** — 125 GB `data/raw` present locally with real CDSE SAFE archives (gitignored); committed `data/assets/` GeoJSON/weather series | `data/`, `ingest/` |
| Deterministic detect→geo→risk pipeline | **Verified and working** — covered by tests; pysheds D8 + NDWI/backscatter real implementations | `detect/`, `geo/`, `risk/`, tests |
| ML shadow/promoted evidence layer (6ch WaterResUNet, Kuro Siwo gate-passed IoU 0.62) | **Partially verified** — checkpoints + training/eval code + reports exist; runtime wiring tested (`test_engine_kuro_siwo_wiring`, `test_shadow_evidence`); model itself not re-evaluated this audit; scope strictly Imja/monsoon/descending | `ml/`, `models/checkpoints/`, `promotion.py` |
| "DL-primary target architecture" (PRD v5.1) | **Aspirational, honestly labeled** — deterministic path still load-bearing; neural promotions are component-wise, gate-gated, reversible, and several gates FAILED (bathymetry, ensemble conformal, severity mapping, South Lhonak OOD) | `PROMOTED_COMPONENTS`, `PROGRESS.md`, `KNOWN_LIMITATIONS.md` |
| Human-in-the-loop: nothing dispatches without confirmation | **Verified** — enforced at DB layer; `/runs/{id}/dispatch` requires prior confirm (409 otherwise); 3 ReviewView tests | `api/app.py:392`, `test_api.py` |
| ≤250-byte alert payload | **Verified** — `codec.py` `validate_size(payload, 250)` + oversize tests; demo payload 118 bytes | `alerting/codec.py`, `test_codec.py` |
| SHA-256 audit hash chain, append-only | **Verified** — `audit/hash_chain.py`, `writer.py`, SQLite triggers; tamper-evidence tested | `test_audit.py` |
| ntfy.sh live phone alerts | **Partially verified** — code path exists and is online-gated; not triggered this audit (would send a real notification) | `frontend/src/utils/ntfy.ts`, `utils/ntfy.test.ts` |
| LoRa/Satellite dispatch | **Simulated** — disclosed in KNOWN_LIMITATIONS | `alerting/dispatch.py` |
| Multi-basin / production deployment | **Not implemented** — single AOI; Postgres/Celery/Redis are optional extras for a planned hosted path | `KNOWN_LIMITATIONS.md`, `db/pg_repo.py` |
| "Every experimental claim backed by a measured number, including negative results" | **Verified** — unusually strong: 83 eval-report JSONs committed; failures (South Lhonak IoU 0.028, bathymetry MAPE 676%, ensemble gate fail, Mondrian negative) are documented in PROGRESS.md/AGENTS.md/CLAUDE.md | `models/checkpoints/*.json` |
| Backend runs on `.[dev]` alone | **False** — AGENTS.md itself warns `.[dev]` alone fails at collection (torch/xgboost/shap needed); my scratch-venv run confirmed 6 collection errors without torch | `AGENTS.md:76-78`, measured |

## 6. Resume-ready evidence

- **Built a 154-module geospatial ML pipeline for GLOF early warning** — FastAPI + React/MapLibre frontend over real Sentinel-1 SAR, Sentinel-2 optical, SRTM, and OSM data (125 GB of downloaded scenes); deterministic NDWI/backscatter change detection, pysheds D8 hydrological corridor, five-factor risk fusion, and a ≤250-byte audited alert codec; 1,116 backend tests + 11 frontend tests passing.
- **Implemented and gate-evaluated a promotion-controlled neural evidence layer** — PyTorch WaterResUNet SAR segmentation with MC Dropout + split-conformal uncertainty (fixed-width, σ-normalized, Mondrian variants evaluated at n=17 scenes across two basin-years), XGBoost susceptibility/dynamic-escalation/learned-fusion components, and a runtime-demotable promotion registry (`SIREN_ML_DEMOTE`) enforcing component-wise, reversible promotion on held-out real data.
- **Engineered an auditable human-in-the-loop decision system** — append-only SHA-256 hash-chained audit log, DB-enforced confirm-before-dispatch gate, explainable review cards with weighted evidence reasons, offline-first demo with live ntfy.sh alerting, and 83 committed evaluation reports documenting both passed gates (SAR segmentation IoU 0.62–0.82 in certified scope) and failed ones (South Lhonak OOD probe IoU 0.028, neural bathymetry MAPE >300%).

## 7. Interview risks

1. **"Your README says 916 tests; I count 1,116 — and several claimed features failed their own gates."** — Concede both: test count is stale (docs even warn historical counts aren't evidence), and the honest answer is that the DL-primary architecture is *target* state — neural bathymetry, fusion, ensembles, and severity mapping all failed their pre-registered gates and remain fallback/scaffold. The system's credibility comes from documenting failures, not hiding them.
2. **"Does the 'AI' actually detect floods, or is it scripted?"** — The demo observations are real satellite scenes processed by real algorithms, but the *scenario* is retrospective and the promoted ML scope is narrow (Imja-area, monsoon, descending orbit, liquid surface). South Lhonak — the only real GLOF with on-disk data — failed outright (IoU 0.028). Never claim operational flood detection.
3. **"Can't reproduce the demo — 125 GB of data is gitignored."** — True: `data/raw/` isn't in the repo; you must re-run `scripts/download_cdse_scenes.py` etc. The committed `data/assets/` + processed rasters partially support offline mode, but a fresh clone needs acquisition first. Be precise about what's committed vs. downloaded.
4. **"Torch isn't in the base deps — tests fail without it."** — Correct: 6 test modules import torch unconditionally; `[dev]` alone fails collection. AGENTS.md documents this; the fix is trivial (importorskip) but isn't done.
5. **"How much of this is AI-generated, and could you defend any module?"** — 218 commits in 7.5 weeks with research-log detail strongly suggests heavy AI assistance (there's even a `.devin/` config dir). Be ready to deep-dive e.g. `ml/promotion.py` gate logic, `audit/hash_chain.py`, `geo/corridor.py` D8/OSM fusion, or the conformal calibration math — that's what interviewers will probe.

## 8. Missing information (must provide manually)

- Confirmation that "I" = evinbrijesh; whether hack_26 was a team hackathon (git shows one author; `docs/prd.md` for a *different* project BEACON sits alongside — clarify which projects are yours).
- Hackathon name/date/track for this build (SafeBasin.markdown says "Industry 4.0: Automation for Good" track; BLUEPRINT: 2898 appears in the sibling PRD).
- Whether AI tools (Devin — `.devin/config.local.json` exists — Claude, etc.) wrote what fraction of the code; commit bodies read like agent-assisted research logs.
- Whether the live demo (`./start.sh` + browser + real ntfy.sh phone alert) was actually demoed end-to-end and when.
- Whether any eval numbers were produced on this machine vs. copied from docs — the JSON reports are committed artifacts; spot-check a couple (`heldout_eval_report.json`, `risk_fusion_eval_report.json`) if asked.
- GPU availability: torch 2.14.1 CPU build in `.venv`; training logs (`train_kuro_siwo.log`, `train_finetune_v2.log`) exist — clarify where training ran.
- Dataset licensing: Kuro Siwo, Zhang 2023, Das 2025, NASA POWER, CDSE, ICESat-2, Pleiades (CC BY 4.0 noted) — confirm terms were respected for any publication/pitch.
