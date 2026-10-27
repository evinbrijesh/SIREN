# SIREN — Data & Stack Reference

**Status:** Living reference · **As of:** 2026-10-27
**Companions:** [`AGENTS.md`](../AGENTS.md) (working rules) · [`docs/spec/PRD.md`](spec/PRD.md) (authoritative spec) · [`docs/spec/FUTURE_RESEARCH.md`](spec/FUTURE_RESEARCH.md) (data-blocked verdicts) · [`docs/DATA_LICENSES.md`](DATA_LICENSES.md) (redistribution terms)

**Purpose:** one page that answers "what is this built with, what data does it consume, and what did we try that failed?" Numbers here are **measured artifacts**, not design targets. When this file and a spec disagree, the spec wins; when this file and an eval JSON disagree, the JSON wins.

> **Load-bearing path today:** the deterministic baseline (NDWI, SAR backscatter ratio, D8 + OSM corridor, Huggel volume, five-factor hazard) is authoritative. Neural components are advisory-primary only inside their certified scope and are reversible (`SIREN_ML_DEMOTE`). `data/` is gitignored; sizes below are local-disk measurements, not committed artifacts.

---

## 1. Stack at a glance

| Layer | Choice | Why / constraint |
|---|---|---|
| Backend | Python 3.11–3.12, FastAPI, Uvicorn, Pydantic v2 | Routes stay thin; logic lives in `detect/ geo/ risk/ ml/` so it is testable without HTTP |
| Geospatial | rasterio, geopandas, shapely 2, pyproj, numpy 2.x, scipy, xarray | In-memory spatial joins on a small basin extract; no PostGIS in the offline demo (ADR-001) |
| Hydrology | **pysheds 0.5** (D8); whitebox as fallback | Pure Python, no binary. `np.in1d → np.isin` monkeypatch is mandatory on numpy 2.x |
| ML | torch + torchvision (`[ml]` extra); XGBoost + SHAP (`[production]` extra) | Deterministic path must run without torch (Hard Rule 8) |
| Storage | SQLite (JSON columns) + GeoJSON + GeoTIFF/COG on disk | One-command offline demo; Postgres/PostGIS/Celery/Redis only as optional production extras |
| Frontend | React 18, Vite 5, TypeScript 5.4, MapLibre GL JS 4, TanStack Query 5, Tailwind 3.4 | Map-first, typed API client, offline mock fallback |
| Frontend tests | Vitest 2 + jsdom + Testing Library | Human-gate / dispatch / simulation behaviour |
| Backend tests | pytest, 971 tests | Full suite needs `pip install -e ".[dev,ml,production]"` |
| Deployment | Docker Compose (`./start.sh`); backend `:8010`, frontend `:5175` | Two containers, no external services |
| Live alert | ntfy.sh push on a recorded human `confirm` | Only runtime network call; skipped when offline |
| Audit | Append-only SQLite triggers + SHA-256 hash chain | Tamper-evident lineage; no UPDATE/DELETE paths |
| Alert payload | ≤250-byte compressed JSON codec (actual 118 B) | Enforced by unit test (Hard Rule 4) |

**Canonical formula (deterministic, PRD §9.5):**

```text
H       = 0.30·S_trend + 0.25·A_expansion + 0.20·R_rain + 0.15·T_slope + 0.10·D_prox
E       = H · Population Vulnerability · Critical Infrastructure Weight
D_risk  = Inundated Water Points · Population Density · Temperature Index
```

ML confidence is **not** a hazard factor (`W_ML = 0.00`, ADR-010).

---

## 2. Satellites and sensors

The two core satellites are **Sentinel-1** (all-weather SAR) and **Sentinel-2** (optical). Three further satellite sources play supporting or validation roles.

| Sensor | Instrument / product | Use in SIREN | Resolution / cadence |
|---|---|---|---|
| **Sentinel-1 C-SAR** (S1A/S1D) | C-band 5.405 GHz, IW GRD, dual-pol **VV + VH**; ESA XML calibration LUT → σ⁰ → dB | Primary all-weather change detection; backscatter ratio; 6-channel neural tensor `(VV_post, VH_post, VV_pre, VH_pre, ΔVV, ΔVH)` | 10 m, 250 km swath, 12-day repeat per orbit (6-day with constellation) |
| **Sentinel-2 MSI** (S2A/S2B) | L2A surface reflectance, 13 bands | NDWI/MNDWI baseline, `SCL` cloud/snow masks, visual cross-check, gold-label generation | 10/20/60 m, ~5-day revisit; monsoon cloud is the limiter |
| **Pleiades 1A/1B** | 0.5 m pan / 2 m MS, stereo | South Lhonak 2023 pre/post **1 m DEMs** (CC BY 4.0, Zenodo 10.5281/zenodo.13124662) — the only real-event diagnostic | 1 m DEM |
| **ICESat-2** | Photon altimetry (lakebed fits) | Bathymetry **pretraining corpus only**: 1,249 supraglacial lakes, 2.2 GB on disk | Point samples |
| **GPM IMERG** | 0.1° gridded precipitation (Early/Late) | Ingest implemented, **not used operationally** (Earthdata auth + latency); superseded by ERA5/POWER | 0.1°, 30-min / 1-day |
| PlanetScope / Landsat 8 | Inside `FloodPlanet.zip` | Rejected — lowland Nepal, commercial PlanetScope | — |

**Orbit gotcha:** the ascending track (relative orbit 85/12) **misses Imja lake proper** (86.925 °E). Runtime therefore prefers the descending orbit-121 pair (2026-07-02 + 07-14) resolved by `preprocess/sar_calibrate.py::find_imja_descending_pair()`, with per-observation fallback. Descending chains for 2024 and 2025 are on disk and supply the deployment-domain evaluation set.

**Certified scope (PRD §9.7 / `backend/siren/scope.py`):** descending orbit · monsoon window Jun–Sep · liquid surface · Imja-area monitorable lakes. Out-of-scope observations are annotated (`change_stats["operational_scope"]`) and fall back to the deterministic path with a visible reason — never silently dropped.

---

## 3. Elevation and terrain

| Source | Product | Role | Caveat |
|---|---|---|---|
| **SRTM 1 arc-second** | SRTMGL1 v003, 30 m, acquired 2000-02-11; NASA Earthdata (`ingest/srtm.py`) | Operational elevation, slope, D8 flow routing, HAND | It is a **DSM**: over water it returns the flat lake surface, not the bed. `risk/breach_volume.py::auto` detects mean depth < 1.0 m and falls back to Huggel |
| **Copernicus DEM GLO-30** | 30 m DSM derived from TanDEM-X; AWS open bucket (`ml/dem_fetch.py`) | ML chip terrain channels (DEM + slope), bathymetry training terrain, HAND on chips | Also a DSM; per-basin requalification vs SRTM (ADR-005) |
| **Pleiades 1 m pre/post DEM** | South Lhonak, Sep/Oct 2023 | Real-event diagnostic: 41 m surface drop, 8.23 MCM visible emptied volume | Photogrammetric DSM; flat-water area is a lower bound |
| **RGI v7.0 glacier outlines** | G-13 / G-14 / G-15 | Glacier-vs-water gating; dist-to-glacier and 10 km glacier-context features; terrain-gated shadow mask | Includes terminus lakes, so a hard gate erases Imja — the gate excludes mapped lake vicinity |

Terrain derivatives: `slope_degrees`, `surface_normal`, RTC (radiometric terrain correction) in `preprocess/rtc.py`; ML-facing wrappers in `preprocess/dem.py`.

---

## 4. Hydrology and flood modelling — four layers

| Layer | Implementation | Status |
|---|---|---|
| **1. D8 flow corridor** | `geo/corridor.py` — fill depressions → D8 flow direction → flow accumulation on SRTM; validates that the change source drains into the expected sub-basin (Imja → Imja Khola → Dudh Koshi) | **Load-bearing deterministic** |
| **2. OSM river buffer** | `geo/corridor.py` — select OSM waterways within 500 m of the D8 path, buffer **125 m**; asset buffers bridges ±75 m, roads ±50 m, settlements/wells ±100 m (PRD §6.4) | **Load-bearing deterministic** (ADR-005) |
| **3. HAND (Height Above Nearest Drainage)** | `geo/hand.py` — D8 → channel threshold 500 cells → vertical drop to nearest drain; exposed iff `HAND ≤ stage`; policy stages 0.5 / 2.0 / 5.0 m for watch/elevated/critical | Implemented; replaces the planar-buffer physics in V3, still staged |
| **4. FNO-2D hydrodynamic surrogate** | `geo/hydro_surrogate.py` — in-torch Fourier Neural Operator, 64×64 grid, input = breach volume + valley profile, output = depth `h` + arrival time at named points (Hillary Bridge, Benkar, Jorsale). Triggered only at `P_breach ≥ 0.70` | **Shadow / PARKED.** Trained on synthetic HEC-RAS-style runs (500 runs, Q 5k–35k m³/s). Its 12.3 % MAPE is invalidated by the real-data-only rule |
| **Breach volume cascade** (feeds 1–4) | `risk/breach_volume.py` — neural bed → **Huggel `V = 0.104·A^1.421`** → hypsometric fallback | Huggel is operational; the neural path failed its gate |

**Framing:** SIREN is medium-term situational awareness and post-event triage, not a real-time breach hydraulics model. A moraine breach unfolds in minutes; Sentinel-1 repeats in 12 days. FNO arrival/depth output is never used for evacuation prioritisation until ADR-012 is superseded by a validated event study.

---

## 5. Weather and climatology

| Source | Use | Detail |
|---|---|---|
| **NASA POWER (MERRA-2)** | Tier-2 dynamic escalation features + offline runtime asset | 45-year daily series at `data/assets/imja_power_series.json`; corpus of **887 windows** (230 dated events + 657 matched negatives) |
| **Open-Meteo ERA5 Archive** | Runtime rainfall (24 h + 7 d) and temperature index | Real reanalysis, no auth, prepared JSON — no runtime network call |
| **ERA5-Land** | Thermal-state gate: `LIQUID` / `FREEZE_TRANSITION` / `FROZEN_SURFACE` | `data/assets/lake_thermal_series.json`; ~5085 m grid cell + lapse rate to 5010 m; trailing 7-day mean. Frozen ⇒ SAR change suppressed regardless of `P_breach` |
| GPM IMERG | Ingest path only | Earthdata auth; replaced by ERA5/POWER |

---

## 6. Exposure and socio-economic

- **OpenStreetMap (HOT / Geofabrik)** via `ingest/overpass.py` — **5,691 features** refreshed 2026-09-08: 51 bridges, 23 settlements, 3 wells, 1,536 road segments, 1 health facility → ~1,614 intersections per observation. ODbL: attribution + share-alike.
- **ICIMOD inventory / Hi-MAG / `glacial_lake_2022-2024`** — **31,698** verified lake polygons (67–104 °E); used for chips, labels, and watchlist screening.
- **WorldPop `npl_ppp_2020_UNadj_constrained.tif`** — present on disk but **not wired**; `pipeline.py` hardcodes 200/km² for the demo basin. Experimental malaria occurrence/seasonality rasters are also on disk and unreferenced.
- **Disease layer** — `D_risk` flags inundated wells × population density × temperature index; chlorine quota = exposed population × 2 tablets/day × 14 days. A triage priority signal, not a diagnosis.

---

## 7. Dataset inventory — what works

| Dataset | Local footprint | Role | Recorded result |
|---|---:|---|---|
| **Kuro Siwo S1 GRD** | 17 GB (subset of ~164 GB) | 6-channel WaterResUNet training | In-domain: pooled IoU **0.615**, P **0.871**, R 0.676 @ τ=0.5 over 3,081 test chips; ADR-011.1 gate passed |
| **Himalayan lake chip sets** | 10 sets, ~0.1–0.35 GB each | High-altitude adapter fine-tuning (frozen encoder) | Glacier FPs −92 % in-scene, −77 %/−70 % held out; Imja recall 41 % during Nov freeze-up |
| **Imja gold labels** | 17 in-scope scenes (12 × 2025-26 + 5 × 2024) | Deployment-domain gate + conformal calibration | mc checkpoint 14/15 operational gate pass; σ-conformal 15/17 in band → advisory interval deployed under the one-sided floor |
| **HMAGLOFDB** | 16 MB | Tier-2 escalation training; 82.6 % of events Jun–Sep | AUC **0.838**, Brier **0.143** (gate < 0.15) |
| **ICIMOD inventory** | part of `glacial_lake_2022-2024` (464 MB) | Tier-A screening → `data/assets/breach_watchlist.json` | Imja raw 0.963 / ≥99.8th pct; rank #28 in top-100 |
| **Zhang 2023 (16 lakes) + Das 2025 (4 lakes)** | 203 MB + 88 MB | Dense surveyed bathymetry, 117k depth points | Real ground truth; no method passes the 15 % gate |
| **Global bathymetry compilation** | 52 KB | Area→volume benchmark (323 entries / 267 unique lakes) | Himalaya subset Huggel **33.5 %** MAPE — best in-domain |
| **Pleiades South Lhonak DEMs** | 0.86 GB | Real-event diagnostic | Huggel 61.9 MCM vs surveyed ~65.8 MCM (−6 %); error dominated by area input, not exponent |
| **NASA POWER** | 112 KB committed series | Tier-2 features / watchlist top-N | Weather carries ~45 % of feature importance |
| **OSM extract** | in `data/assets/` | Corridor exposure | ~1,614 intersections per observation |
| **SRTM / GLO-30** | ~30 MB / 222 MB | Terrain, slope, D8, HAND, chip channels | See §3 |

### 7.1 Research/pre-training corpora (not runtime)

| Dataset | Local footprint | Use | Limitation |
|---|---:|---|---|
| **ICESat-2 supraglacial lakes** (Zenodo 10901738) | 2.2 GB, 1,249 lakes | Bathymetry pretraining only | Supraglacial ≠ moraine-dammed; never evaluation data |
| **Imja bathymetry** (Zenodo 18251249 = 2002; UT Austin 2012 sonar) | 20 KB | Spot cross-check | 2012 repository 403s non-browser clients; insufficient for training |

---

## 8. Datasets and approaches that did **not** work

| Dataset / approach | What was tried | Failure mode |
|---|---|---|
| **Kuro Siwo on the deployment domain (Imja)** | Full-scene runtime inference | Reproduces its own test metrics but is **OOD**: 61k–729k false water px, mostly glacier/snow outside the AOI; true geographic overlap with the rule mask only ~13–22 px → shadow-only, terrain-gated to 132 px |
| **Sen1Floods11** | First segmentation baseline; Siamese U-Net | Mostly flat/lowland terrain → OOD collapse on steep Himalaya. Legacy Siamese model also **leaked the label into the input** (t0 built by replacing labelled water) and used random chip splits → checkpoints disqualified |
| **S1GFloods** | Candidate high-altitude label source | 5,360 A/B/Label triplets but **no georeferencing**, undocumented RGB encoding, unknown split policy → chips cannot be located in-domain. Unusable as-is |
| **FloodPlanet (Nepal)** | Candidate label source | 9 S1 tiles + labels, all at **26.5–26.9 °N, ~100–200 m (Terai plains)** — same lowland OOD regime; PlanetScope is commercial → redistribution risk |
| **ICESat-2 corpus as target-domain data** | Direct bathymetry training | Domain mismatch (supraglacial vs moraine-dammed); pretraining only |
| **Millan / Farinotti ice-thickness consensus** | Original E2 planned training data | They are **glacier ice-thickness proxies, not lake-bed truth** → replaced by surveyed bathymetry; local dirs exist but are not the training path |
| **Neural `BathymetryUNet`** | LOO volume estimation, 20 lakes | MAPE **676 %** random-init; **328.8 %** with synthetic transfer pretraining — severe overfit at n≈19. Gate <15 % not met → Huggel stays |
| **Terrain-feature / GPR residual bathymetry** | 11 DEM/RGI features; ridge + GPR over Huggel | Ridge 74.5 % vs Huggel 75.6 % (a wash at n=20). GPR 68.0 %, but its value is a calibrated 0.93 interval, not accuracy |
| **Residual segmentation corrector** | 7-channel (6 SAR + rule-mask prior), additive logit prior | Won on held-out chips (IoU 0.327 vs 0.171) but **predicted zero water on the Imja gold pair** — temporal transfer failure; rule prior saturates negative |
| **Optical fusion (E3)** | NDWI/MNDWI lake-vs-glacier separability, 3 S2 scenes | Indices do **not** separate: glacier reads *higher* MNDWI than the frozen lake (AUC 0.18–0.29). The only clear scene is unpaired; the S1-paired scene is 72.7 % cloud → fusion training unjustified |
| **Synthetic FNO training** | 500 HEC-RAS-style shallow-water runs | 12.3 % MAPE and the South Lhonak FNO eval are **synthetic** → disqualified by the real-data-only rule. Needs 500+ GeoClaw runs on real DEMs + ≥2 real events + RTX-class GPU |
| **South Lhonak as SAR validation basin** | Promoted adapter on 2023-09-28 → 10-10 pair | Post-event IoU **0.028**, recall 3.6 %; 99.98 % of predicted pixels are FP. Lake backscatter is brighter than Imja water; post-event surface had icebergs/debris; SRTM slope gate inoperative → **scope is Imja-area only** |
| **Tier-2 on South Lhonak** | Honest hindcast | p = 0.574 → no warning — *physically correct*: the trigger was a glacier-flank landslide, not weather. A scope boundary, not a model defect |
| **Learned severity mapping** | Substitute calibrated `p_fused` for `H` | Pooled recall **0.26 @ 10 % FAR** vs the 0.50 bar; ranks well but lacks top-confidence mass. Deterministic severity stays |
| **Deep-ensemble conformal** | Scene-level coverage at n=17 | Under-covers (desc10 0.822, desc5 0.848) → fails even the one-sided floor; dropout MC σ is the only floor-passing source |
| **Mondrian / scene-conditional conformal** | 8 pre-specified variants (4 scene stats × K∈{2,3}) | None passes; best 16/17 but min coverage 0.822 < 0.85. `2024_desc4` over-covers under every variant while its marginals match an in-band scene → not separable at scene level |
| **Weak-label domain adaptation** | SCL + lake-mask pseudo-labels on 49 chips | Halved glacier FPs (115k→44k) but change-mask metrics degraded; single-scene adaptation insufficient |
| **Legacy ML stack** (Siamese U-Net, "SegFormer" crop classifier, ConvLSTM) | Pre-audit `ml/` models | Train/inference mismatch, threshold-generated labels, no held-out eval, synthetic mask progressions → archived under `data/archived_disqualified/` |
| **Legacy XGBoost susceptibility v1/v2** | Original risk model | Loader generated label-dependent features and treated sampled inventory lakes as verified negatives → disqualified; rebuilt with measured features + spatial blocks (AUC 0.792 vs contaminated 0.995) |
| **Shisper lake archive** | On disk | Unknown provenance → not used |

### 8.1 Engineering defects found and fixed (data-quality evidence)

| Defect | Effect | Fix |
|---|---|---|
| `detect/sar.py::dem_slope` divided by metres-per-degree | ~1e5× too small; every slope gate silently inert | Per-pixel gradient normalised correctly |
| `detect/ndwi.py::read_s2_band` returned the full-tile profile for a windowed read | `baseline_water_mask.tif` stamped ~65 km west (Rolwaling) | Return `window_transform(win)`; mask regenerated over the AOI |
| `ml/south_lhonak_lake_eval.py::LAKE_BOX_UTM45N` ~5 km east of the lake | Measured a different flat feature; misleading Huggel comparison | Corrected box; S2-mask area 1.496 km² → Huggel 61.9 MCM vs 65.8 (−6 %) |
| Two 2026 gold labels clipped the lake's east lobe | Apparent model FPs on `unfrozen_desc*` | Labels regenerated with the standard inventory + buffer method; both pass |
| `ChangeDetectionEngine` ignored `PROMOTED_COMPONENTS` | Runtime Δp came from the Kuro Siwo base while the record claimed the adapter | `_candidate_paths` resolves through the registry |

---

## 9. Model promotion status (what this data bought)

| Component | Gate evidence | Status |
|---|---|---|
| `sar_segmentation_expansion` | mc checkpoint IoU 0.82/0.80/0.64, glacier FP 0 %; operational gate 14/15 in-scope pairs | **Operational-primary inside certified scope** (descending, monsoon, liquid, Imja vicinity) |
| `susceptibility` | Spatial-block AUC 0.792 ± 0.095; isotonic-conformal q = 0.82; Imja 0.963 / ≥99.8th pct | Advisory-primary |
| `dynamic_escalation` | AUC 0.838, Brier 0.143; Platt calibration on 887 windows | Advisory-primary |
| `learned_risk_fusion` | AUC 0.835 / Brier 0.142 vs deterministic 0.504/0.187 on identical folds | Advisory-primary; statistically identical to Tier-2 alone — value is the unified contract, not marginal accuracy |
| Uncertainty interval | σ-normalized conformal: q*_σ = 2.753; 15/17 in band; `gate_passed_one_sided=true`, symmetric `gate_passed=false` | Advisory, fail-closed: no interval emitted unless the one-sided floor holds |
| Severity mapping | Recall 0.26 @ 10 % FAR | **Rejected** — deterministic `classify_severity` stays |
| Neural bathymetry / latent FNO / multimodal fusion / learned severity | Gate not passable on available data | **Closed/parked** — see `FUTURE_RESEARCH.md` |

**Composed breach likelihood (v2.0):** odds-update of static susceptibility by dynamic escalation. Hindcast AUC **0.814** vs B-only 0.805 / A-only 0.778; Brier 0.154 vs 0.147 — the claim is **ranking, not calibrated probability**. Operating point 0.7899 (95th pct of negative OOF) → recall 0.335 @ FAR 0.050 full corpus, 0.073 @ 0.028 post-2015 (era sensitivity flagged).

---

## 10. License posture

| Verified (can ship with attribution) | Flagged before public release |
|---|---|
| Pleiades DEMs (CC BY 4.0), bathymetry sets (CC BY 4.0), Copernicus GLO-30 (Copernicus licence), HMAGLOFDB (CC BY 4.0), Kuro Siwo annotations (CC BY), S1GFloods (CC BY 4.0), Sentinel-1/2 (free & open), SRTM (public domain) | RGI v7 zips (terms check), `glacial_lake_2022-2024` (no provenance file), Hi-MAG (terms unrecorded), `FloodPlanet` (PlanetScope commercial), `Shisper_Glacier_lake_data` (unknown), OSM-derived `.gpkg` (ODbL share-alike), checkpoints trained on Kuro Siwo (annotation attribution required) |

Full audit: [`docs/DATA_LICENSES.md`](DATA_LICENSES.md). Nothing under `data/` is committed.

---

## 11. Known data gaps and unblocking conditions

| Gap | Consequence | Unblocks with |
|---|---|---|
| No labelled high-altitude SAR corpus | Segmentation cannot leave the Imja certified scope; South Lhonak OOD at IoU 0.028 | ≥2 independent labelled Imja-region pairs beyond current scenes, or a high-altitude SAR flood dataset |
| Only 20 densely surveyed lakes | Neural bathymetry stuck at 328 % MAPE vs Huggel 33.5 % in-domain | More soundings/sonar; ICESat-2 lakebed fits; stereo-photogrammetry depths |
| No real hydrodynamic simulation corpus | FNO parked; arrival/depth not usable for evacuation | 500+ GeoClaw (or equivalent) runs on real basin DEMs + ≥2 real events with independent timing/depth + GPU |
| Cloud-free paired S1+S2 acquisition | Optical fusion parked; NDWI/MNDWI AUC 0.18–0.29 lake-vs-glacier | Clear SCL ≥70 % scene paired with S1 + a non-index discriminator (SCL/NDSI/SWIR texture) reaching AUC ≥0.75 |
| 61–250 labelled px per conformal scene | Symmetric ±5 % coverage gate is knife-edge | More in-scope gold scenes; the residual failure direction is benign over-coverage |
| One basin, one region | Multi-lake monitoring unsupported; SRTM slope gate inoperative outside Dudh Koshi | Region-wide DEM coverage + multi-lake training data |

---

## 12. Where each number lives

| Concern | Source of truth |
|---|---|
| Product scope, gates, formulas, data contracts | `docs/spec/PRD.md` |
| Build history, phase status | `docs/spec/BUILD_ROADMAP.md` |
| Component promotion record | `backend/siren/ml/promotion.py::PROMOTED_COMPONENTS` |
| DL ladder verdicts / blockers | `docs/spec/FUTURE_RESEARCH.md` |
| Segmentation + conformal evals | `models/checkpoints/imja_operational_gate_eval.json`, `imja_scene_conformal_{sigma_,}eval.json`, `imja_scene_conformal_mondrian_eval.json` |
| Breach-likelihood hindcast | `models/checkpoints/breach_likelihood_hindcast.json` |
| Susceptibility / escalation / fusion | `models/checkpoints/pdgl_external_validation.json`, `dynamic_escalation_eval_report.json`, `risk_fusion_eval_report.json`, `severity_mapping_eval_report.json` |
| Bathymetry benchmark | `models/checkpoints/bathymetry_*.json` |
| South Lhonak probes | `models/checkpoints/south_lhonak_{lake,sar}_eval.json` |
| Licenses | `docs/DATA_LICENSES.md` |

**Update protocol:** any change to a dataset, sensor, DEM, model gate, or stack dependency must update this file in the same change-set. Add the measured number and its artifact path — never a design target.

---

*Derived from `AGENTS.md`, `docs/spec/PRD.md` v6.0, `docs/spec/FUTURE_RESEARCH.md`, `docs/DATA_LICENSES.md`, module docstrings, and committed eval JSONs as of 2026-10-27.*
