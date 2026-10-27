"""FastAPI application for SIREN.

Routes are thin and delegate to the SQLite repository (siren.db.repo) and
the pipeline orchestrator (siren.pipeline). Implements the endpoints
defined in docs/spec/API_CONTRACT.md exactly — field names/types are not renamed.

POST /runs triggers the full pipeline (quality→route→detect→corridor→risk→DB)
synchronously and returns the completed run with scores and exposures.

Boot with:  uvicorn siren.api:app --port 8000
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles


def _project_root() -> Path:
    """Resolve the project root directory.

    In Docker, SIREN_PROJECT_ROOT is set to /app. In dev, we walk up from
    this file (backend/siren/api/app.py → project root = parents[4]).
    """
    env = os.environ.get("SIREN_PROJECT_ROOT")
    if env:
        p = Path(env)
        if p.exists():
            return p
    # Dev: backend/siren/api/app.py → parents[4] = project root
    # Docker: /app/siren/api/__init__.py → parents[2] = /app
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data" / "processed").is_dir() or (parent / "backend").is_dir():
            return parent
    return here.parents[4] if len(here.parents) > 4 else here.parent

from siren.api import models
from siren.db.repo import HumanGateError, NotFoundError, Repository, default_db_path


def create_app(db_path: str | Path | None = None) -> FastAPI:
    repo = Repository(str(db_path) if db_path is not None else default_db_path())
    app = FastAPI(title="SIREN API", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://localhost:5175"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.repo = repo

    # Map HTTPException to the API_CONTRACT error shape: {"error", "detail"}.
    @app.exception_handler(HTTPException)
    async def _http_exc_handler(_: Any, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "error" in exc.detail:
            return JSONResponse(
                status_code=exc.status_code,
                content={"error": exc.detail["error"], "detail": exc.detail.get("detail", "")},
            )
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": "error", "detail": str(exc.detail)},
        )

    # GET /basin
    @app.get("/basin", response_model=models.BasinConfig)
    def get_basin() -> Any:
        basin = repo.get_basin()
        if basin is None:
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": "no basin configured"},
            )
        # Attach basemap if it exists on disk
        basemap_json = _project_root() / "data" / "processed" / "basemap_bounds.json"
        if basemap_json.exists():
            try:
                bounds_data = json.loads(basemap_json.read_text())
                basin["basemap_uri"] = bounds_data.get("uri")
                basin["basemap_bounds"] = bounds_data.get("bounds")
            except Exception:
                pass
        return basin

    @app.get("/data/map-assets/dem-hillshade.png")
    def get_dem_hillshade() -> Response:
        from siren.api.map_assets import hillshade_png
        return Response(hillshade_png(str(_project_root())), media_type="image/png")

    @app.get("/data/map-assets/sar-backscatter.png")
    def get_sar_backscatter() -> Response:
        from siren.api.map_assets import sar_backscatter_png
        return Response(sar_backscatter_png(str(_project_root())), media_type="image/png")

    @app.get("/data/map-assets/{observation_id}/baseline-optical.png")
    def get_baseline_optical_crop(observation_id: str) -> Response:
        if observation_id not in {"obs-001", "obs-002", "obs-003"}:
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"observation {observation_id} not found"},
            )
        from siren.api.map_assets import baseline_optical_crop_png
        return Response(
            baseline_optical_crop_png(str(_project_root()), observation_id),
            media_type="image/png",
        )

    # GET /system/ml-status — DL-primary readiness dashboard (PRD §9.8, §15)
    @app.get("/system/ml-status", response_model=models.MlReadinessResponse)
    def get_ml_status() -> Any:
        from siren.ml.promotion import get_ml_readiness_report

        report = get_ml_readiness_report()
        summary = report.pop("_summary")
        return {"components": report, "summary": summary}

    # GET /breach-likelihood/{lake_id} — SIREN v2.0 spec §6.
    # Read-only view over the committed watchlist artifact; no dispatch
    # path changes. 404 = lake unknown to the screen; 200 with
    # breach_likelihood=null + missing_inputs = known but degraded
    # (never a fabricated number).
    @app.get(
        "/breach-likelihood/{lake_id}",
        response_model=models.BreachLikelihoodRecord,
    )
    def get_breach_likelihood(lake_id: str) -> Any:
        watchlist_path = _project_root() / "data" / "assets" / (
            "breach_watchlist.json"
        )
        if not watchlist_path.exists():
            raise HTTPException(
                status_code=404,
                detail={
                    "error": "not_found",
                    "detail": (
                        "breach watchlist not generated yet — run "
                        "python -m siren.ml.screen_inventory"
                    ),
                },
            )
        artifact = json.loads(watchlist_path.read_text())
        for rec in artifact.get("records", []):
            if rec.get("lake_id") == lake_id:
                return rec
        raise HTTPException(
            status_code=404,
            detail={
                "error": "not_found",
                "detail": (
                    f"lake {lake_id} is not in the screened watchlist "
                    f"(top {len(artifact.get('records', []))} lakes as of "
                    f"{artifact.get('as_of', 'unknown')})"
                ),
            },
        )

    # GET /observations
    @app.get("/observations", response_model=models.ObservationList)
    def list_observations() -> Any:
        return {"observations": repo.list_observations()}

    # GET /observations/{observation_id}
    @app.get("/observations/{observation_id}", response_model=models.Observation)
    def get_observation(observation_id: str) -> Any:
        obs = repo.get_observation(observation_id)
        if obs is None:
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"observation {observation_id} not found"},
            )
        return obs

    # POST /runs — triggers the full pipeline synchronously
    @app.post(
        "/runs",
        response_model=models.RunCreateResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def create_run(body: models.RunCreateRequest) -> Any:
        if repo.get_observation(body.observation_id) is None:
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"observation {body.observation_id} not found"},
            )
        # Run the full pipeline (quality→route→detect→corridor→risk→DB)
        from siren.pipeline import run_pipeline
        try:
            run = run_pipeline(body.observation_id, repo)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"error": "pipeline_error", "detail": str(exc)},
            )
        # started_at is set by the pipeline from the initial create_run
        started_at = run.get("started_at") if run else ""
        return {
            "run_id": run["run_id"],
            "observation_id": body.observation_id,
            "status": "processed",
            "started_at": started_at,
        }

    # GET /runs
    @app.get("/runs", response_model=models.RunList)
    def list_runs() -> Any:
        return {"runs": repo.list_runs()}

    @app.get("/runs/{run_id}", response_model=models.Run)
    def get_run(run_id: str) -> Any:
        run = repo.get_run(run_id)
        if run is None:
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"run {run_id} not found"},
            )
        return run

    # GET /runs/{run_id}/exposures
    @app.get("/runs/{run_id}/exposures", response_model=models.ExposureList)
    def list_exposures(run_id: str) -> Any:
        if not repo.run_exists(run_id):
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"run {run_id} not found"},
            )
        return {"exposures": repo.list_exposures(run_id)}

    # GET /runs/{run_id}/sar-priority — Search & Rescue priority ranking (PRD §15)
    @app.get("/runs/{run_id}/sar-priority", response_model=models.SarPriorityList)
    def get_sar_priority(run_id: str) -> Any:
        if not repo.run_exists(run_id):
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"run {run_id} not found"},
            )
        from siren.risk.sar_priority import compute_sar_priority
        exposures = repo.list_exposures(run_id)
        return compute_sar_priority(exposures)

    # GET /runs/{run_id}/personnel-registry — Personnel accountability (Track 7 Area i)
    # Returns per-settlement headcounts, severed routes, responder units,
    # and a plain-text muster manifest for offline export.
    @app.get("/runs/{run_id}/personnel-registry")
    def get_personnel_registry(run_id: str) -> Any:
        if not repo.run_exists(run_id):
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"run {run_id} not found"},
            )
        from siren.risk.personnel import compute_personnel_registry
        exposures = repo.list_exposures(run_id)
        return compute_personnel_registry(exposures, run_id)

    # GET /runs/{run_id}/ml-evidence — ML change detection evidence layer (ADR-002)
    @app.get("/runs/{run_id}/ml-evidence")
    def get_ml_evidence(run_id: str) -> Any:
        if not repo.run_exists(run_id):
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"run {run_id} not found"},
            )
        run = repo.get_run(run_id)
        if run is None or run.get("change_stats_json") is None:
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"no change stats for run {run_id}"},
            )
        stats = run["change_stats_json"]
        obs_id = run["observation_id"]
        mask_uri = f"/data/processed/{obs_id}_expansion_mask.png"
        heatmap_uri = stats.get("heatmap_uri", f"/data/processed/{obs_id}_change_heatmap.png")
        baseline_uri = "/data/processed/baseline_water_mask.png"
        preview_baseline_uri = f"/data/map-assets/{obs_id}/baseline-optical.png"
        preview_after_uri = heatmap_uri
        return {
            "run_id": run_id,
            "observation_id": obs_id,
            "ml_source": stats.get("ml_source", "deterministic-fallback"),
            "ml_confidence_mean": stats.get("ml_confidence_mean", 0.0),
            "ml_consensus_pixels": stats.get("ml_consensus_pixels", 0),
            "heatmap_uri": heatmap_uri,
            "heatmap_bounds": _image_bounds(heatmap_uri),
            "mask_uri": mask_uri,
            "mask_bounds": _image_bounds(mask_uri),
            "baseline_mask_uri": baseline_uri,
            "baseline_mask_bounds": _image_bounds(baseline_uri),
            "preview_baseline_uri": preview_baseline_uri,
            "preview_after_uri": preview_after_uri,
            "ml_shadow_mask_uri": stats.get("ml_shadow_mask_uri"),
            # State-vs-change split (shadow evidence): persistent water
            # extent at t1 stays visible even when expansion is ~zero;
            # drainage shows receded water. Bounds come from the GCP
            # geolocation grid corners (the SAR cache has no affine).
            "ml_water_extent_uri": stats.get("ml_water_extent_uri"),
            "ml_water_extent_bounds": stats.get("ml_sar_grid_bounds"),
            "ml_drainage_uri": stats.get("ml_drainage_uri"),
            "ml_drainage_bounds": stats.get("ml_sar_grid_bounds"),
            "ml_water_extent_px": stats.get("ml_water_extent_px"),
            "ml_water_extent_km2": stats.get("ml_water_extent_km2"),
            "ml_expansion_km2": stats.get("ml_expansion_km2"),
            "ml_drainage_px": stats.get("ml_drainage_px"),
            "ml_drainage_km2": stats.get("ml_drainage_km2"),
            "model_available": stats.get("ml_source", "deterministic-fallback") not in ("deterministic-fallback", "deterministic_fallback"),
            "change_polygon": stats.get("change_polygon"),
            # Provenance + uncertainty (ADR-013 §9.7.4 — informational only
            # until the conformal gate passes)
            "model_architecture": stats.get("model_architecture"),
            "model_checkpoint": stats.get("model_checkpoint"),
            "model_in_channels": stats.get("model_in_channels"),
            "model_contract": stats.get("model_contract"),
            "sar_pair": stats.get("sar_pair"),
            "uncertainty_method": stats.get("uncertainty_method"),
            "uncertainty_mean_variance": stats.get("uncertainty_mean_variance"),
            "uncertainty_max_std": stats.get("uncertainty_max_std"),
            "uncertainty_map_uri": stats.get("uncertainty_map_uri"),
            "uncertainty_map_bounds": _image_bounds(stats.get("uncertainty_map_uri") or ""),
            "uncertainty_conformal_quantile": stats.get("uncertainty_conformal_quantile"),
            "uncertainty_conformal_gate_passed": stats.get(
                "uncertainty_conformal_gate_passed", False
            ),
            "uncertainty_conformal_gate_passed_one_sided": stats.get(
                "uncertainty_conformal_gate_passed_one_sided", False
            ),
            "uncertainty_conformal_score_normalization": stats.get(
                "uncertainty_conformal_score_normalization"
            ),
            "uncertainty_conformal_quantile_sigma": stats.get(
                "uncertainty_conformal_quantile_sigma"
            ),
            # Level 2.4 — conformal interval on the neural expansion
            # measurement + the scene-level "uncertain expansion" flag.
            "expansion_pct_ci90": stats.get("expansion_pct_ci90"),
            "expansion_trend_uncertain": stats.get(
                "expansion_trend_uncertain", False
            ),
            # Terrain/evidence-quality gate on the shadow mask (ADR-010 —
            # shapes displayed evidence only, never the score)
            "ml_shadow_px_raw": stats.get("ml_shadow_px_raw"),
            "ml_shadow_px_gated": stats.get("ml_shadow_px_gated"),
            "ml_shadow_px_outside_aoi": stats.get("ml_shadow_px_outside_aoi"),
            "ml_shadow_px_steep": stats.get("ml_shadow_px_steep"),
            "ml_shadow_px_glacier": stats.get("ml_shadow_px_glacier"),
            "ml_terrain_gate": stats.get("ml_terrain_gate"),
            "ml_rule_overlap_px": stats.get("ml_rule_overlap_px"),
            "ml_rule_overlap_pct": stats.get("ml_rule_overlap_pct"),
            # Tier-2 dynamic escalation (promoted advisory per
            # ml/promotion.py; is_shadow=False when promoted)
            "dynamic_escalation": (
                stats.get("shadow_evidence", {}).get("dynamic_escalation")
                if isinstance(stats.get("shadow_evidence"), dict) else None
            ),
            # Breach susceptibility prior (promoted advisory — the static
            # "which lake" score feeding the escalation prior + FNO gate)
            "susceptibility": (
                stats.get("shadow_evidence", {}).get("susceptibility")
                if isinstance(stats.get("shadow_evidence"), dict) else None
            ),
        }

    # POST /runs/{run_id}/review
    @app.post("/runs/{run_id}/review", response_model=models.ReviewResponse)
    def create_review(run_id: str, body: models.ReviewRequest) -> Any:
        if not repo.run_exists(run_id):
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"run {run_id} not found"},
            )
        if body.decision not in ("confirm", "reject", "postpone"):
            raise HTTPException(
                status_code=422,
                detail={"error": "invalid", "detail": "decision must be confirm|reject|postpone"},
            )
        try:
            return repo.create_review(run_id, body.reviewer, body.decision, body.note)
        except NotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": str(exc)},
            )

    # POST /runs/{run_id}/dispatch  (human gate: 409 without a confirm review)
    @app.post("/runs/{run_id}/dispatch", response_model=models.DispatchResponse)
    def create_dispatch(run_id: str, body: models.DispatchRequest) -> Any:
        if not repo.run_exists(run_id):
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": f"run {run_id} not found"},
            )
        try:
            result = repo.create_dispatch(run_id, body.channel, body.recipient_group)
        except HumanGateError as exc:
            raise HTTPException(
                status_code=409,
                detail={"error": "human_gate", "detail": str(exc)},
            )

        # Shadow evidence: dual-path hardware dispatch + RFC 3161 anchoring
        # (V3 §4.4, §4.5 — shadow-only, does not modify the canonical dispatch)
        try:
            from siren.risk.shadow_evidence import shadow_dispatch, shadow_anchor_audit_chain
            from siren.audit.hash_chain import event_hash, GENESIS_HASH

            # Shadow dispatch: simulate dual-path hardware dispatch
            shadow_receipt = shadow_dispatch(
                dispatch_id=result["dispatch_id"],
                payload=result["payload"],
                recipient_group=body.recipient_group,
            )

            # Shadow anchor: anchor the latest audit entry to a timestamp authority
            # (uses the dispatch event hash as the chain root)
            chain_root = event_hash(
                GENESIS_HASH, result.get("sent_at", ""), result["dispatch_id"]
            )
            shadow_anchor = shadow_anchor_audit_chain(chain_root)

            # Attach shadow evidence to the result (not persisted in the canonical
            # dispatch record — shadow-only metadata for the review card)
            result["shadow_dispatch"] = shadow_receipt
            result["shadow_anchor"] = shadow_anchor
        except Exception as exc:
            # Shadow evidence is best-effort — never block a dispatch
            pass

        return result

    # GET /audit?alert_id={alert_id}&run_id={run_id}
    # Either parameter is optional; both are AND-ed when provided.
    @app.get("/audit", response_model=models.AuditList)
    def list_audit(alert_id: str | None = None, run_id: str | None = None) -> Any:
        return {"entries": repo.list_audit(alert_id=alert_id, run_id=run_id)}

    # POST /runs/process-all — run the full demo simulation (all observations)
    @app.post("/runs/process-all")
    def process_all() -> Any:
        from siren.pipeline import run_all_observations
        try:
            runs = run_all_observations(repo)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"error": "pipeline_error", "detail": str(exc)},
            )
        return {"runs": runs, "count": len(runs)}

    # GET /trend — ConvLSTM temporal trend classification (Stage 4, PRD §9.3)
    # Classifies the temporal trend across all demo observations using the
    # trained ConvLSTM. Falls back to deterministic thresholds when unavailable.
    @app.get("/trend")
    def get_temporal_trend(observation_ids: str | None = None) -> Any:
        from siren.pipeline import classify_temporal_trend
        obs_list = observation_ids.split(",") if observation_ids else None
        return classify_temporal_trend(observation_ids=obs_list, repo=repo)

    # GET /models/status — report all ML models' status and metadata
    @app.get("/models/status")
    def get_model_status() -> Any:
        from siren.ml.registry import get_model_status
        return {"models": get_model_status()}

    # GET /ml/evaluation — dual-split evaluation report (ADR-010 transparency)
    # Serves the honest official vs event-holdout metrics so the dashboard
    # can show why the WaterUNet is locked in shadow mode.
    @app.get("/ml/evaluation")
    def get_ml_evaluation() -> Any:
        import json
        from pathlib import Path
        eval_path = _project_root() / "data" / "processed" / "water_unet_eval_report.json"
        if not eval_path.exists():
            raise HTTPException(
                status_code=404,
                detail={"error": "not_found", "detail": "evaluation report not found"},
            )
        with open(eval_path) as f:
            report = json.load(f)
        # Return a compact summary for the UI
        official = report.get("official", {})
        event = report.get("event_holdout", {})
        return {
            "official": {
                "strategy": "official",
                "test_iou": official.get("test_metrics", {}).get("iou", 0.0),
                "test_precision": official.get("test_metrics", {}).get("precision", 0.0),
                "test_recall": official.get("test_metrics", {}).get("recall", 0.0),
                "test_f1": official.get("test_metrics", {}).get("f1", 0.0),
                "n_test": official.get("n_test", 0),
                "best_val_iou": official.get("best_val_iou", 0.0),
                "best_epoch": official.get("best_epoch", 0),
                "leakage_note": "All 10 flood events appear in train, val, and test — chip-level split only",
            },
            "event_holdout": {
                "strategy": "event_holdout",
                "test_iou": event.get("test_metrics", {}).get("iou", 0.0),
                "test_precision": event.get("test_metrics", {}).get("precision", 0.0),
                "test_recall": event.get("test_metrics", {}).get("recall", 0.0),
                "test_f1": event.get("test_metrics", {}).get("f1", 0.0),
                "n_test": event.get("n_test", 0),
                "best_val_iou": event.get("best_val_iou", 0.0),
                "best_epoch": event.get("best_epoch", 0),
                "train_events": event.get("train_events", []),
                "val_events": event.get("val_events", []),
                "test_events": event.get("test_events", []),
                "leakage_note": "Zero event overlap between train, val, and test — honest generalization measure",
            },
            "deployment_gate": "event_holdout",
            "shadow_mode_reason": "Event-holdout IoU 0.24 is below the 0.65 load-bearing gate. ML is shadow evidence only.",
        }

    # Mount data/processed/ as static files so the frontend can fetch rasters
    data_processed = _project_root() / "data" / "processed"
    if data_processed.exists():
        app.mount("/data/processed", StaticFiles(directory=str(data_processed)), name="processed")

    return app


def _image_bounds(uri: str) -> list[list[float]] | None:
    """Return [[top-left], [top-right], [bottom-right], [bottom-left]] in [lon,lat].

    MapLibre image sources need the four corners in this order. The .png may not
    be georeferenced, so we look for the matching .tif and read its bounds, then
    convert to EPSG:4326 if necessary. For heatmaps (no matching .tif), fall back
    to the obs-NNN_expansion_mask.tif which shares the same extent.
    """
    try:
        import rasterio
        from rasterio.warp import transform_bounds
    except Exception:
        return None

    png = _project_root() / uri.lstrip("/")
    tif = png.with_suffix(".tif")
    # Heatmap PNGs don't have a matching TIF; use the expansion_mask TIF instead
    if not tif.exists() and "change_heatmap" in png.name:
        tif = png.parent / png.name.replace("change_heatmap", "expansion_mask").replace(".png", ".tif")
    if not tif.exists():
        return None
    try:
        with rasterio.open(tif) as src:
            left, bottom, right, top = transform_bounds(
                src.crs, "EPSG:4326", *src.bounds
            )
        return [[left, top], [right, top], [right, bottom], [left, bottom]]
    except Exception:
        return None


# Module-level app so `uvicorn siren.api:app` boots.
app = create_app()
