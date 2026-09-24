"""High-altitude decoder fine-tune — Himalayan lake chips (Phase 2).

Trains the bottleneck + decoder of the gate-passed 6-ch Kuro Siwo
WaterResUNet on the lake-inventory chip set built by
``ml/himalayan_lake_dataset.py`` while the encoder stays frozen — the
encoder's low-level SAR features (speckle, edges, backscatter texture)
are transferable; the failure is in the high-level decision boundary
that maps them to "water" on glacier terrain.

Honesty notes (same caveats as the weak-label experiment, extended):
  * Labels are WEAK positives — median-outlined 2022–2024 inventory
    polygons, not per-pixel scene-date water. Lake shorelines can be off
    by a pixel or two at ~90 m pitch.
  * A single scene pair (2026-07-02 / 2026-07-14, monsoon season) means
    the adapted model is tuned to liquid-water summer lakes; frozen
    winter lakes are out of scope until winter granules are acquired.
  * Full-scene metrics are reported before/after via the same
    terrain-gated evaluation as the pipeline — the honest signal is the
    glacier/steep false-positive rate, not polygon-overlap (which is
    partly circular since labels derive from the same inventory).

Stays shadow-only: the output checkpoint is NOT wired into the runtime —
promotion requires the ADR-013 gate on held-out real data.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
CHIPS_DIR = _REPO_ROOT / "data" / "datasets" / "himalayan_lake_chips"
CKPT = (
    _REPO_ROOT
    / "models"
    / "checkpoints"
    / "water_resunet_kuro_siwo_full"
    / "water_resunet_6ch_kuro_siwo_v1.pt"
)
OUT_CKPT = (
    _REPO_ROOT
    / "models"
    / "checkpoints"
    / "water_resunet_6ch_himalayan_adapter.pt"
)
REPORT_OUT = _REPO_ROOT / "models" / "checkpoints" / "lake_adapter_report.json"


def _spatial_split(chips_meta: list[dict], val_frac: float = 0.2) -> np.ndarray:
    """Block-split chips into train/val by grid row (north–south separation).

    Sorts lake chips by SAR-grid row, then assigns contiguous ~equal
    latitude bands alternately — neighbouring lakes never leak across
    the split (unlike a random chip shuffle).
    """
    lake_idx = [i for i, m in enumerate(chips_meta) if m["kind"] == "lake"]
    rows = np.array([chips_meta[i]["row"] for i in lake_idx])
    order = np.argsort(rows)
    val = np.zeros(len(chips_meta), dtype=bool)
    n_bands = 5
    band_size = max(len(order) // n_bands, 1)
    # every 5th band (1-indexed band 4) goes to val
    for rank, pos in enumerate(order):
        band = rank // band_size
        if band == n_bands - 1 or (band % 5 == 4):
            val[lake_idx[pos]] = True
    # background chips always train
    return val


# Lake-area bins (km²) for stratified training — the held-out eval showed
# the adapter favours large Imja-like lakes over micro-tarns (inventory
# recall 27.8% → 16.3%). Bin edges follow the proposal: micro tarns
# <0.05, medium proglacial 0.05–0.5, large moraine-dammed >0.5.
AREA_BINS_KM2 = (0.05, 0.5)
AREA_BIN_NAMES = ("micro", "medium", "large")


def _area_bins(manifest: list[dict]) -> np.ndarray:
    """Map each chip to its area bin index (background chips -> medium)."""
    out = np.ones(len(manifest), dtype=np.int64)
    for i, m in enumerate(manifest):
        if m["kind"] != "lake":
            continue
        a = float(m.get("lake_area_km2") or 0.0)
        out[i] = 0 if a < AREA_BINS_KM2[0] else (1 if a < AREA_BINS_KM2[1] else 2)
    return out


def _stratified_epoch_indices(
    bins: np.ndarray, train_idx: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Balanced index list: each area bin contributes max-bin-count
    samples (with replacement for smaller bins)."""
    parts = []
    counts = []
    for b in range(len(AREA_BIN_NAMES)):
        sel = train_idx[bins[train_idx] == b]
        counts.append(len(sel))
        parts.append(sel)
    target = max(counts)
    idx = np.concatenate([
        rng.choice(p, size=target, replace=True) if len(p) else p
        for p in parts
    ])
    rng.shuffle(idx)
    return idx


def run_finetune(
    chips_dir: Path | str = CHIPS_DIR,
    epochs: int = 15,
    lr: float = 5e-5,
    batch_size: int = 8,
    threshold: float = 0.30,
    pos_weight_cap: float = 15.0,
    seed: int = 42,
    evaluate: bool = True,
    stratified: bool = False,
    loss_weight: str | None = None,
    boundary_alpha: float = 0.0,
    boundary_band: int = 2,
    dropout: float = 0.0,
    bag: bool = False,
    out_ckpt: Path | str = OUT_CKPT,
    report_out: Path | str = REPORT_OUT,
) -> dict:
    import torch

    from siren.ml.engine import _detect_architecture
    from siren.ml.losses import bce_loss, dice_loss
    from siren.ml.metrics import metrics_from_counts, water_confusion_counts
    from siren.ml.model import WaterResUNet

    torch.manual_seed(seed)
    np.random.seed(seed)

    chips_dir = Path(chips_dir)
    data = np.load(chips_dir / "chips.npz")
    x = data["x"].astype(np.float32)          # (N, 6, C, C)
    y = data["y"].astype(np.uint8)            # (N, C, C)
    manifest = json.loads((chips_dir / "manifest.json").read_text())
    if "v" in data.files:                     # refined chips may carry a mask
        v = data["v"].astype(np.float32)
    else:
        v = np.ones_like(y, dtype=np.float32)  # weak labels cover every px

    val_mask = _spatial_split(manifest)
    tr, va = ~val_mask, val_mask
    logger.info(
        "chips=%d  train=%d  val=%d  pos_frac=%.4f",
        len(x), int(tr.sum()), int(va.sum()),
        float(y.sum() / y.size),
    )

    state = torch.load(str(CKPT), map_location="cpu", weights_only=True)
    arch, in_ch, base = _detect_architecture(state)
    # Dropout2d is parameter-free, so the Kuro Siwo state_dict loads
    # identically into a dropout>0 model — training with dropout active
    # produces a natively MC-Dropout-compatible checkpoint (E1 gate
    # requires dropout during training; post-hoc dropout is disqualified).
    model = WaterResUNet(in_channels=in_ch, base_channels=base, dropout=dropout)
    model.load_state_dict(state)

    # ---- before (full-scene terrain-gate metrics) ----
    before = None
    if evaluate:
        model.eval()
        before = _full_scene_eval(model, threshold)

    # ---- freeze encoder, fine-tune bottleneck + decoder + head ----
    frozen, trainable = [], []
    for name, p in model.named_parameters():
        if name.startswith("enc"):
            p.requires_grad = False
            frozen.append(name)
        else:
            trainable.append(name)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    logger.info(
        "frozen=%d tensors  trainable=%.1fM/%.1fM params",
        len(frozen), n_train / 1e6, n_total / 1e6,
    )

    pos = float((y[tr] * v[tr]).sum())
    neg = float(((1 - y[tr]) * v[tr]).sum())
    pos_weight = torch.tensor([min(neg / max(pos, 1.0), pos_weight_cap)])
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )

    # Area-bin structure for stratified sampling / loss weighting.
    bins = _area_bins(manifest)
    train_idx = np.where(tr)[0]
    rng = np.random.default_rng(seed)
    if bag:
        # Deep-ensemble bagging: this member trains on one fixed
        # bootstrap resample of the training chips for all epochs.
        # Members differ by seed AND resample — the frozen encoder +
        # identical decoder init mean seed-only "ensembles" would share
        # nearly all their trajectory diversity.
        train_idx = rng.choice(train_idx, size=len(train_idx), replace=True)
        logger.info(
            "bagging: member trains on a bootstrap resample of %d chips "
            "(%d unique)", len(train_idx), len(np.unique(train_idx)),
        )
    if stratified:
        counts = {
            AREA_BIN_NAMES[b]: int((bins[train_idx] == b).sum())
            for b in range(len(AREA_BIN_NAMES))
        }
        logger.info("stratified sampling over area bins: %s", counts)

    # Per-chip loss weight w_i = 1/sqrt(area_km2) folded into the valid
    # mask (background chips get weight 1).
    chip_w = np.ones(len(x), dtype=np.float32)
    if loss_weight == "invsqrt":
        for i, m in enumerate(manifest):
            if m["kind"] == "lake":
                chip_w[i] = 1.0 / np.sqrt(
                    max(float(m.get("lake_area_km2") or 0.0), 1e-3)
                )
        chip_w /= chip_w[train_idx].mean()  # normalise around 1.0
        logger.info("invsqrt chip weights: %s", np.round(chip_w, 3)[:10])

    # Boundary-aware emphasis: upweight pixels within ``boundary_band``
    # px of a label edge — the shoreline ring is where the model
    # over-segments (ADR-014 gate finding). border_value=1 keeps lakes
    # cut by the chip edge from gaining a false boundary there.
    px_w = np.ones_like(y, dtype=np.float32)
    if boundary_alpha:
        from scipy.ndimage import binary_dilation, binary_erosion
        n_edge = 0
        for i in range(len(y)):
            pos = y[i] > 0
            if not pos.any():
                continue
            edge = binary_dilation(pos, iterations=boundary_band) ^ (
                binary_erosion(pos, iterations=boundary_band, border_value=1)
            )
            px_w[i][edge] += boundary_alpha
            n_edge += int(edge.sum())
        logger.info("boundary weighting: alpha=%.1f band=%d px (edge px=%d)",
                    boundary_alpha, boundary_band, n_edge)

    xt = torch.from_numpy(x)
    yt = torch.from_numpy(y.astype(np.float32))[:, None]
    vt = torch.from_numpy(
        (v * chip_w[:, None, None] * px_w).astype(np.float32)
    )[:, None]

    model.train()
    history = []
    for ep in range(epochs):
        if stratified:
            perm = _stratified_epoch_indices(bins, train_idx, rng)
        else:
            perm = train_idx[rng.permutation(len(train_idx))]
        ep_loss = 0.0
        for i in range(0, len(perm), batch_size):
            j = perm[i:i + batch_size]
            logits = model(xt[j])
            loss = bce_loss(logits, yt[j], vt[j], pos_weight) + dice_loss(
                logits, yt[j], vt[j]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss)
        history.append(round(ep_loss / max(len(perm) // batch_size, 1), 4))
        logger.info("epoch %d  loss=%.4f", ep, history[-1])

    # ---- weak-label val IoU (sanity only — labels are polygons, not truth)
    model.eval()
    tp = fp = fn = tn = 0
    bin_counts = {b: [0, 0, 0, 0] for b in range(len(AREA_BIN_NAMES))}
    va_idx = np.where(va)[0]
    with torch.no_grad():
        for i in range(0, len(va_idx), batch_size):
            j = va_idx[i:i + batch_size]
            xb = torch.from_numpy(x[j])
            p = (torch.sigmoid(model(xb))[:, 0].numpy() >= threshold)
            c = water_confusion_counts(
                p.astype(np.uint8), y[j], v[j].astype(np.uint8)
            )
            tp += c[0]; fp += c[1]; fn += c[2]; tn += c[3]
            # per-bin confusion for the stratification diagnostic
            for b in range(len(AREA_BIN_NAMES)):
                jb = j[bins[j] == b]
                if len(jb) == 0:
                    continue
                pb = (torch.sigmoid(model(torch.from_numpy(x[jb])))[:, 0]
                      .numpy() >= threshold)
                cb = water_confusion_counts(
                    pb.astype(np.uint8), y[jb], v[jb].astype(np.uint8)
                )
                for k in range(4):
                    bin_counts[b][k] += cb[k]
    val_metrics = metrics_from_counts(tp, fp, fn, tn)
    val_by_bin = {
        AREA_BIN_NAMES[b]: {
            "chips": int(((bins == b) & va).sum()),
            **metrics_from_counts(*bin_counts[b]),
        }
        for b in range(len(AREA_BIN_NAMES))
    }

    after = _full_scene_eval(model, threshold) if evaluate else None

    out_ckpt = Path(out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_ckpt)

    # Label semantics live in the chip set's own report.json when it was
    # produced by lake_label_refine (per-date NDWI + eroded inventory);
    # otherwise the default is the original weak-polygon set.
    label_semantics = "weak_positive: median-outlined inventory polygons (2022–2024)"
    chip_report_path = chips_dir / "report.json"
    if chip_report_path.exists():
        try:
            chip_report = json.loads(chip_report_path.read_text())
            label_semantics = chip_report.get(
                "label_semantics", label_semantics
            )
        except (json.JSONDecodeError, OSError):
            pass

    report = {
        "experiment": "high-altitude decoder fine-tune on Himalayan lake chips",
        "labels": {
            "positives": label_semantics,
            "negatives": "all non-polygon pixels incl. glacier/moraine/slope",
            "chips": int(len(x)),
            "train_chips": int(tr.sum()),
            "val_chips": int(va.sum()),
            "pos_pixel_frac": round(float(y.sum() / y.size), 5),
        },
        "training": {
            "epochs": epochs, "lr": lr,
            "frozen_tensors": len(frozen),
            "trainable_params": n_train,
            "total_params": n_total,
            "pos_weight": float(pos_weight),
            "loss_history": history,
            "stratified": stratified,
            "loss_weight": loss_weight,
            "boundary_alpha": boundary_alpha,
            "boundary_band_px": boundary_band,
            "dropout": dropout,
            "bag": bag,
            "area_bins_km2": list(AREA_BINS_KM2),
        },
        "val_weaklabel_metrics": val_metrics,
        "val_metrics_by_area_bin": val_by_bin,
        "full_scene_before": before,
        "full_scene_after": after,
        "checkpoint_out": str(out_ckpt),
        "limitations": [
            "Weak polygon labels — shoreline errors of ~1 px at 90 m pitch; "
            "median-outlined inventory, not per-pixel scene-date water.",
            "Single monsoon-season pair — frozen/winter lakes untrained.",
            "Polygon-overlap gains are partly circular (labels derive from "
            "the same inventory); honest metrics are glacier/steep "
            "false-positive rates on the full scene.",
            "Shadow-only — not wired into runtime pending ADR-013 gate "
            "on held-out real data.",
        ],
    }
    Path(report_out).write_text(json.dumps(report, indent=1))
    return report


def _full_scene_eval(model, threshold: float) -> dict:
    """Run the same terrain-gated full-scene eval as sar_domain_adapt."""
    import rasterio

    from siren.ml.sar_domain_adapt import (
        SAR_T0,
        SAR_T1,
        build_weak_labels,
        evaluate_scene,
    )
    from scipy.ndimage import binary_dilation

    with rasterio.open(SAR_T0) as d:
        pre_db = d.read().astype(np.float32)
    with rasterio.open(SAR_T1) as d:
        post_db = d.read().astype(np.float32)
    labels = build_weak_labels(SAR_T1)
    lake_vic = binary_dilation(labels["lake"], iterations=3)
    return evaluate_scene(
        model, pre_db, post_db, threshold,
        labels["lon"], labels["lat"], labels["aoi"], labels["glac"], lake_vic,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Himalayan lake-chip decoder fine-tune")
    ap.add_argument("--chips", default=str(CHIPS_DIR))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--pos-weight-cap", type=float, default=15.0)
    ap.add_argument("--stratified", action="store_true",
                    help="balanced per-epoch sampling across lake-area bins")
    ap.add_argument("--loss-weight", choices=["invsqrt"], default=None,
                    help="per-chip loss weight w_i = 1/sqrt(area_km2)")
    ap.add_argument("--boundary-alpha", type=float, default=0.0,
                    help="added loss weight within --boundary-band px of a "
                         "label edge (0 disables boundary emphasis)")
    ap.add_argument("--boundary-band", type=int, default=2,
                    help="half-width of the shoreline emphasis band (px)")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="Dropout2d rate during training — >0 produces a "
                         "natively MC-Dropout-compatible checkpoint (E1 "
                         "gate requires dropout active in training)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bag", action="store_true",
                    help="deep-ensemble bagging: train this member on one "
                         "fixed bootstrap resample of the training chips")
    ap.add_argument("--out-ckpt", default=str(OUT_CKPT))
    ap.add_argument("--report-out", default=str(REPORT_OUT))
    ap.add_argument("--no-eval", action="store_true", help="skip full-scene eval")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    report = run_finetune(
        chips_dir=args.chips, epochs=args.epochs, lr=args.lr,
        batch_size=args.batch_size, pos_weight_cap=args.pos_weight_cap,
        seed=args.seed,
        evaluate=not args.no_eval,
        stratified=args.stratified, loss_weight=args.loss_weight,
        boundary_alpha=args.boundary_alpha, boundary_band=args.boundary_band,
        dropout=args.dropout, bag=args.bag,
        out_ckpt=args.out_ckpt, report_out=args.report_out,
    )
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
