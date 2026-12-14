#!/usr/bin/env python3
"""Train one leakage-free site1 SegResNetDS fold with MONAI.

Inputs are Dataset502 NIfTI files and its existing splits_final.json. The
script writes the best checkpoint, validation NIfTI labels, float16 class
probabilities (CXYZ order), and a per-fold summary. Run it once per fold.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as functional
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import SegResNetDS
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.utils.data import DataLoader, Dataset


CLASSES = {1: "left", 2: "right"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dataset", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--roi-size", type=int, nargs=3, default=(128, 128, 96))
    parser.add_argument("--init-filters", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--val-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261119)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def image_path(raw_dataset: Path, case: str) -> Path:
    return raw_dataset / "imagesTr" / f"{case}_0000.nii.gz"


def label_path(raw_dataset: Path, case: str) -> Path:
    return raw_dataset / "labelsTr" / f"{case}.nii.gz"


def normalized_image(path: Path) -> np.ndarray:
    image = np.asanyarray(nib.load(path).dataobj, dtype=np.float32)
    nonzero = image[np.isfinite(image) & (image != 0)]
    if nonzero.size == 0:
        raise ValueError(f"No finite nonzero voxels in {path}")
    image = (image - float(nonzero.mean())) / max(float(nonzero.std()), 1e-6)
    return np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)


def crop_around_center(array: np.ndarray, center: np.ndarray, roi_size: tuple[int, int, int]) -> np.ndarray:
    pads = [(max(0, size - axis), max(0, size - axis)) for axis, size in zip(array.shape, roi_size)]
    if any(before or after for before, after in pads):
        array = np.pad(array, pads, mode="constant")
        center = center + np.asarray([before for before, _ in pads])
    starts = []
    for axis, size, coordinate in zip(array.shape, roi_size, center):
        starts.append(int(np.clip(coordinate - size // 2, 0, axis - size)))
    slices = tuple(slice(start, start + size) for start, size in zip(starts, roi_size))
    return array[slices]


class RandomPatchDataset(Dataset):
    def __init__(self, raw_dataset: Path, cases: list[str], roi_size: tuple[int, int, int], seed: int) -> None:
        self.raw_dataset = raw_dataset
        self.cases = cases
        self.roi_size = roi_size
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        case = self.cases[index]
        image = normalized_image(image_path(self.raw_dataset, case))
        segmentation = np.asanyarray(nib.load(label_path(self.raw_dataset, case)).dataobj, dtype=np.uint8)
        foreground = np.argwhere(segmentation > 0)
        if foreground.size and self.rng.random() < 0.75:
            center = foreground[self.rng.integers(len(foreground))]
        else:
            center = np.asarray([self.rng.integers(length) for length in image.shape])
        image = crop_around_center(image, center, self.roi_size)
        segmentation = crop_around_center(segmentation, center, self.roi_size)

        # Axis 0 is the R/L axis after the RAS canonical conversion. Do not
        # flip it: labels 1 and 2 encode left/right hippocampus and would need
        # swapping. AP and SI flips preserve the class meaning.
        for axis in (1, 2):
            if self.rng.random() < 0.5:
                image = np.flip(image, axis=axis).copy()
                segmentation = np.flip(segmentation, axis=axis).copy()
        # Intensity-only augmentation; labels are intentionally untouched.
        image = image * self.rng.uniform(0.9, 1.1) + self.rng.uniform(-0.1, 0.1)
        if self.rng.random() < 0.15:
            image = image + self.rng.normal(0.0, 0.03, size=image.shape).astype(np.float32)
        return {
            "image": torch.from_numpy(image[None].copy()).float(),
            "label": torch.from_numpy(segmentation[None].copy()).long(),
        }


def dice(prediction: np.ndarray, reference: np.ndarray) -> float:
    denominator = int(prediction.sum()) + int(reference.sum())
    return 1.0 if denominator == 0 else 2.0 * int((prediction & reference).sum()) / denominator


def hd95(prediction: np.ndarray, reference: np.ndarray, spacing: tuple[float, float, float]) -> float:
    if not prediction.any() and not reference.any():
        return 0.0
    if not prediction.any() or not reference.any():
        return float("inf")
    predicted_surface = prediction ^ binary_erosion(prediction)
    reference_surface = reference ^ binary_erosion(reference)
    to_reference = distance_transform_edt(~reference_surface, sampling=spacing)
    to_prediction = distance_transform_edt(~predicted_surface, sampling=spacing)
    distances = np.concatenate((to_reference[predicted_surface], to_prediction[reference_surface]))
    return float(np.percentile(distances, 95))


def foreground_dice(logits: torch.Tensor, labels: torch.Tensor) -> float:
    prediction = logits.argmax(1)
    scores = []
    for class_id in (1, 2):
        pred_mask = prediction == class_id
        label_mask = labels[:, 0] == class_id
        numerator = 2 * (pred_mask & label_mask).sum(dim=(1, 2, 3)).float()
        denominator = pred_mask.sum(dim=(1, 2, 3)).float() + label_mask.sum(dim=(1, 2, 3)).float()
        scores.append(torch.where(denominator > 0, numerator / denominator, torch.ones_like(denominator)))
    return float(torch.stack(scores).mean().item())


def deep_supervision_loss(outputs: torch.Tensor | list[torch.Tensor], labels: torch.Tensor, loss_fn: DiceCELoss) -> torch.Tensor:
    if not isinstance(outputs, (list, tuple)):
        return loss_fn(outputs, labels)
    loss = torch.zeros((), device=labels.device)
    for level, logits in enumerate(outputs):
        weight = 1.0 / (2**level)
        target = labels if logits.shape[2:] == labels.shape[2:] else functional.interpolate(labels.float(), size=logits.shape[2:], mode="nearest").long()
        loss = loss + weight * loss_fn(logits, target)
    return loss


@torch.no_grad()
def validate(model: torch.nn.Module, cases: list[str], raw_dataset: Path, roi_size: tuple[int, int, int], device: torch.device) -> float:
    model.eval()
    scores = []
    for case in cases:
        image = torch.from_numpy(normalized_image(image_path(raw_dataset, case))[None, None]).to(device)
        reference = torch.from_numpy(np.asanyarray(nib.load(label_path(raw_dataset, case)).dataobj, dtype=np.int64)[None, None]).to(device)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = sliding_window_inference(image, roi_size, sw_batch_size=2, predictor=model, overlap=0.5, mode="gaussian")
        scores.append(foreground_dice(logits, reference))
    return float(np.mean(scores))


@torch.no_grad()
def export_validation_predictions(model: torch.nn.Module, cases: list[str], raw_dataset: Path, roi_size: tuple[int, int, int], destination: Path, device: torch.device) -> list[dict[str, object]]:
    model.eval()
    rows: list[dict[str, object]] = []
    destination.mkdir(parents=True, exist_ok=True)
    for number, case in enumerate(cases, start=1):
        image_nifti = nib.load(image_path(raw_dataset, case))
        reference_nifti = nib.load(label_path(raw_dataset, case))
        image = torch.from_numpy(normalized_image(image_path(raw_dataset, case))[None, None]).to(device)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = sliding_window_inference(image, roi_size, sw_batch_size=2, predictor=model, overlap=0.5, mode="gaussian")
        probabilities = torch.softmax(logits, dim=1)[0].float().cpu().numpy()  # CXYZ
        prediction = probabilities.argmax(0).astype(np.uint8)
        reference = np.asanyarray(reference_nifti.dataobj, dtype=np.uint8)
        if prediction.shape != reference.shape:
            raise ValueError(f"Prediction/reference shape mismatch for {case}: {prediction.shape} vs {reference.shape}")
        header = reference_nifti.header.copy()
        header.set_data_dtype(np.uint8)
        prediction_file = destination / f"{case}.nii.gz"
        nib.save(nib.Nifti1Image(prediction, reference_nifti.affine, header), prediction_file)
        np.savez_compressed(destination / f"{case}.npz", probabilities=probabilities.astype(np.float16))
        spacing = tuple(float(value) for value in reference_nifti.header.get_zooms()[:3])
        metrics: dict[str, dict[str, float]] = {}
        for class_id, name in CLASSES.items():
            metrics[str(class_id)] = {
                "Dice": dice(prediction == class_id, reference == class_id),
                "HD95": hd95(prediction == class_id, reference == class_id, spacing),
            }
        rows.append({"case": case, "metrics": metrics, "prediction_file": str(prediction_file)})
        print(f"Exported {number}/{len(cases)}: {case}")
    return rows


def main() -> None:
    args = parse_args()
    set_seed(args.seed + args.fold)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    split = splits[args.fold]
    train_cases, validation_cases = split["train"], split["val"]
    expected = {"imagesTr", "labelsTr", "dataset.json"}
    if not expected.issubset({path.name for path in args.raw_dataset.iterdir()}):
        raise FileNotFoundError(f"Not an nnU-Net raw dataset: {args.raw_dataset}")
    for case in train_cases + validation_cases:
        if not image_path(args.raw_dataset, case).exists() or not label_path(args.raw_dataset, case).exists():
            raise FileNotFoundError(f"Missing image or label for {case}")

    fold_dir = args.output_root / f"fold_{args.fold}"
    if fold_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing fold output: {fold_dir}")
    fold_dir.mkdir(parents=True)
    (fold_dir / "run_config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8")

    model = SegResNetDS(
        spatial_dims=3,
        init_filters=args.init_filters,
        in_channels=1,
        out_channels=3,
        blocks_down=(1, 2, 2, 4),
        dsdepth=2,
    ).to(device)
    dataset = RandomPatchDataset(args.raw_dataset, train_cases, tuple(args.roi_size), args.seed + args.fold)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_score, epochs_without_improvement = -1.0, 0
    history: list[dict[str, float | int]] = []

    print(f"device={device}, train={len(train_cases)}, val={len(validation_cases)}, parameters={sum(p.numel() for p in model.parameters()):,}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            image, label = batch["image"].to(device, non_blocking=True), batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                outputs = model(image)
                loss = deep_supervision_loss(outputs, label, loss_fn)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()

        row: dict[str, float | int] = {"epoch": epoch, "train_loss": float(np.mean(losses)), "learning_rate": float(optimizer.param_groups[0]["lr"])}
        if epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs:
            validation_dice = validate(model, validation_cases, args.raw_dataset, tuple(args.roi_size), device)
            row["val_foreground_dice"] = validation_dice
            print(f"epoch={epoch:03d} train_loss={row['train_loss']:.4f} val_dice={validation_dice:.4f}")
            if validation_dice > best_score:
                best_score, epochs_without_improvement = validation_dice, 0
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_foreground_dice": validation_dice}, fold_dir / "best_model.pt")
            else:
                epochs_without_improvement += args.val_every
                if epochs_without_improvement >= args.patience:
                    history.append(row)
                    print(f"Early stop at epoch {epoch}; best validation Dice={best_score:.4f}")
                    break
        history.append(row)

    with (fold_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in history for key in row}))
        writer.writeheader()
        writer.writerows(history)
    checkpoint = torch.load(fold_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    rows = export_validation_predictions(model, validation_cases, args.raw_dataset, tuple(args.roi_size), fold_dir / "validation", device)
    foreground = [metric for row in rows for metric in row["metrics"].values()]
    summary = {
        "fold": args.fold,
        "n_train": len(train_cases),
        "n_val": len(validation_cases),
        "best_validation_dice_during_training": best_score,
        "probability_axis_order": "CXYZ",
        "foreground_mean": {
            "Dice": float(np.mean([metric["Dice"] for metric in foreground])),
            "HD95": float(np.mean([metric["HD95"] for metric in foreground])),
        },
        "metric_per_case": rows,
    }
    (fold_dir / "validation" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["foreground_mean"], indent=2))
    print(f"Completed fold {args.fold}: {fold_dir}")


if __name__ == "__main__":
    main()
