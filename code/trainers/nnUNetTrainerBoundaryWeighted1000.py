import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch import nn

from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import softmax_helper_dim1


BOUNDARY_WEIGHT0 = 2.0
BOUNDARY_SIGMA_MM = 2.0


def _hippocampus_background_weights(target, voxel_spacing, ignore_label):
    labels = target[:, 0].detach().cpu().numpy()
    result = np.ones(labels.shape, dtype=np.float32)

    for batch_idx, label in enumerate(labels):
        valid = np.ones(label.shape, dtype=bool)
        if ignore_label is not None:
            valid = label != ignore_label

        boundary = np.zeros(label.shape, dtype=bool)
        for axis in range(3):
            left = [slice(None)] * 3
            right = [slice(None)] * 3
            left[axis] = slice(None, -1)
            right[axis] = slice(1, None)
            left_labels = label[tuple(left)]
            right_labels = label[tuple(right)]
            pair_valid = valid[tuple(left)] & valid[tuple(right)]
            interface = pair_valid & (
                ((left_labels == 0) & (right_labels > 0))
                | ((right_labels == 0) & (left_labels > 0))
            )
            boundary[tuple(left)] |= interface
            boundary[tuple(right)] |= interface

        if not boundary.any():
            continue

        distance_mm = distance_transform_edt(~boundary, sampling=voxel_spacing)
        weights = 1.0 + BOUNDARY_WEIGHT0 * np.exp(
            -(distance_mm * distance_mm) / (2.0 * BOUNDARY_SIGMA_MM * BOUNDARY_SIGMA_MM)
        )
        result[batch_idx] = np.where(valid, weights, 1.0)

    return torch.as_tensor(result, device=target.device, dtype=torch.float32)


class _BoundaryWeightedDCAndCE(nn.Module):
    def __init__(self, trainer):
        super().__init__()
        self.patch_size = np.asarray(trainer.configuration_manager.patch_size, dtype=np.float64)
        self.spacing = np.asarray(trainer.configuration_manager.spacing, dtype=np.float64)
        self.ignore_label = trainer.label_manager.ignore_label
        self.dc = MemoryEfficientSoftDiceLoss(
            apply_nonlin=softmax_helper_dim1,
            batch_dice=trainer.configuration_manager.batch_dice,
            smooth=1e-5,
            do_bg=False,
            ddp=trainer.is_ddp,
        )

    def forward(self, net_output, target):
        target_labels = target[:, 0].long()
        if self.ignore_label is None:
            valid = torch.ones_like(target_labels, dtype=torch.bool)
            target_dice = target
            ignore_index = -100
        else:
            valid = target_labels != self.ignore_label
            target_dice = torch.where(valid[:, None], target, 0)
            ignore_index = self.ignore_label

        dc_loss = self.dc(
            net_output,
            target_dice,
            loss_mask=valid[:, None] if self.ignore_label is not None else None,
        )

        ce_map = F.cross_entropy(
            net_output,
            target_labels,
            ignore_index=ignore_index,
            reduction="none",
        )
        spatial_shape = np.asarray(target_labels.shape[1:], dtype=np.float64)
        voxel_spacing = self.spacing * self.patch_size / spatial_shape
        weights = _hippocampus_background_weights(
            target,
            voxel_spacing,
            self.ignore_label,
        )
        weighted_valid = weights * valid.to(weights.dtype)
        ce_loss = (ce_map * weighted_valid).sum() / weighted_valid.sum().clamp_min(1.0)
        return dc_loss + ce_loss


class _BoundaryInterfaceDeepSupervisionLoss(nn.Module):
    def __init__(self, trainer):
        super().__init__()
        cfg = {
            "batch_dice": trainer.configuration_manager.batch_dice,
            "smooth": 1e-5,
            "do_bg": False,
            "ddp": trainer.is_ddp,
        }
        self.boundary_weighted = _BoundaryWeightedDCAndCE(trainer)
        self.standard = DC_and_CE_loss(
            cfg.copy(),
            {},
            weight_ce=1,
            weight_dice=1,
            ignore_label=trainer.label_manager.ignore_label,
            dice_class=MemoryEfficientSoftDiceLoss,
        )

        scales = trainer._get_deep_supervision_scales()
        weights = np.asarray([1 / (2**i) for i in range(len(scales))], dtype=np.float64)
        if trainer.is_ddp and not trainer._do_i_compile():
            weights[-1] = 1e-6
        else:
            weights[-1] = 0
        self.weights = weights / weights.sum()

    def forward(self, net_output, target):
        if not isinstance(net_output, (tuple, list)):
            return self.boundary_weighted(net_output, target)

        losses = []
        for index, (output, segmentation) in enumerate(zip(net_output, target)):
            if self.weights[index] == 0:
                continue
            loss = (
                self.boundary_weighted(output, segmentation)
                if index == 0
                else self.standard(output, segmentation)
            )
            losses.append(self.weights[index] * loss)
        return sum(losses)


class nnUNetTrainerBoundaryWeighted1000(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("BOUNDARY_EPOCHS", "1000"))
        if self.num_epochs != 1000:
            raise RuntimeError(f"Expected a 1000-epoch schedule, got {self.num_epochs}")
        self.print_to_log_file(
            "Scratch boundary-weighted loss: foreground Dice + boundary-weighted CE "
            "on the highest-resolution output; w0=2, sigma=2 mm; "
            f"epochs={self.num_epochs}, native initial_lr={self.initial_lr}"
        )

    def _build_loss(self):
        loss = _BoundaryInterfaceDeepSupervisionLoss(self)
        if self._do_i_compile():
            loss.boundary_weighted.dc = torch.compile(loss.boundary_weighted.dc)
            loss.standard.dc = torch.compile(loss.standard.dc)
        return loss
