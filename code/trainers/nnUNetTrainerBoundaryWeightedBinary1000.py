import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnUNetTrainerBoundaryWeighted1000 import _BoundaryInterfaceDeepSupervisionLoss


class nnUNetTrainerBoundaryWeightedBinary1000(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000
        self.print_to_log_file(
            f"Binary hippocampus, boundary-weighted CE+Dice (w0=2, sigma=2mm), {self.num_epochs} epochs (continued from 500)")

    def _build_loss(self):
        loss = _BoundaryInterfaceDeepSupervisionLoss(self)
        if self._do_i_compile():
            loss.boundary_weighted.dc = torch.compile(loss.boundary_weighted.dc)
            loss.standard.dc = torch.compile(loss.standard.dc)
        return loss
