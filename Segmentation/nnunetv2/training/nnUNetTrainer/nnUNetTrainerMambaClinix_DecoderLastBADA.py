# Modified by the AneuDSAPilot project for this source distribution.

import torch
from torch import nn
from torch.optim import Adam

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.nets.MambaClinix_3d import get_mambaclinix_3d_from_plans


class BADA3D(nn.Module):
    

    def __init__(self, channels: int):
        super().__init__()
        self.conv_edge = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn_edge = nn.BatchNorm3d(channels)
        self.conv_attn = nn.Conv3d(channels, 1, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        edge = self.conv_edge(x)
        edge = self.bn_edge(edge)
        edge = torch.abs(edge - x)
        attn = torch.sigmoid(self.conv_attn(edge))
        return x + x * attn


class DecoderLastStageBADAWrapper(nn.Module):
    

    def __init__(self, original_stage: nn.Module, channels: int):
        super().__init__()
        self.original_stage = original_stage
        self.bada = BADA3D(channels)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.original_stage(x)
        y_bada = self.bada(y)
        return y + self.gamma * (y_bada - y)


def add_decoder_last_bada(model: nn.Module) -> nn.Module:
    

    if not hasattr(model, "decoder"):
        raise AttributeError("The model has no attribute 'decoder'. This wrapper expects a MambaClinix model.")
    if not hasattr(model.decoder, "stages") or len(model.decoder.stages) == 0:
        raise AttributeError("The model.decoder has no non-empty 'stages'.")
    if not hasattr(model.decoder, "seg_layers") or len(model.decoder.seg_layers) == 0:
        raise AttributeError("The model.decoder has no non-empty 'seg_layers'.")

    final_seg_layer = model.decoder.seg_layers[-1]
    if not hasattr(final_seg_layer, "in_channels"):
        raise AttributeError("Cannot infer final decoder channels from decoder.seg_layers[-1].in_channels.")

    channels = int(final_seg_layer.in_channels)
    original_stage = model.decoder.stages[-1]
    model.decoder.stages[-1] = DecoderLastStageBADAWrapper(original_stage, channels)

    print(f"Inserted gamma-zero BADA into MambaClinix decoder final stage, channels={channels}")
    return model


class nnUNetTrainerMambaClinix_DecoderLastBADA(nnUNetTrainer):
    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        unpack_dataset: bool = True,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.initial_lr = 1e-4
        self.weight_decay = 1e-5

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        dataset_json,
        configuration_manager: ConfigurationManager,
        num_input_channels,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:

        if len(configuration_manager.patch_size) != 3:
            raise NotImplementedError("Only 3D models are supported")

        model = get_mambaclinix_3d_from_plans(
            plans_manager,
            dataset_json,
            configuration_manager,
            num_input_channels,
            deep_supervision=enable_deep_supervision,
        )
        model = add_decoder_last_bada(model)
        return model

    def configure_optimizers(self):
        optimizer = Adam(self.network.parameters(), lr=self.initial_lr, weight_decay=self.weight_decay, eps=1e-5)
        scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs, exponent=0.9)
        return optimizer, scheduler
