from argparse import Namespace
from typing import AnyStr, Dict, Tuple

import torch
import torch.nn as nn
from kornia.augmentation import RandomCrop

from ..MODALITIES import PIXEL_WISE_MODALITIES
from .convnextv2 import ConvNeXtV2
from .convnextv2_sparse import SparseConvNeXtV2


class MultiTaskJEPA(nn.Module):
    """A JEPA-style multi-task pretraining model.

    Context encoder receives Sentinel-2 and predicts latent targets for each output modality.
    """

    def __init__(
        self,
        img_size: int = 112,
        depths: list[int] = None,
        dims: list[int] = None,
        predictor_embed_dim: int = 512,
        patch_size: int = 16,
        mask_ratio: float = 0.6,
        args: Namespace = None,
        loss_fn=None,
        sparse: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.args = args
        self.img_size = img_size
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.loss_fn = loss_fn

        if depths is None:
            depths = [3, 3, 9, 3]
        if dims is None:
            dims = [96, 192, 384, 768]

        self.in_chans = (
            len(args.modalities["sentinel2"])
            if args.modalities["sentinel2"] != "all"
            else len(args.modalities_full["sentinel2"])
        )

        self.out_chans = {}
        for modality in self.args.modalities.keys():
            if modality in ["sentinel2", "sentinel1", "aster", "canopy_height_eth"]:
                self.out_chans[modality] = (
                    len(self.args.modalities_full[modality])
                    if self.args.modalities[modality] == "all"
                    else len(self.args.modalities[modality])
                )
            elif modality == "biome":
                self.out_chans[modality] = 14
            elif modality == "eco_region":
                self.out_chans[modality] = 846
            elif modality in ["lat", "lon", "month", "era5"]:
                self.out_chans[modality] = (
                    len(self.args.modalities_full[modality])
                    if self.args.modalities[modality] == "all"
                    else len(self.args.modalities[modality])
                )
            elif modality == "esa_worldcover":
                self.out_chans[modality] = 11
            elif modality == "dynamic_world":
                self.out_chans[modality] = 9

        if sparse:
            self.encoder = SparseConvNeXtV2(
                in_chans=self.in_chans,
                depths=depths,
                dims=dims,
                D=2,
                patch_size=patch_size,
                img_size=img_size,
                use_orig_stem=args.use_orig_stem,
            )
        else:
            self.encoder = ConvNeXtV2(
                in_chans=self.in_chans,
                depths=depths,
                dims=dims,
                patch_size=patch_size,
                img_size=img_size,
                use_orig_stem=args.use_orig_stem,
            )

        self.context_proj = nn.Conv2d(dims[-1], predictor_embed_dim, kernel_size=1)
        self.mask_token = nn.Parameter(torch.zeros(1, predictor_embed_dim, 1, 1))

        self.predictor_dict = nn.ModuleDict()
        self.target_encoder_dict = nn.ModuleDict()
        for modality in self.args.out_modalities.keys():
            if modality in PIXEL_WISE_MODALITIES:
                in_ch = self.out_chans.get(modality, 1)
                self.target_encoder_dict[modality] = nn.Conv2d(
                    in_ch,
                    predictor_embed_dim,
                    kernel_size=patch_size,
                    stride=patch_size,
                )
                self.predictor_dict[modality] = nn.Sequential(
                    nn.Conv2d(predictor_embed_dim, predictor_embed_dim, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(predictor_embed_dim, predictor_embed_dim, kernel_size=1),
                )
            else:
                self.target_encoder_dict[modality] = nn.Sequential(
                    nn.Linear(self.out_chans[modality], predictor_embed_dim),
                    nn.GELU(),
                    nn.Linear(predictor_embed_dim, predictor_embed_dim),
                )
                self.predictor_dict[modality] = nn.Sequential(
                    nn.Linear(predictor_embed_dim, predictor_embed_dim),
                    nn.GELU(),
                    nn.Linear(predictor_embed_dim, predictor_embed_dim),
                )

        self.random_crop = RandomCrop((img_size, img_size))
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def gen_random_mask(self, x: torch.Tensor, mask_ratio: float) -> torch.Tensor:
        n = x.shape[0]
        l = (x.shape[2] // self.patch_size) ** 2
        len_keep = int(l * (1 - mask_ratio))
        noise = torch.randn(n, l, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        mask = torch.ones([n, l], device=x.device)
        mask[:, :len_keep] = 0
        return torch.gather(mask, dim=1, index=ids_restore)

    def _to_one_hot_pixel_map(self, x: torch.Tensor, classes: int) -> torch.Tensor:
        if x.dtype != torch.long:
            x = x.long()
        if x.dim() == 4 and x.shape[1] == 1:
            x = x[:, 0]
        x = torch.clamp(x, min=0)
        one_hot = torch.nn.functional.one_hot(x, num_classes=classes)
        return one_hot.permute(0, 3, 1, 2).float()

    def _encode_target(self, modality: str, target: torch.Tensor) -> torch.Tensor:
        if modality in ["dynamic_world", "esa_worldcover"]:
            target = self._to_one_hot_pixel_map(target, self.out_chans[modality])
        if modality in PIXEL_WISE_MODALITIES:
            return self.target_encoder_dict[modality](target)

        if modality in ["biome", "eco_region"] and target.dim() > 1:
            target = target.float()
        return self.target_encoder_dict[modality](target.float())

    def forward_loss(self, imgs_dict, preds, targets, mask):
        loss_dict = {}
        for modality in self.args.out_modalities.keys():
            pred = preds[modality]
            tgt = targets[modality].detach()
            if modality in PIXEL_WISE_MODALITIES:
                n, c, h, w = pred.shape
                pred_flat = pred.reshape(n, c, -1).permute(0, 2, 1)
                tgt_flat = tgt.reshape(n, c, -1).permute(0, 2, 1)
                per_patch = ((pred_flat - tgt_flat) ** 2).mean(dim=-1)
                loss_dict[modality] = (per_patch * mask).sum() / mask.sum().clamp_min(1)
            else:
                loss_dict[modality] = ((pred - tgt) ** 2).mean()

        loss_list = [loss_dict[m] for m in loss_dict.keys()]
        if self.args.loss_aggr == "uncertainty":
            uncertainty_loss_, log_vars = self.loss_fn(loss_list)
            return sum(uncertainty_loss_), loss_dict, log_vars, uncertainty_loss_
        return sum(loss_list), loss_dict, None, None

    def forward(self, imgs_dict: Dict[AnyStr, torch.Tensor], labels=None, mask_ratio: float = 0.6):
        params = self.random_crop.generate_parameters(imgs_dict["sentinel2"].shape)
        for modality in imgs_dict:
            if modality in PIXEL_WISE_MODALITIES:
                type_changed = imgs_dict[modality].dtype == torch.int64
                if type_changed:
                    imgs_dict[modality] = imgs_dict[modality].float()
                imgs_dict[modality] = self.random_crop.apply_transform(imgs_dict[modality], params, None)
                if type_changed:
                    imgs_dict[modality] = imgs_dict[modality].long()

        for modality in ["sentinel2", "sentinel1", "aster", "canopy_height_eth"]:
            if modality in imgs_dict:
                imgs_dict[modality] = torch.nan_to_num(imgs_dict[modality], nan=0.0, posinf=0.0, neginf=0.0)

        imgs = imgs_dict["sentinel2"]
        mask = self.gen_random_mask(imgs, mask_ratio)
        x = self.encoder(imgs, mask)
        x = self.context_proj(x)
        n, c, h, w = x.shape
        mask_2d = mask.reshape(n, h, w).unsqueeze(1).type_as(x)
        context = x * (1.0 - mask_2d) + self.mask_token.repeat(n, 1, h, w) * mask_2d

        preds, targets = {}, {}
        global_context = context.mean(dim=[-2, -1])
        for modality in self.args.out_modalities.keys():
            if modality in PIXEL_WISE_MODALITIES:
                preds[modality] = self.predictor_dict[modality](context)
                targets[modality] = self._encode_target(modality, imgs_dict[modality])
            else:
                preds[modality] = self.predictor_dict[modality](global_context)
                targets[modality] = self._encode_target(modality, imgs_dict[modality])

        loss, loss_dict, log_vars, normalized_loss_list = self.forward_loss(imgs_dict, preds, targets, mask)
        return loss, preds, mask, loss_dict, log_vars, normalized_loss_list


def convnextv2_atto(**kwargs):
    return MultiTaskJEPA(depths=[2, 2, 6, 2], dims=[40, 80, 160, 320], **kwargs)


def convnextv2_femto(**kwargs):
    return MultiTaskJEPA(depths=[2, 2, 6, 2], dims=[48, 96, 192, 384], **kwargs)


def convnextv2_pico(**kwargs):
    return MultiTaskJEPA(depths=[2, 2, 6, 2], dims=[64, 128, 256, 512], **kwargs)


def convnextv2_nano(**kwargs):
    return MultiTaskJEPA(depths=[2, 2, 8, 2], dims=[80, 160, 320, 640], **kwargs)


def convnextv2_tiny(**kwargs):
    return MultiTaskJEPA(depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], **kwargs)


def convnextv2_base(**kwargs):
    return MultiTaskJEPA(depths=[3, 3, 27, 3], dims=[128, 256, 512, 1024], **kwargs)


def convnextv2_large(**kwargs):
    return MultiTaskJEPA(depths=[3, 3, 27, 3], dims=[192, 384, 768, 1536], **kwargs)


def convnextv2_huge(**kwargs):
    return MultiTaskJEPA(depths=[3, 3, 27, 3], dims=[352, 704, 1408, 2816], **kwargs)
