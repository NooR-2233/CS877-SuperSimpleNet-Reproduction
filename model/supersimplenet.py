import math
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import MultiStepLR, LRScheduler
from torchvision.transforms import GaussianBlur

from common.perlin_noise import rand_perlin_2d
from .feature_extractor import FeatureExtractor


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x: Tensor) -> Tensor:
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class SuperSimpleNet(nn.Module):
    """
    SuperSimpleNet model

    Args:
        image_size: tuple with image dims (h, w)
        config: dict with model properties
    """

    def __init__(self, image_size: tuple[int, int], config):
        super().__init__()
        self.image_size = image_size
        self.config = config
        self.feature_extractor = FeatureExtractor(
            backbone=config.get("backbone", "wide_resnet50_2"),
            layers=config.get("layers", ["layer2", "layer3"]),
            patch_size=config.get("patch_size", 3),
            image_size=image_size,
        )
        # feature channels, height and width
        fc, fh, fw = self.feature_extractor.feature_dim
        self.fh = fh
        self.fw = fw
        self.feature_adaptor = FeatureAdaptor(
            projection_dim=fc,
            use_cbam=config.get("use_cbam", False),
        )
        self.adapt_cls_feat = config.get("adapt_cls_feat", False)

        self.discriminator = Discriminator(
            projection_dim=fc,
            hidden_dim=1024,
            feature_w=fw,
            feature_h=fh,
            config=config,
        )

        self.anomaly_generator = AnomalyGenerator(
            noise_mean=0,
            noise_std=config.get("noise_std", 0.015),
            feature_w=fw,
            feature_h=fh,
            f_dim=fc,
            config=config,
        )
        self.anomaly_map_generator = AnomalyMapGenerator(
            output_size=image_size, sigma=4
        )

    def forward(
        self,
        images: Tensor,
        mask: Tensor = None,
        label: Tensor = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        features = self.feature_extractor(images)
        adapted = self.feature_adaptor(features)

        seg_feats = adapted
        if self.adapt_cls_feat:
            cls_feats = adapted
        else:
            cls_feats = features

        if self.training:
            if self.config["noise"]:
                if self.adapt_cls_feat:
                    _, noised_adapt, mask, label = self.anomaly_generator(
                        features=None, adapted=adapted, mask=mask, labels=label
                    )
                    seg_feats = noised_adapt
                    cls_feats = noised_adapt
                else:
                    noised_feat, noised_adapt, mask, label = self.anomaly_generator(
                        features=features, adapted=adapted, mask=mask, labels=label
                    )
                    seg_feats = noised_adapt
                    cls_feats = noised_feat

            anomaly_map, anomaly_score = self.discriminator(
                seg_features=seg_feats, cls_features=cls_feats
            )
            return anomaly_map, anomaly_score, mask, label
        else:
            anomaly_map, anomaly_score = self.discriminator(
                seg_features=seg_feats, cls_features=cls_feats
            )
            anomaly_map = self.anomaly_map_generator(anomaly_map)
            return anomaly_map, anomaly_score

    def get_optimizers(self) -> tuple[Optimizer, LRScheduler]:
        seg_params, dec_params = self.discriminator.get_params()
        optim = AdamW(
            [
                {
                    "params": self.feature_adaptor.parameters(),
                    "lr": self.config["adapt_lr"],
                },
                {
                    "params": seg_params,
                    "lr": self.config["seg_lr"],
                    "weight_decay": 0.00001,
                },
                {
                    "params": dec_params,
                    "lr": self.config["dec_lr"],
                    "weight_decay": 0.00001,
                },
            ]
        )
        sched = MultiStepLR(
            optim,
            milestones=[self.config["epochs"] * 0.8, self.config["epochs"] * 0.9],
            gamma=self.config["gamma"],
        )
        return optim, sched

    def save_model(self, path: Path):
        path.mkdir(exist_ok=True, parents=True)
        state_dict = self.state_dict()
        saving_state_dict = OrderedDict(
            {
                n: k
                for n, k in state_dict.items()
                if not n.startswith("feature_extractor")
            }
        )
        torch.save(saving_state_dict, path / "weights.pt")

    def load_model(self, path):
        print(f"Loading model: {path}")
        self.load_state_dict(torch.load(path), strict=False)


def init_weights(m: nn.Module):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.xavier_normal_(m.weight)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.constant_(m.weight, 1)


class FeatureAdaptor(nn.Module):
    def __init__(self, projection_dim: int, use_cbam: bool = False):
        super().__init__()
        self.projection = nn.Conv2d(
            in_channels=projection_dim,
            out_channels=projection_dim,
            kernel_size=1,
            stride=1,
        )
        self.use_cbam = use_cbam
        self.cbam = CBAM(projection_dim) if use_cbam else None
        self.cbam_gamma = nn.Parameter(torch.zeros(1)) if use_cbam else None
        self.apply(init_weights)

    def forward(self, features: Tensor) -> Tensor:
        out = self.projection(features)
        if self.use_cbam:
            out = out + self.cbam_gamma * self.cbam(out)
        return out


def _conv_block(in_chanels, out_chanels, kernel_size, padding="same"):
    return nn.Sequential(
        nn.Conv2d(
            in_channels=in_chanels,
            out_channels=out_chanels,
            kernel_size=kernel_size,
            padding=padding,
        ),
        nn.BatchNorm2d(out_chanels),
        nn.ReLU(inplace=True),
    )


class Discriminator(nn.Module):
    def __init__(
        self, projection_dim: int, hidden_dim: int, feature_w, feature_h, config
    ):
        super().__init__()
        self.fw = feature_w
        self.fh = feature_h
        self.stop_grad = config.get("stop_grad", False)

        self.seg = nn.Sequential(
            nn.Conv2d(
                in_channels=projection_dim,
                out_channels=hidden_dim,
                kernel_size=1,
                stride=1,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(
                in_channels=hidden_dim,
                out_channels=1,
                kernel_size=1,
                stride=1,
                bias=False,
            ),
        )

        self.dec_head = _conv_block(
            in_chanels=projection_dim + 1, out_chanels=128, kernel_size=5
        )

        self.map_avg_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.map_max_pool = nn.AdaptiveMaxPool2d(output_size=(1, 1))

        self.dec_avg_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.dec_max_pool = nn.AdaptiveMaxPool2d(output_size=(1, 1))

        self.fc_score = nn.Linear(in_features=128 * 2 + 2, out_features=1)

        self.apply(init_weights)

    def get_params(self):
        seg_params = self.seg.parameters()
        dec_params = list(self.dec_head.parameters()) + list(self.fc_score.parameters())
        return seg_params, dec_params

    def forward(
        self, seg_features: Tensor, cls_features: Tensor
    ) -> tuple[Tensor, Tensor]:
        map = self.seg(seg_features)

        map_dec_copy = map
        if self.stop_grad:
            map_dec_copy = map_dec_copy.detach()
        mask_cat = torch.cat((cls_features, map_dec_copy), dim=1)
        dec_out = self.dec_head(mask_cat)

        dec_max = self.dec_max_pool(dec_out)
        dec_avg = self.dec_avg_pool(dec_out)

        map_max = self.map_max_pool(map)
        if self.stop_grad:
            map_max = map_max.detach()

        map_avg = self.map_avg_pool(map)
        if self.stop_grad:
            map_avg = map_avg.detach()

        dec_cat = torch.cat((dec_max, dec_avg, map_max, map_avg), dim=1).squeeze(
            dim=(2, 3)
        )
        score = self.fc_score(dec_cat).squeeze(dim=1)

        return map, score


class AnomalyGenerator(nn.Module):
    def __init__(
        self,
        noise_mean: float,
        noise_std: float,
        feature_h: int,
        feature_w: int,
        f_dim: int,
        config: dict,
        perlin_range: tuple[int, int] = (0, 6),
    ):
        super().__init__()

        self.noise_mean = noise_mean
        self.noise_std = noise_std

        self.min_perlin_scale = perlin_range[0]
        self.max_perlin_scale = perlin_range[1]

        self.height = feature_h
        self.width = feature_w
        self.f_dim = f_dim

        self.config = config
        self.use_adaptive_noise = config.get("use_adaptive_noise", False)

        self.perlin_height = self.next_power_2(self.height)
        self.perlin_width = self.next_power_2(self.width)

    @staticmethod
    def next_power_2(num):
        return 1 << (num - 1).bit_length()

    def _sample_perlin_raw(self, min_s: int, max_s: int) -> Tensor:
        sx = 2 ** (torch.randint(min_s, max_s, (1,)).item())
        sy = 2 ** (torch.randint(min_s, max_s, (1,)).item())
        noise = rand_perlin_2d((self.perlin_height, self.perlin_width), (sx, sy))
        return F.interpolate(
            noise.reshape(1, 1, self.perlin_height, self.perlin_width),
            size=(self.height, self.width),
            mode="bilinear",
            align_corners=False,
        )

    def generate_perlin(self, batches) -> Tensor:
        perlin = []
        threshold = self.config["perlin_thr"]
        for _ in range(batches):
            if self.use_adaptive_noise:
                # Multi-scale Perlin: blend coarse (broad defects) + fine (tiny cracks)
                coarse = self._sample_perlin_raw(self.min_perlin_scale, 3)
                fine = self._sample_perlin_raw(3, self.max_perlin_scale)
                perlin_noise = 0.5 * coarse + 0.5 * fine
            else:
                perlin_noise = self._sample_perlin_raw(
                    self.min_perlin_scale, self.max_perlin_scale
                )

            perlin_thr = torch.where(perlin_noise > threshold, 1, 0)

            chance_anomaly = torch.rand(1).item()
            if chance_anomaly > 0.5:
                if self.config["no_anomaly"] == "full":
                    perlin_thr = torch.ones_like(perlin_thr)
                elif self.config["no_anomaly"] == "empty":
                    perlin_thr = torch.zeros_like(perlin_thr)

            perlin.append(perlin_thr)
        return torch.cat(perlin)

    def forward(
        self, features: Tensor | None, adapted: Tensor, mask: Tensor, labels: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b, _, h, w = mask.shape

        adapted = torch.cat((adapted, adapted))
        mask = torch.cat((mask, mask))
        labels = torch.cat((labels, labels))
        if features is not None:
            features = torch.cat((features, features))

        noise = torch.normal(
            mean=self.noise_mean,
            std=self.noise_std,
            size=adapted.shape,
            device=adapted.device,
            requires_grad=False,
        )

        if self.use_adaptive_noise:
            # Scale noise proportionally to each channel's spatial std while preserving global magnitude
            chan_std = adapted.detach().std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            rel_scale = chan_std / chan_std.mean(dim=1, keepdim=True).clamp(min=1e-4)
            noise.mul_(rel_scale)

        noise_mask = torch.ones(
            b * 2, 1, h, w, device=adapted.device, requires_grad=False
        )

        if not self.config["bad"]:
            masking_labels = labels.reshape(b * 2, 1, 1, 1)
            noise_mask = noise_mask * (1 - masking_labels)

        if not self.config["overlap"]:
            noise_mask = noise_mask * (1 - mask)

        if self.config["perlin"]:
            perlin_mask = self.generate_perlin(b * 2).to(adapted.device)
            noise_mask = noise_mask * perlin_mask
        else:
            noise_mask[:b, ...] = 0

        mask = mask + noise_mask
        mask = torch.where(mask > 0, 1, 0)

        new_anomalous = mask.reshape(b * 2, -1).any(dim=1).type(torch.float32)
        labels = labels + new_anomalous
        labels = torch.where(labels > 0, 1, 0)

        noise.mul_(noise_mask)
        perturbed_adapt = adapted + noise
        if features is not None:
            perturbed_feat = features + noise
        else:
            perturbed_feat = None

        return perturbed_feat, perturbed_adapt, mask, labels


class AnomalyMapGenerator(nn.Module):
    def __init__(self, output_size: tuple[int, int], sigma: float):
        super().__init__()
        self.size = output_size
        kernel_size = 2 * math.ceil(3 * sigma) + 1
        self.blur = GaussianBlur(kernel_size=kernel_size, sigma=4)

    def forward(self, input: Tensor) -> Tensor:
        anomaly_map = F.interpolate(input, size=self.size, mode="bilinear")
        anomaly_map = self.blur(anomaly_map)
        return anomaly_map
