"""ADAPTADO

Arquitectura
------------
Cada sensor tiene su propio encoder SOLO en las primeras etapas (bajo nivel:
texturas, bordes). A mitad del encoder (etapa 3, 1/8 de la resolución) los dos
mapas se fusionan UNA vez, y las etapas profundas (4 y 5, alto nivel) son
COMPARTIDAS: un solo camino procesa la información ya fusionada.

    S1 ---> encoder A (etapas 0-3) --+
                                     +-- fusión (cat + conv 1x1) en cada escala 0-3
    S2 ---> encoder B (etapas 0-3) --+          |
                                                v  (escala 3, 1/8)
                                   etapas 4 y 5 COMPARTIDAS (layer3, layer4 de ResNet)
                                                |
                     [g0, g1, g2, g3, g4, g5] -> UnetDecoder -> cabeza -> (N, C, H, W)

Diferencia con dual_encoder_unet.py (la "tardía" del repositorio): allí los dos
encoders son COMPLETOS (hasta la etapa 5) y se fusionan en todas las escalas.
Aquí las etapas profundas no se duplican: hay un único camino de alto nivel.
Las escalas 0-2 también se combinan (cat + 1x1) porque el decoder U-Net necesita
un solo mapa por escala para sus conexiones de salto (skip connections).

Se reutilizan ScaleFusion, UnetDecoder y SegmentationHead tal como los usa
dual_encoder_unet.py, sin modificar ese archivo. Los pesos ImageNet se aplican
a los dos encoders de bajo nivel y a las etapas compartidas.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
from segmentation_models_pytorch.encoders import get_encoder

from sar_optical_fusion.data.dataset import N_CLASSES
from sar_optical_fusion.models.dual_encoder_unet import ScaleFusion

FUSION_DEPTH = 3  # etapa donde se fusionan los dos sensores (1/8 de la resolución)


class IntermediateFusionUnet(nn.Module):
    """U-Net con dos encoders de bajo nivel y etapas profundas compartidas."""

    def __init__(
        self,
        encoder_name: str = "resnet18",
        encoder_weights: str | None = "imagenet",
        in_channels_a: int = 2,
        in_channels_b: int = 11,
        n_classes: int = N_CLASSES,
        decoder_channels: tuple[int, ...] = (256, 128, 64, 32, 16),
        input_projection_channels: int = 8,
    ) -> None:
        super().__init__()

        # Encoders de bajo nivel, uno por sensor (solo hasta la etapa 3)
        self.encoder_a = get_encoder(name=encoder_name, in_channels=in_channels_a,
                                     depth=FUSION_DEPTH, weights=encoder_weights)
        self.encoder_b = get_encoder(name=encoder_name, in_channels=in_channels_b,
                                     depth=FUSION_DEPTH, weights=encoder_weights)

        # Etapas profundas compartidas: layer3 y layer4 de un ResNet completo
        encoder_completo = get_encoder(name=encoder_name, in_channels=3,
                                       depth=5, weights=encoder_weights)
        self.shared_layer3 = encoder_completo.layer3
        self.shared_layer4 = encoder_completo.layer4
        canales_completos = encoder_completo.out_channels  # ej. (3, 64, 64, 128, 256, 512)
        del encoder_completo

        a_channels = self.encoder_a.out_channels  # ej. (2, 64, 64, 128)
        b_channels = self.encoder_b.out_channels  # ej. (11, 64, 64, 128)
        assert a_channels[1:] == b_channels[1:], (
            f"Las escalas de los encoders deben coincidir: A={a_channels[1:]} vs B={b_channels[1:]}"
        )

        # Escala 0 (entrada cruda): llevar ambos sensores al mismo número de canales
        self.proj_a_in = nn.Conv2d(a_channels[0], input_projection_channels, kernel_size=1, bias=False)
        self.proj_b_in = nn.Conv2d(b_channels[0], input_projection_channels, kernel_size=1, bias=False)

        # Fusión en las escalas 0..3 (la 3 es el punto de fusión intermedia)
        fused_low = (input_projection_channels,) + tuple(a_channels[1:])
        self.fuse = nn.ModuleList([ScaleFusion(c) for c in fused_low])

        # Canales que ve el decoder: escalas 0-3 fusionadas + 4-5 compartidas
        encoder_channels = fused_low + tuple(canales_completos[FUSION_DEPTH + 1:])

        self.decoder = UnetDecoder(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
            n_blocks=5,
            use_norm="batchnorm",
            add_center_block=False,
            attention_type=None,
        )
        self.segmentation_head = SegmentationHead(
            in_channels=decoder_channels[-1],
            out_channels=n_classes,
            activation=None,
            kernel_size=3,
        )

    def forward(self, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        feats_a = list(self.encoder_a(s1))   # [entrada, 1/2, 1/4, 1/8]
        feats_b = list(self.encoder_b(s2))
        feats_a[0] = self.proj_a_in(feats_a[0])
        feats_b[0] = self.proj_b_in(feats_b[0])

        fused = [self.fuse[i](feats_a[i], feats_b[i]) for i in range(len(feats_a))]

        # Etapas profundas compartidas a partir de la fusión intermedia (escala 3)
        f4 = self.shared_layer3(fused[-1])   # 1/16
        f5 = self.shared_layer4(f4)          # 1/32

        decoder_out = self.decoder(fused + [f4, f5])
        return self.segmentation_head(decoder_out)


def build_intermediate_fusion_unet(
    encoder_name: str = "resnet18",
    encoder_weights: str | None = "imagenet",
    in_channels_a: int = 2,
    in_channels_b: int = 11,
    n_classes: int = N_CLASSES,
) -> IntermediateFusionUnet:
    """Constructor al estilo de build_dual_encoder_unet()."""
    return IntermediateFusionUnet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels_a=in_channels_a,
        in_channels_b=in_channels_b,
        n_classes=n_classes,
    )
