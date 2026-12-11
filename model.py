"""Weight-Space Programmed Topological 3-Level Spatial Pyramid CNN for MNIST.

A pure PyTorch ConvNet whose weights are written directly from first-principles
signal processing (Derivative-of-Gaussian directional edge filters), analytical
topology (2-layer logical-AND ray gates for enclosed holes & directional open
cavities), and parametric human digit geometry — zero gradient descent, zero
optimizers, and zero training data.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WSPMnistNet(nn.Module):
    """Topological 3-Level Spatial Pyramid Deformable CNN with hand-authored weights.

    Architecture:
        1a. `conv_edge` (1 -> 9, 5x5) + `Hardtanh(0, 1)` + `MaxPool2d(3, s=2, p=1)`:
            8 signed directional edge detectors (0°..315° in 45° steps) + 1 ink-
            presence detector, pooled to 14x14.
        1b. `conv_ray` (1 -> 9, 17x17) + `Hardtanh(0, 1)` -> `conv_topo` (9 -> 5, 1x1)
            + `Hardtanh(0, 1)` + `MaxPool2d(3, s=2, p=1)`:
            2-layer analytical logical-AND gate network that detects:
              - Ch 0: Enclosed topological holes (0, 6, 8, 9, closed-4)
              - Ch 1: Open-left cavities (3, top of 2, bottom of 5, 7)
              - Ch 2: Open-right cavities (top of 5, bottom of 2, top of 6)
              - Ch 3: Open-top cavities (open-4)
              - Ch 4: Open-bottom cavities
            Concatenated with 1a -> 14-channel feature map `(B, 14, 14, 14)`.
        2. Shared-Weight 3-Level Deformable Spatial Pyramid (`proto_weights`):
            A single `(10*K, 14, 14, 14)` prototype weight tensor is evaluated at:
              - Level 1 (Global 1x1): full 14x14 conv with 3x3 global shift (`+/- 2 px`)
              - Level 2 (Quadrants 2x2): 4 `7x7` slices with independent 3x3 shifts
              - Level 3 (Fine Parts 3x3): 9 local slices with independent 3x3 shifts
            Sharing `proto_weights` across all 3 levels avoids 3x parameter redundancy.
        3. `style_pool` (`MaxPool1d(K, s=K)`):
            Maxout across each digit's K style/pose prototypes.
        4. `fc` (`Linear(10, 10)`):
            Mild hand-authored diagonal calibration / readout.
    """

    GRID_3X3 = ((0, 5), (5, 9), (9, 14))
    QUAD_COORDS = ((0, 7, 0, 7), (0, 7, 7, 14), (7, 14, 0, 7), (7, 14, 7, 14))
    QUAD_SLICES = ((0, 9, 0, 9), (0, 9, 7, 16), (7, 16, 0, 9), (7, 16, 7, 16))

    def __init__(
        self,
        prototypes_per_digit: int,
        num_orientations: int = 8,
        num_topo_channels: int = 5,
    ) -> None:
        super().__init__()
        self.num_orientations = num_orientations
        self.num_topo_channels = num_topo_channels
        self.in_features_l2 = num_orientations + 1 + num_topo_channels
        self.prototypes_per_digit = prototypes_per_digit
        self.num_prototypes = 10 * prototypes_per_digit

        c = self.in_features_l2
        n = self.num_prototypes

        # Layer 1a: Directional edge & ink-presence detectors
        self.conv_edge = nn.Conv2d(1, num_orientations + 1, kernel_size=5, stride=1, padding=2)

        # Layer 1b & 1c: 2-layer analytical topological hole & cavity detectors
        self.conv_ray = nn.Conv2d(1, 9, kernel_size=17, stride=1, padding=8)
        self.conv_topo = nn.Conv2d(9, num_topo_channels, kernel_size=1, stride=1, padding=0)

        self.act1 = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)  # 28x28 -> 14x14

        # Layer 2: Shared prototype kernels across all 3 deformable pyramid levels
        self.proto_weights = nn.Parameter(torch.zeros(n, c, 14, 14))
        self.register_buffer("pyramid_scales", torch.tensor([0.35, 0.35, 0.30]))

        self.gpool = nn.AdaptiveMaxPool2d((1, 1))
        self.style_pool = nn.MaxPool1d(
            kernel_size=prototypes_per_digit, stride=prototypes_per_digit
        )
        self.fc = nn.Linear(10, 10)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Layer 1: 8 directional edges + 1 ink + 5 topological channels -> (B, 14, 14, 14)."""
        edge_ink = self.pool1(self.act1(self.conv_edge(x)))
        rays = self.act1(self.conv_ray(x))
        topo = self.pool1(self.act1(self.conv_topo(rays)))
        return torch.cat([edge_ink, topo], dim=1)

    def prototype_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Run shared-weight 3-level deformable pyramid matching for all 10*K prototypes."""
        h = self.extract_features(x)  # (B, 14, 14, 14)
        w = self.proto_weights
        w_g, w_2x2, w_3x3 = self.pyramid_scales[0], self.pyramid_scales[1], self.pyramid_scales[2]

        # Level 1: Global 14x14 (3x3 shift)
        sg = self.gpool(F.conv2d(h, w, padding=1)).flatten(1)

        # Padded feature map (16x16) so every local part searches a 3x3 shift window
        hp = F.pad(h, (1, 1, 1, 1))

        # Level 2: 2x2 Quadrants
        s2 = torch.zeros_like(sg)
        for (r0, r1, c0, c1), (sr0, sr1, sc0, sc1) in zip(self.QUAD_COORDS, self.QUAD_SLICES):
            s2 = s2 + self.gpool(
                F.conv2d(hp[:, :, sr0:sr1, sc0:sc1], w[:, :, r0:r1, c0:c1])
            ).flatten(1)

        # Level 3: 3x3 Fine local parts
        s3 = torch.zeros_like(sg)
        for r0, r1 in self.GRID_3X3:
            for c0, c1 in self.GRID_3X3:
                s3 = s3 + self.gpool(
                    F.conv2d(hp[:, :, r0 : r1 + 2, c0 : c1 + 2], w[:, :, r0:r1, c0:c1])
                ).flatten(1)

        return w_g * sg + w_2x2 * s2 + w_3x3 * s3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.prototype_scores(x)  # (B, 10*K)
        best_per_digit = self.style_pool(scores.unsqueeze(1)).squeeze(1)  # (B, 10)
        return self.fc(best_per_digit)
