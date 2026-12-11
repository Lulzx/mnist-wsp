"""Weight-Space Programmed 3-Level Spatial Pyramid Deformable CNN for MNIST.

A pure PyTorch ConvNet whose weights are written directly from first-principles
signal processing (Derivative-of-Gaussian directional edge filters) and
parametric human digit geometry — zero gradient descent, zero optimizers,
and zero training data.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WSPMnistNet(nn.Module):
    """3-Level Spatial Pyramid Deformable CNN with hand-authored weights.

    Architecture:
        1. `conv1` (1 -> 9, 5x5) + `Hardtanh(0, 1)` + `MaxPool2d(3, s=2, p=1)`:
           8 signed directional edge detectors (0°..315° in 45° steps) + 1 ink-
           presence detector, pooled to 14x14 with local shift tolerance.
        2. Multi-scale Deformable Prototype Matching (all weights pre-scaled so
           `forward()` simply sums the 3 pyramid levels):
           - Level 1 (Global 1x1): `conv_g` (14x14, pad=1 -> 3x3 global shift).
           - Level 2 (Quadrants 2x2): 4 `Conv2d`s (`7x7` each) searching independent
             3x3 local neighborhoods (+/- 2 px elastic deformation per quadrant).
           - Level 3 (Local Parts 3x3): 9 `Conv2d`s (`5x5`/`4x5`/`4x4`) searching
             independent 3x3 local neighborhoods (+/- 2 px fine part elasticity).
        3. `style_pool` (`MaxPool1d(K, s=K)`):
           Maxout across each digit's K style/pose prototypes to select the
           best-matching writing style for each digit 0..9.
        4. `fc` (`Linear(10, 10)`):
           Final 10-class linear readout (initialized to identity).
    """

    GRID_3X3 = ((0, 5), (5, 9), (9, 14))

    def __init__(self, prototypes_per_digit: int, num_orientations: int = 8) -> None:
        super().__init__()
        self.num_orientations = num_orientations
        self.in_features_l2 = num_orientations + 1
        self.prototypes_per_digit = prototypes_per_digit
        self.num_prototypes = 10 * prototypes_per_digit

        c = self.in_features_l2
        n = self.num_prototypes

        # Layer 1: Directional edge & ink-presence detectors
        self.conv1 = nn.Conv2d(1, c, kernel_size=5, stride=1, padding=2)
        self.act1 = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)  # 28x28 -> 14x14

        # Level 1: Global whole-digit matching (14x14, pad=1 -> 3x3 shifts)
        self.conv_g = nn.Conv2d(c, n, kernel_size=14, stride=1, padding=1)

        # Level 2: 2x2 Quadrant deformable parts (7x7 each)
        self.conv_2x2 = nn.ModuleList(
            [nn.Conv2d(c, n, kernel_size=7, stride=1, padding=0) for _ in range(4)]
        )

        # Level 3: 3x3 Fine deformable parts
        self.conv_3x3 = nn.ModuleList(
            [
                nn.Conv2d(c, n, kernel_size=(r1 - r0, c1 - c0), stride=1, padding=0)
                for r0, r1 in self.GRID_3X3
                for c0, c1 in self.GRID_3X3
            ]
        )

        self.gpool = nn.AdaptiveMaxPool2d((1, 1))
        self.style_pool = nn.MaxPool1d(
            kernel_size=prototypes_per_digit, stride=prototypes_per_digit
        )
        self.fc = nn.Linear(10, 10)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Layer 1: 8 directional edges + ink presence, pooled to 14x14."""
        return self.pool1(self.act1(self.conv1(x)))

    def prototype_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Run 3-level deformable pyramid matching for all 10*K prototypes."""
        h = self.extract_features(x)  # (B, 9, 14, 14)

        # Level 1: Global
        scores = self.gpool(self.conv_g(h)).flatten(1)

        # Padded feature map (16x16) so every local part searches a 3x3 shift window
        hp = F.pad(h, (1, 1, 1, 1))

        # Level 2: 2x2 Quadrants
        q_slices = [(0, 9, 0, 9), (0, 9, 7, 16), (7, 16, 0, 9), (7, 16, 7, 16)]
        for conv_q, (r0, r1, c0, c1) in zip(self.conv_2x2, q_slices):
            scores = scores + self.gpool(conv_q(hp[:, :, r0:r1, c0:c1])).flatten(1)

        # Level 3: 3x3 Fine local parts
        idx = 0
        for r0, r1 in self.GRID_3X3:
            for c0, c1 in self.GRID_3X3:
                scores = scores + self.gpool(
                    self.conv_3x3[idx](hp[:, :, r0 : r1 + 2, c0 : c1 + 2])
                ).flatten(1)
                idx += 1

        return scores

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.prototype_scores(x)  # (B, 10*K)
        best_per_digit = self.style_pool(scores.unsqueeze(1)).squeeze(1)  # (B, 10)
        return self.fc(best_per_digit)
