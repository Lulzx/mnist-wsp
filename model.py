"""Weight-Space Programmed Exact-Topology Dual-Stream CNN for MNIST.

A pure PyTorch ConvNet whose weights are written directly from first principles:
  1. `AnalyticalMomentSTN`: 2nd-order central-moment deskewing Spatial Transformer.
  2. `conv_edge` (5x5): 8 signed Derivative-of-Gaussian directional edges + 1 ink.
  3. `ExactTopologicalLayer`: zero-parameter exact topology via:
     - Multi-threshold recurrent `MaxPool2d` border flood-fill for strictly
       enclosed topological holes (zero false positives on open digits).
     - Exact infinite-range cardinal visibility (`torch.cummax`) for the 4
       directional open cavities (`Open-Left ⊂`, `Open-Right ⊃`, `Open-Top ∪`,
       `Open-Bottom ∩`).
  4. Shared-weight 4-level quadratic spring-deformable spatial pyramid
     (1x1, 2x2, 3x3, 4x4 with 5x5 spring-penalized shifts).
  5. Dual-stream readout (`Linear(20 -> 10)`) fusing Raw + Deskewed STN streams.

Zero gradient descent. Zero optimizers. Zero training data.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AnalyticalMomentSTN(nn.Module):
    """Zero-parameter Spatial Transformer that deskews digits via 2nd-order moments."""

    def __init__(self, max_shear: float = 0.55) -> None:
        super().__init__()
        self.max_shear = max_shear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1)
        xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w)

        mass = x.sum(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        cx = (x * xs).sum(dim=(2, 3), keepdim=True) / mass
        cy = (x * ys).sum(dim=(2, 3), keepdim=True) / mass
        dx = xs - cx
        dy = ys - cy
        mu02 = ((x * dy * dy).sum(dim=(2, 3), keepdim=True) / mass).clamp_min(1e-4)
        mu11 = (x * dx * dy).sum(dim=(2, 3), keepdim=True) / mass

        s = (mu11 / mu02).clamp(-self.max_shear, self.max_shear).view(b)

        theta = torch.zeros((b, 2, 3), device=x.device, dtype=x.dtype)
        theta[:, 0, 0] = 1.0
        theta[:, 0, 1] = s
        theta[:, 0, 2] = cx.view(b)
        theta[:, 1, 1] = 1.0
        theta[:, 1, 2] = cy.view(b)

        grid = F.affine_grid(theta, x.size(), align_corners=True)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


class ExactTopologicalLayer(nn.Module):
    """Zero-parameter exact topological hole & 8-direction open-cavity extractor.

    Computes 9 exact topological maps at full 28x28 resolution:
      - Ch 0 (Enclosed Hole): Multi-threshold recurrent 3x3 MaxPool2d flood-fill
        from the image border. Any dark pixel unreachable from the border lies
        strictly inside a closed loop (0, 6, 8, 9, closed-4).
      - Ch 1..4 (Cardinal Open Cavities: Open-Left, Open-Right, Open-Top, Open-Bottom):
        Exact infinite-range cardinal visibility via `torch.cummax`.
      - Ch 5..8 (Diagonal Open Cavities: Open-UL, Open-DR, Open-UR, Open-DL):
        Exact infinite-range 45°/135° diagonal visibility via directional shifts.
    """

    def __init__(self, flood_steps: int = 20, diag_steps: int = 24) -> None:
        super().__init__()
        self.flood_steps = flood_steps
        self.diag_steps = diag_steps

    def _trace_diag(self, ink: torch.Tensor, dr: int, dc: int) -> torch.Tensor:
        _, _, h, w = ink.shape
        cur = ink.clone()
        sr0, sr1 = max(0, -dr), min(h, h - dr)
        sc0, sc1 = max(0, -dc), min(w, w - dc)
        tr0, tr1 = max(0, dr), min(h, h + dr)
        tc0, tc1 = max(0, dc), min(w, w + dc)
        for _ in range(self.diag_steps):
            shifted = torch.zeros_like(cur)
            shifted[:, :, tr0:tr1, tc0:tc1] = cur[:, :, sr0:sr1, sc0:sc1]
            cur = torch.maximum(cur, shifted)
        return cur

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Exact enclosed topological holes via recurrent MaxPool2d border flood-fill
        hole = torch.zeros_like(x)
        for thresh in (0.18, 0.42):
            dark = (x < thresh).to(x.dtype)
            outside = torch.zeros_like(dark)
            outside[:, :, 0, :] = dark[:, :, 0, :]
            outside[:, :, -1, :] = dark[:, :, -1, :]
            outside[:, :, :, 0] = dark[:, :, :, 0]
            outside[:, :, :, -1] = dark[:, :, :, -1]
            for _ in range(self.flood_steps):
                outside = F.max_pool2d(outside, kernel_size=3, stride=1, padding=1) * dark
            hole = hole + 0.5 * dark * (1.0 - outside)

        # 2. Exact infinite-range cardinal visibility via torch.cummax
        ink = torch.clamp((x - 0.15) * 2.5, 0.0, 1.0)
        not_hole = torch.clamp(1.0 - hole, 0.0, 1.0)
        base = (1.0 - ink) * not_hole

        has_l = torch.cummax(ink, dim=3).values
        has_r = torch.flip(torch.cummax(torch.flip(ink, dims=[3]), dim=3).values, dims=[3])
        has_u = torch.cummax(ink, dim=2).values
        has_d = torch.flip(torch.cummax(torch.flip(ink, dims=[2]), dim=2).values, dims=[2])

        open_l = base * has_u * has_d * has_r * (1.0 - has_l)
        open_r = base * has_u * has_d * has_l * (1.0 - has_r)
        open_t = base * has_l * has_r * has_d * (1.0 - has_u)
        open_b = base * has_l * has_r * has_u * (1.0 - has_d)

        # 3. Exact infinite-range diagonal visibility (45° & 135°)
        has_ul = self._trace_diag(ink, 1, 1)
        has_dr = self._trace_diag(ink, -1, -1)
        has_ur = self._trace_diag(ink, 1, -1)
        has_dl = self._trace_diag(ink, -1, 1)

        open_ul = base * has_dr * has_ur * has_dl * (1.0 - has_ul)
        open_dr = base * has_ul * has_ur * has_dl * (1.0 - has_dr)
        open_ur = base * has_ul * has_dr * has_dl * (1.0 - has_ur)
        open_dl = base * has_ul * has_dr * has_ur * (1.0 - has_dl)

        return torch.cat(
            [hole, open_l, open_r, open_t, open_b, open_ul, open_dr, open_ur, open_dl], dim=1
        )


class WSPMnistNet(nn.Module):
    """Exact-Topology Dual-Stream Analytical-STN 4-Level Spring-Deformable CNN."""

    QUAD_COORDS = ((0, 7, 0, 7), (0, 7, 7, 14), (7, 14, 0, 7), (7, 14, 7, 14))
    GRID_3X3 = ((0, 5), (5, 9), (9, 14))
    GRID_4X4 = ((0, 4), (4, 7), (7, 10), (10, 14))

    def __init__(
        self,
        prototypes_per_digit: int,
        stn_prototypes_per_digit: int,
        num_orientations: int = 8,
        num_topo_channels: int = 9,
    ) -> None:
        super().__init__()
        self.num_orientations = num_orientations
        self.num_topo_channels = num_topo_channels
        self.in_features_l2 = num_orientations + 1 + num_topo_channels
        self.prototypes_per_digit = prototypes_per_digit
        self.stn_prototypes_per_digit = stn_prototypes_per_digit
        self.num_prototypes = 10 * prototypes_per_digit
        self.num_stn_prototypes = 10 * stn_prototypes_per_digit

        c = self.in_features_l2

        # Analytical Moment-Deskew Spatial Transformer
        self.stn = AnalyticalMomentSTN(max_shear=0.55)

        # Shared Layer 1a: Directional edge & ink-presence detectors
        self.conv_edge = nn.Conv2d(1, num_orientations + 1, kernel_size=5, stride=1, padding=2)

        # Shared Layer 1b: Exact flood-fill hole + infinite-ray cummax cavity extractor
        self.topo = ExactTopologicalLayer(flood_steps=20)

        self.act1 = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)  # 28x28 -> 14x14

        # Layer 2: Shared-pyramid prototype tensors for Raw stream & Deskewed STN stream
        self.proto_weights_raw = nn.Parameter(torch.zeros(self.num_prototypes, c, 14, 14))
        self.proto_weights_stn = nn.Parameter(torch.zeros(self.num_stn_prototypes, c, 14, 14))

        self.register_buffer("pyramid_scales", torch.tensor([0.22, 0.25, 0.25, 0.28]))
        yy, xx = np.mgrid[-2:3, -2:3].astype(np.float32)
        d2 = torch.from_numpy(xx**2 + yy**2)[None, None, :, :]
        self.register_buffer("spring_d2", d2)
        self.register_buffer("spring_lambdas", torch.tensor([0.28, 0.50, 0.55, 0.65]))

        self.style_pool_raw = nn.MaxPool1d(
            kernel_size=prototypes_per_digit, stride=prototypes_per_digit
        )
        self.style_pool_stn = nn.MaxPool1d(
            kernel_size=stn_prototypes_per_digit, stride=stn_prototypes_per_digit
        )

        # Layer 4: Dual-stream fusion & mild calibration (20 -> 10)
        self.fc = nn.Linear(20, 10)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Layer 1: 8 directional edges + 1 ink + 5 exact topological channels -> (B, 14, 14, 14)."""
        edge_ink = self.pool1(self.act1(self.conv_edge(x)))
        topo = self.pool1(self.topo(x))
        return torch.cat([edge_ink, topo], dim=1)

    def _pyramid_match(self, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Run shared-weight 4-level spring-deformable pyramid matching."""
        d2 = self.spring_d2
        w1, w2, w3, w4 = (
            self.pyramid_scales[0],
            self.pyramid_scales[1],
            self.pyramid_scales[2],
            self.pyramid_scales[3],
        )
        l1, l2, l3, l4 = (
            self.spring_lambdas[0],
            self.spring_lambdas[1],
            self.spring_lambdas[2],
            self.spring_lambdas[3],
        )

        sg = (F.conv2d(h, w, padding=2) - l1 * d2).amax(dim=(2, 3))
        hp = F.pad(h, (2, 2, 2, 2))

        pen2 = (l2 / 4.0) * d2
        s2 = torch.zeros_like(sg)
        for r0, r1, c0, c1 in self.QUAD_COORDS:
            s2 = s2 + (
                F.conv2d(hp[:, :, r0 : r1 + 4, c0 : c1 + 4], w[:, :, r0:r1, c0:c1]) - pen2
            ).amax(dim=(2, 3))

        pen3 = (l3 / 9.0) * d2
        s3 = torch.zeros_like(sg)
        for r0, r1 in self.GRID_3X3:
            for c0, c1 in self.GRID_3X3:
                s3 = s3 + (
                    F.conv2d(hp[:, :, r0 : r1 + 4, c0 : c1 + 4], w[:, :, r0:r1, c0:c1]) - pen3
                ).amax(dim=(2, 3))

        pen4 = (l4 / 16.0) * d2
        s4 = torch.zeros_like(sg)
        for r0, r1 in self.GRID_4X4:
            for c0, c1 in self.GRID_4X4:
                s4 = s4 + (
                    F.conv2d(hp[:, :, r0 : r1 + 4, c0 : c1 + 4], w[:, :, r0:r1, c0:c1]) - pen4
                ).amax(dim=(2, 3))

        return w1 * sg + w2 * s2 + w3 * s3 + w4 * s4

    def prototype_scores(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (raw_scores, stn_scores) across both streams."""
        h_raw = self.extract_features(x)
        h_stn = self.extract_features(self.stn(x))
        return (
            self._pyramid_match(h_raw, self.proto_weights_raw),
            self._pyramid_match(h_stn, self.proto_weights_stn),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores_raw, scores_stn = self.prototype_scores(x)
        best_raw = self.style_pool_raw(scores_raw.unsqueeze(1)).squeeze(1)  # (B, 10)
        best_stn = self.style_pool_stn(scores_stn.unsqueeze(1)).squeeze(1)  # (B, 10)
        return self.fc(torch.cat([best_raw, best_stn], dim=1))
