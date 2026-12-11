"""Weight-Space Programmed Dual-Paradigm Exact-Topology Scattering & Deformable CNN for MNIST.

A pure PyTorch ConvNet whose weights are written directly from first principles:
  1. `AnalyticalMomentSTN`: 2nd-order central-moment deskewing Spatial Transformer.
  2. `conv_edge` (5x5): 8 signed Derivative-of-Gaussian directional edges + 1 ink.
  3. `ExactTopologicalLayer`: zero-parameter exact topology via:
     - Multi-threshold (0.18, 0.42, 0.65) 4-connected recurrent border flood-fill
       for strictly enclosed topological holes (cannot leak diagonally through
       thin strokes; captures tight thick loops).
     - Exact infinite-range 8-direction visibility (4 cardinal via `torch.cummax`
       + 4 diagonal) for directional open cavities.
  4. Branch 1 (Deformable Topological Pyramid): Shared-weight 4-level quadratic
     spring-deformable spatial pyramid (1x1, 2x2, 3x3, 4x4 with 5x5 shifts)
     using Excitatory-Inhibitory off-stroke prototype filters on Raw + STN streams.
  5. Branch 2 (Multi-Scale Analytical Wavelet Scattering + LCN-HOG + CMSM Subspaces):
     2-layer complex Morlet wavelet scattering + 12-bin Local-Contrast-Normalized
     HOG + ExactTopologicalLayer across 7x7 & 4x4 scales, projected onto per-class
     unwhitened & Soft-ZCA whitened affine PCA subspaces computed in closed form
     solely from synthetic geometric digits.
  6. Confidence-Calibrated LogSoftmax Fusion combining both paradigms.

Zero gradient descent. Zero optimizers. Zero training data.
"""

from __future__ import annotations

import math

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
    """Zero-parameter exact 4-connected topological hole & 8-direction open-cavity extractor."""

    def __init__(
        self,
        flood_steps: int = 24,
        diag_steps: int = 24,
        thresholds: tuple[float, ...] = (0.18, 0.42, 0.65),
    ) -> None:
        super().__init__()
        self.flood_steps = flood_steps
        self.diag_steps = diag_steps
        self.thresholds = thresholds

    def _flood_fill_4conn(self, dark: torch.Tensor) -> torch.Tensor:
        outside = torch.zeros_like(dark)
        outside[:, :, 0, :] = dark[:, :, 0, :]
        outside[:, :, -1, :] = dark[:, :, -1, :]
        outside[:, :, :, 0] = dark[:, :, :, 0]
        outside[:, :, :, -1] = dark[:, :, :, -1]
        for _ in range(self.flood_steps):
            up = F.pad(outside[:, :, :-1, :], (0, 0, 1, 0))
            dn = F.pad(outside[:, :, 1:, :], (0, 0, 0, 1))
            lt = F.pad(outside[:, :, :, :-1], (1, 0, 0, 0))
            rt = F.pad(outside[:, :, :, 1:], (0, 1, 0, 0))
            dil = torch.maximum(
                outside, torch.maximum(torch.maximum(up, dn), torch.maximum(lt, rt))
            )
            outside = dil * dark
        return outside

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
        hole = torch.zeros_like(x)
        w = 1.0 / len(self.thresholds)
        for thresh in self.thresholds:
            dark = (x < thresh).to(x.dtype)
            outside = self._flood_fill_4conn(dark)
            hole = hole + w * dark * (1.0 - outside)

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


def _make_gabor_bank(
    ksize: int, sigma: float, lambd: float, n_ori: int = 8, gamma: float = 0.85
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytical zero-mean complex Morlet/Gabor wavelet filter bank."""
    half = ksize // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    wr = np.zeros((n_ori, 1, ksize, ksize), dtype=np.float32)
    wi = np.zeros((n_ori, 1, ksize, ksize), dtype=np.float32)
    for k in range(n_ori):
        theta = k * math.pi / n_ori
        x_t = xx * math.cos(theta) + yy * math.sin(theta)
        y_t = -xx * math.sin(theta) + yy * math.cos(theta)
        env = np.exp(-(x_t**2 + (gamma * y_t) ** 2) / (2.0 * sigma**2))
        phase = 2.0 * math.pi * x_t / lambd
        real = env * np.cos(phase)
        imag = env * np.sin(phase)
        real = real - (real.sum() / env.sum()) * env
        imag = imag - (imag.sum() / env.sum()) * env
        norm = np.sqrt((real**2 + imag**2).sum())
        wr[k, 0] = real / max(norm, 1e-6)
        wi[k, 0] = imag / max(norm, 1e-6)
    return torch.from_numpy(wr), torch.from_numpy(wi)


def _make_gaussian_kernel(ksize: int, sigma: float) -> torch.Tensor:
    half = ksize // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    g = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return torch.from_numpy(g / g.sum())[None, None, :, :]


class AnalyticalScatteringHOG(nn.Module):
    """Multi-scale 2-layer Morlet wavelet scattering + 12-bin LCN-HOG feature extractor."""

    def __init__(self, n_ori: int = 8) -> None:
        super().__init__()
        self.n_ori = n_ori
        w1r, w1i = _make_gabor_bank(5, sigma=1.1, lambd=3.6, n_ori=n_ori)
        w2r, w2i = _make_gabor_bank(9, sigma=2.1, lambd=6.8, n_ori=n_ori)
        w3r, w3i = _make_gabor_bank(5, sigma=1.2, lambd=4.0, n_ori=n_ori)
        self.register_buffer("w1r", w1r)
        self.register_buffer("w1i", w1i)
        self.register_buffer("w2r", w2r)
        self.register_buffer("w2i", w2i)
        self.register_buffer("w3r", w3r)
        self.register_buffer("w3i", w3i)
        self.register_buffer("g_pool7", _make_gaussian_kernel(7, sigma=1.6))
        self.register_buffer("g_pool5", _make_gaussian_kernel(5, sigma=1.1))
        self.register_buffer("g_lcn", _make_gaussian_kernel(5, sigma=1.5))

        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3) / 8.0
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3) / 8.0
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        angles = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / 12.0), 12)
        self.register_buffer("hog_cos", torch.cos(angles).view(1, 12, 1, 1))
        self.register_buffer("hog_sin", torch.sin(angles).view(1, 12, 1, 1))

    def _cmod(self, x: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor, pad: int) -> torch.Tensor:
        r = F.conv2d(x, wr, padding=pad)
        i = F.conv2d(x, wi, padding=pad)
        return torch.sqrt(r * r + i * i + 1e-8)

    def _lowpass(self, x: torch.Tensor, g: torch.Tensor, stride: int = 4) -> torch.Tensor:
        c = x.shape[1]
        pad = g.shape[-1] // 2
        return F.conv2d(x, g.expand(c, 1, -1, -1), stride=stride, padding=pad, groups=c)

    def _lcn(self, feat: torch.Tensor, eps: float = 0.04) -> torch.Tensor:
        e2 = (feat * feat).sum(dim=1, keepdim=True)
        return feat / torch.sqrt(F.conv2d(e2, self.g_lcn, padding=2) + eps)

    def forward(
        self, x: torch.Tensor, dog_act: torch.Tensor, topo_full: torch.Tensor
    ) -> torch.Tensor:
        """Compute multi-scale (7x7 + 4x4) scattering + LCN-HOG reusing precomputed DoG & topo."""
        s0 = self._lowpass(x, self.g_pool7, stride=4)
        s_dog7 = self._lowpass(dog_act, self.g_pool7, stride=4)
        u1_fine = self._cmod(x, self.w1r, self.w1i, pad=2)
        u1_med = self._cmod(x, self.w2r, self.w2i, pad=4)
        s1_fine7 = self._lowpass(u1_fine, self.g_pool7, stride=4)
        s1_med7 = self._lowpass(u1_med, self.g_pool7, stride=4)

        u1_ds = self._lowpass(u1_fine, self.g_pool5, stride=2)
        b, c1, h1, w1 = u1_ds.shape
        u2 = self._cmod(u1_ds.reshape(b * c1, 1, h1, w1), self.w3r, self.w3i, pad=2).reshape(
            b, c1 * self.n_ori, h1, w1
        )
        s2_7 = self._lowpass(u2, self.g_pool5, stride=2)
        s_topo7 = self._lowpass(topo_full, self.g_pool7, stride=4) * 0.95

        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        proj = F.relu(gx * self.hog_cos + gy * self.hog_sin)
        hog7 = self._lcn(self._lowpass(proj, self.g_pool7, stride=4), eps=0.04) * 0.65

        f7 = torch.cat([s0, s_dog7 * 0.85, s1_fine7, s1_med7, s2_7, s_topo7], dim=1)
        f4 = F.avg_pool2d(f7, kernel_size=2, stride=2, ceil_mode=True)
        f7 = torch.sqrt(f7.clamp_min(0.0) + 1e-6) - 1e-3
        f4 = torch.sqrt(f4.clamp_min(0.0) + 1e-6) - 1e-3
        return torch.cat([f7.flatten(1), f4.flatten(1) * 0.85, hog7.flatten(1)], dim=1)


class WSPMnistNet(nn.Module):
    """Dual-Paradigm Exact-Topology Deformable-Pyramid + Scattering-CMSM CNN."""

    QUAD_COORDS = ((0, 7, 0, 7), (0, 7, 7, 14), (7, 14, 0, 7), (7, 14, 7, 14))
    GRID_3X3 = ((0, 5), (5, 9), (9, 14))
    GRID_4X4 = ((0, 4), (4, 7), (7, 10), (10, 14))

    def __init__(
        self,
        prototypes_per_digit: int,
        stn_prototypes_per_digit: int,
        num_orientations: int = 8,
        num_topo_channels: int = 9,
        scat_dim: int = 14046,
        scat_proj_dim: int = 1024,
        subspace_k: int = 85,
    ) -> None:
        super().__init__()
        self.num_orientations = num_orientations
        self.num_topo_channels = num_topo_channels
        self.in_features_l2 = num_orientations + 1 + num_topo_channels
        self.prototypes_per_digit = prototypes_per_digit
        self.stn_prototypes_per_digit = stn_prototypes_per_digit
        self.num_prototypes = 10 * prototypes_per_digit
        self.num_stn_prototypes = 10 * stn_prototypes_per_digit
        self.scat_dim = scat_dim
        self.scat_proj_dim = scat_proj_dim
        self.subspace_k = subspace_k

        c = self.in_features_l2

        # Analytical Moment-Deskew Spatial Transformer
        self.stn = AnalyticalMomentSTN(max_shear=0.55)

        # Shared Layer 1a: Directional edge & ink-presence detectors
        self.conv_edge = nn.Conv2d(1, num_orientations + 1, kernel_size=5, stride=1, padding=2)

        # Shared Layer 1b: Exact 4-connected multi-threshold hole + 8-dir cavity extractor
        self.topo = ExactTopologicalLayer(flood_steps=24, thresholds=(0.18, 0.42, 0.65))

        self.act1 = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)  # 28x28 -> 14x14

        # Branch 1: Shared-pyramid excitatory-inhibitory prototype tensors (Raw & STN)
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

        # Branch 1 dual-stream fusion (20 -> 10)
        self.fc = nn.Linear(20, 10)

        # Branch 2: Multi-Scale Analytical Morlet Wavelet Scattering + LCN-HOG + Dual PCA Subspaces
        self.scat = AnalyticalScatteringHOG(n_ori=num_orientations)
        self.scat_mu = nn.Parameter(torch.zeros(1, scat_dim))
        self.scat_proj = nn.Parameter(torch.zeros(scat_dim, scat_proj_dim))
        self.scat_scale_w = nn.Parameter(torch.ones(1, scat_proj_dim))

        # Unwhitened (p=0.0) & Soft-ZCA Whitened (p=0.30) per-class affine subspaces
        self.sub_mu_u = nn.Parameter(torch.zeros(10, scat_proj_dim))
        self.sub_U_u = nn.Parameter(torch.zeros(10, scat_proj_dim, subspace_k))
        self.sub_mu_w = nn.Parameter(torch.zeros(10, scat_proj_dim))
        self.sub_U_w = nn.Parameter(torch.zeros(10, scat_proj_dim, subspace_k))

        # Confidence-calibrated LogSoftmax fusion temperatures & weights
        self.register_buffer("fusion_params", torch.tensor([8.0, 5.0, 0.45, 0.55]))

    def extract_stream_bundle(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute shared Layer-1 features once for both Branch 1 (14x14) and Branch 2 (Scattering+HOG)."""
        dog_act = self.act1(self.conv_edge(x))
        topo_full = self.topo(x)
        h_pyr = torch.cat([self.pool1(dog_act), self.pool1(topo_full)], dim=1)
        phi_scat = self.scat(x, dog_act, topo_full)
        return h_pyr, phi_scat

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Layer 1 for Branch 1: 8 directional edges + 1 ink + 9 exact topo -> (B, 18, 14, 14)."""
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

    def _subspace_logits(
        self, z: torch.Tensor, mus: torch.Tensor, Us: torch.Tensor
    ) -> torch.Tensor:
        """Compute negative squared residual distance to each class's affine subspace."""
        # z: (B, Q), mus: (10, Q), Us: (10, Q, K)
        diff = z.unsqueeze(1) - mus.unsqueeze(0)  # (B, 10, Q)
        proj = torch.einsum("bcq,cqk->bck", diff, Us)  # (B, 10, K)
        res = (diff * diff).sum(dim=2) - (proj * proj).sum(dim=2)
        return -res

    @staticmethod
    def _znorm(t: torch.Tensor) -> torch.Tensor:
        return (t - t.mean(dim=1, keepdim=True)) / t.std(dim=1, keepdim=True).clamp_min(1e-6)

    def prototype_scores(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (raw_scores, stn_scores) for Branch 1 diagnostics."""
        h_raw = self.extract_features(x)
        h_stn = self.extract_features(self.stn(x))
        return (
            self._pyramid_match(h_raw, self.proto_weights_raw),
            self._pyramid_match(h_stn, self.proto_weights_stn),
        )

    def forward_all(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (fused_logits, raw_proto_scores, stn_proto_scores) in one pass."""
        x_stn = self.stn(x)
        h_raw, phi_raw = self.extract_stream_bundle(x)
        h_stn, phi_stn = self.extract_stream_bundle(x_stn)

        # Branch 1: Deformable Topological Pyramid
        scores_raw = self._pyramid_match(h_raw, self.proto_weights_raw)
        scores_stn = self._pyramid_match(h_stn, self.proto_weights_stn)
        best_raw = self.style_pool_raw(scores_raw.unsqueeze(1)).squeeze(1)
        best_stn = self.style_pool_stn(scores_stn.unsqueeze(1)).squeeze(1)
        logits_pyr = self.fc(torch.cat([best_raw, best_stn], dim=1))

        # Branch 2: Multi-Scale Scattering + LCN-HOG Dual PCA Subspaces
        phi = F.normalize(torch.cat([phi_raw, phi_stn], dim=1), dim=1)
        z_raw = (phi - self.scat_mu) @ self.scat_proj
        z_u = F.normalize(z_raw, dim=1)
        z_w = F.normalize(z_raw * self.scat_scale_w, dim=1)
        logits_u = self._subspace_logits(z_u, self.sub_mu_u, self.sub_U_u)
        logits_w = self._subspace_logits(z_w, self.sub_mu_w, self.sub_U_w)

        # Confidence-calibrated LogSoftmax Fusion
        t1, t2, wu, ww = self.fusion_params
        fused = (
            F.log_softmax(self._znorm(logits_pyr) * t1, dim=1)
            + wu * F.log_softmax(self._znorm(logits_u) * t2, dim=1)
            + ww * F.log_softmax(self._znorm(logits_w) * t2, dim=1)
        )
        return fused, scores_raw, scores_stn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused, _, _ = self.forward_all(x)
        return fused
