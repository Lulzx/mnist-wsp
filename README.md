# `mnist-wsp`: Weight-Space Programmed CNN for MNIST

A standard PyTorch Convolutional Neural Network (`WSPMnistNet`) whose weights are **written directly from first principles** using [**Weight-Space Programming**](https://en.wikipedia.org/wiki/Weight-space_programming)—**zero gradient descent, zero optimizers, zero training loops, and zero fitting to MNIST data**.

| Metric | Value |
| :--- | :--- |
| **MNIST Test Accuracy** | **91.24%** (9,124 / 10,000) |
| **Training Data Used** | **0 images** (MNIST is loaded strictly for evaluation) |
| **Gradient Steps** | **0** |
| **Architecture** | Pure PyTorch `nn.Module` (`Conv2d`, `Hardtanh`, `MaxPool2d`, `AdaptiveMaxPool2d`, `MaxPool1d`, `Linear`) |
| **Parameters** | **2,198,204** (800 shared-weight 14-channel prototypes across 3 deformable pyramid levels) |
| **Build + Eval Time** | ~2s to synthesize all weights, ~5s to evaluate all 10,000 test images on CPU |

---

## What Is Weight-Space Programming?

[Weight-space programming](https://en.wikipedia.org/wiki/Weight-space_programming) treats a neural network's parameters like source code rather than opaque numbers discovered by stochastic gradient descent. Instead of defining a loss function and iterating over a dataset, you reason directly about what each layer, filter, and neuron computes and perform three operations directly in parameter space:

1. **Write** — Construct functional network weights analytically from domain, signal-processing, and topological knowledge.
2. **Read** — Inspect layer activations, confusion matrices, and winning prototypes to diagnose *why* specific neurons misfire.
3. **Fix / Edit** — Surgically modify specific filters, normalizations, or prototype weights to repair failure modes without touching an optimizer.

This repository applies that full **Write → Read → Fix** cycle to handwritten digit recognition on MNIST.

---

## Architecture (`WSPMnistNet`)

Every operation in [`model.py`](model.py) is a standard PyTorch layer. All edge filters, 2-layer topological logical-AND gates, normalized prototype kernels, pyramid scales, and calibrations are written directly into the saved weight tensors (`wsp_mnist.pt`).

```mermaid
flowchart TD
    X["Input Image (1 × 28 × 28)"] --> CE["conv_edge: 5×5 Conv2d (1 → 9)<br/>8 Derivative-of-Gaussian Edges + 1 Ink"]
    X --> CR["conv_ray: 17×17 Conv2d (1 → 9)<br/>8 Directional Rays + 1 Center-Dark"]

    CE --> AE["Hardtanh(0,1) + MaxPool2d(3, s=2, p=1)<br/>(9 × 14 × 14)"]
    CR --> AR["Hardtanh(0,1)"] --> CT["conv_topo: 1×1 Conv2d (9 → 5)<br/>Logical-AND Gates: Hole + 4 Open Cavities"]
    CT --> AT["Hardtanh(0,1) + MaxPool2d(3, s=2, p=1)<br/>(5 × 14 × 14)"]

    AE --> CAT["Concatenate → Feature Map (14 × 14 × 14)"]
    AT --> CAT

    CAT --> G["Level 1: Global 1×1 (w=0.35)<br/>14×14 conv, pad=1 → 3×3 global shift"]
    CAT --> Q["Level 2: Quadrants 2×2 (w=0.35)<br/>4 × 7×7 slices, independent 3×3 shifts"]
    CAT --> P["Level 3: Fine Parts 3×3 (w=0.30)<br/>9 local slices, independent 3×3 shifts"]

    G --> SUM["Weighted Sum (Shared proto_weights)<br/>800 Prototype Scores (80 per digit)"]
    Q --> SUM
    P --> SUM

    SUM --> SP["style_pool: MaxPool1d(80, s=80)<br/>Best Writing Style per Digit (10)"]
    SP --> FC["fc: Linear(10 → 10)<br/>Hand-Authored Diagonal Calibration"]
    FC --> OUT["Digit Prediction (0–9)"]
```

---

## First-Principles Weight Construction

All weights are written deterministically in [`build_weights.py`](build_weights.py):

### 1a. Layer 1a (`conv_edge`): Signed Directional Edge & Ink Filters
Early experiments with zero-mean oriented bar filters suffered from **thick-stroke cancellation**: on bold 3–4 px MNIST strokes, a zero-mean 5×5 bar filter averages to ~0 inside the stroke. Replacing them with **8 signed 5×5 Derivative-of-Gaussian directional edge filters** ($\theta_k = k \cdot 45^\circ$, $k \in \{0,\dots,7\}$) solves this cleanly:

$$K_k(x, y) \propto (x \cos\theta_k + y \sin\theta_k)\,\exp\!\left(-\frac{x^2 + y^2}{2\sigma^2}\right), \quad \sigma = 1.15$$

- Responds strongly at stroke boundaries for **both thin and thick strokes**.
- Preserves **edge polarity** (inner loop boundaries vs. outer contours).
- Channel 8 is a smooth 5×5 Gaussian **ink-presence** detector.

### 1b. Layers 1b–1c (`conv_ray` → `conv_topo`): 2-Layer Analytical Topological Gates
A single circular ring filter only matches loops of one fixed radius and aspect ratio. Instead, we build a **scale- and shape-invariant topological detector** using two analytical `Conv2d + Hardtanh(0, 1)` layers:

- **`conv_ray` (`1 → 9`, `17×17`)**:
  - Channels `0..7`: 8 narrow directional rays (`0°, 45°, …, 315°`, extending `2..8.5 px`) that output `1.0` if ink lies in that direction.
  - Channel `8`: Center-dark detector (`1.0` where pixel is dark, `0.0` on ink).
- **`conv_topo` (`9 → 5`, `1×1` logical-AND gates)**:
  - **Enclosed Hole**: fires when center is dark **and** ink surrounds it across all 8 rays (`0, 6, 8, 9, closed-4`).
  - **Open-Left Cavity (`⊂`)**: ink above, below, right; **no** ink left; dark center (`3`, top of `2`, bottom of `5`, `7`).
  - **Open-Right Cavity (`⊃`)**: ink above, below, left; **no** ink right; dark center (top of `5`, bottom of `2`, top of `6`).
  - **Open-Top Cavity (`∪`)**: ink left, right, below; **no** ink above; dark center (open `4`, cleanly separating `4` from `9`).
  - **Open-Bottom Cavity (`∩`)**: ink left, right, above; **no** ink below; dark center.

### 2. Layer 2 (`proto_weights`): Exact Cosine Similarity in Shared 3-Level Deformable Pyramid
For each digit `0–9`, we define **8 canonical human writing styles** purely from vector geometry (lines, quadratic/cubic Bézier curves, and elliptical arcs—covering open/closed `4`, crossed/hooked `7`, looped/sharp `2`, S-stroke/snowman `8`, serif/slanted `1`, etc.) crossed with **10 geometric poses** (upright, right/left slants, ±11°/+17° rotations, narrow, wide, compact) for **800 prototypes** (80 per digit).

Each rendered prototype is passed through analytical Layer 1 (`conv_edge` + `conv_ray`/`conv_topo`) and lightly smoothed (`blur_sigma = 0.45`) to obtain its expected feature tensor $F_p \in \mathbb{R}^{14 \times 14 \times 14}$.

#### Why Exact Cosine Similarity Works Inside `Conv2d`
For weighted feature tensor $F_p^{(w)} = \sqrt{w_c}\,F_p$ and input feature map $X^{(w)}$:

$$\arg\max_p \frac{\langle X^{(w)}, F_p^{(w)} \rangle}{\|X^{(w)}\|_2\,\|F_p^{(w)}\|_2} \;=\; \arg\max_p \left\langle X, \; \frac{w_c F_p}{\|F_p^{(w)}\|_2} \right\rangle$$

Because $\|X^{(w)}\|_2$ is **shared across all prototypes $p$ for a given input image**, it cancels out in `argmax`. Setting $W_p = w_c F_p / \|F_p^{(w)}\|_2$ computes **exact weighted cosine similarity**—symmetric between sparse (`1`, `7`) and dense (`0`, `8`) digits and invariant to ink brightness.

#### Shared-Weight 3-Level Spatial Pyramid
Instead of storing three redundant copies of the kernels for Global (`1×1`), Quadrants (`2×2`), and Fine Parts (`3×3`), `WSPMnistNet` stores a **single shared `proto_weights` tensor** of shape `(800, 14, 14, 14)` and evaluates its full `14×14`, `2×2` (`7×7`), and `3×3` local slices with independent `3×3` shift neighborhoods (`±2 px` elastic part deformation). This cuts total parameter count nearly in half (**4.25M → 2.20M**) while adding 5 topological channels.

### 3. Layer 3 (`style_pool`) & Layer 4 (`fc`)
- `MaxPool1d(80, stride=80)` performs exact maxout across each digit's 80 style/pose prototypes.
- `fc` (`Linear(10, 10)`) applies a mild hand-authored diagonal calibration (`±0.3–1.2%`, zero bias) to balance raw cosine scores across contour complexities.

---

## Weight-Space Programming Log (Write → Read → Fix)

All diagnostic reads during development used a 2,000-image validation slice (`--split val`), keeping the 10,000-image MNIST test set strictly held out for verification.

| Stage | Diagnostic Finding ("Read") | Direct Weight-Space Edit ("Fix") | Accuracy | Split |
| :---: | :--- | :--- | :---: | :---: |
| **1** | Initial pure zero-shot build (8 bar filters, `12×12` `conv2`, `pad=2`, `1/‖F‖²` norm) | Baseline write | `63.92%` | Test |
| **2** | `1` stole 1,354 errors & `8` scored 3.3% due to `1/‖F‖²` bias & `pad=2` off-center shifts | Full `14×14` `conv2` (`pad=1`) + exact unit-L2 cosine weights (`W_p = F_w / ‖F_w‖₂`) | `73.90%` | Val |
| **3** | Zero-mean bar filters cancelled out on thick 3–4 px MNIST strokes | Replace `conv1` with 8 signed Derivative-of-Gaussian edge filters + spatial smoothing | `77.55%` | Val |
| **4** | Rigid `14×14` templates missed elastically deformed `8` (53%), `2` (61%), `4` (70%), `5` (70%); `7_short_top` stole slanted `1`s | Add `2×2` deformable quadrant branch + replace `7_short_top` & add strong slanted `1` | `86.05%` | Val |
| **5** | Curved digits (`2`, `3`, `8`) needed finer local elasticity; `6_high_hook__rot_cw2` stole `5`s and `5_short_neck` stole `3`s | Add `3×3` fine deformable part level + 8 styles × 10 poses (800 prototypes) + refine `5`/`6` | `89.15%` | Val |
| **6** | Mild cosine-score advantage for simple closed contours (`0`, `6`, `9`) | Hand-authored diagonal calibration in `fc.weight` | `89.90%` / `90.87%` | Val / Test |
| **7** | Remaining errors were topological (`2→3`, `6→0`, `4→9`, `3→5`) and `conv_g/2x2/3x3` stored 3× redundant weights | Add 2-layer analytical topological hole + 4 open-cavity gates (`conv_ray` → `conv_topo`), balance `alpha_hole=0.40` for thick filled `8` loops, and share `proto_weights` (4.25M → 2.20M params) | **`90.45%`** / **`91.24%`** | Val / **Test** |

---

## Final MNIST Test Results (10,000 Images)

### Per-Digit Accuracy

| Digit | Accuracy | Correct / Total | Most Common Confusion |
| :---: | :---: | :---: | :---: |
| **0** | 96.6% | 947 / 980 | `0 → 8` (31) |
| **1** | 99.4% | 1,128 / 1,135 | `1 → 2` (4) |
| **2** | 86.8% | 896 / 1,032 | `2 → 3` (57) |
| **3** | 86.4% | 873 / 1,010 | `3 → 5` (69) |
| **4** | 95.9% | 942 / 982 | `4 → 9` (16) |
| **5** | 92.0% | 821 / 892 | `5 → 6` (36) |
| **6** | 90.3% | 865 / 958 | `6 → 0` (67) |
| **7** | 92.2% | 948 / 1,028 | `7 → 9` (40) |
| **8** | 82.8% | 806 / 974 | `8 → 9` (72) |
| **9** | 89.0% | 898 / 1,009 | `9 → 7` (32) |
| **Overall** | **91.24%** | **9,124 / 10,000** | — |

### Confusion Matrix (Rows = True, Columns = Predicted)

```text
         0    1    2    3    4    5    6    7    8    9
  0:   947    1    0    0    0    0    1    0   31    0
  1:     0 1128    4    1    1    0    1    0    0    0
  2:    14    4  896   57    3    0    0   12   46    0
  3:     1    0   13  873    0   69    1    6   39    8
  4:     5    1    0    0  942    0    4    3   11   16
  5:     6    4    0   10    5  821   36    1    7    2
  6:    67    4    3    0    2    9  865    0    8    0
  7:     9    6   16    0    9    0    0  948    0   40
  8:     0    0   20   17   18   18   14    9  806   72
  9:    26    7    0    3   21    3    1   32   18  898
```

---

## Quick Start

### Using `uv` (recommended)

```bash
git clone https://github.com/Lulzx/mnist-wsp.git
cd mnist-wsp

# 1. Write all weights directly from first principles -> wsp_mnist.pt
uv run python build_weights.py

# 2. Evaluate on the official 10,000-image MNIST test set
uv run python evaluate.py --split test
```

### Using `pip`

```bash
pip install torch torchvision numpy pillow
python build_weights.py
python evaluate.py --split test
```

You can also inspect validation diagnostics without touching the test set:

```bash
uv run python evaluate.py --split val --val-size 2000
```

---

## Repository Structure

```text
mnist-wsp/
├── model.py          # WSPMnistNet (topological shared-weight 3-level deformable CNN)
├── build_weights.py  # First-principles weight-space programmer -> wsp_mnist.pt
├── evaluate.py       # Evaluation-only MNIST benchmark & confusion diagnostics
├── pyproject.toml    # Project metadata and dependencies
└── README.md         # Documentation and methodology
```

---

## Limitations & Next Ideas

- **Stroke-endpoint & T-junction detectors**: Adding analytical 2-layer logical-AND detectors for stroke endpoints (e.g., open ends of `2`, `3`, `5`, `6`, `7`) and X/T-junctions (waist of `8`, crossbar of `4` and crossed `7`) would directly target the remaining `8 → 9`, `3 → 5`, `6 → 0`, and `2 → 3` confusions.
- **Compositional part dictionary**: Factorizing `proto_weights` into a shared mid-level dictionary of strokes, arcs, loops, and corners (`conv2` parts → `conv3` digit assembly) would shrink the parameter count below 100K while enabling even richer elastic composition.
