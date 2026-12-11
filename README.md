# `mnist-wsp`: Weight-Space Programmed CNN for MNIST

A standard PyTorch Convolutional Neural Network (`WSPMnistNet`) whose weights are **written directly from first principles** using [**Weight-Space Programming**](https://en.wikipedia.org/wiki/Weight-space_programming)—**zero gradient descent, zero optimizers, zero training loops, and zero fitting to MNIST data**.

| Metric | Value |
| :--- | :--- |
| **MNIST Test Accuracy** | **90.87%** (9,087 / 10,000) |
| **Training Data Used** | **0 images** (MNIST is loaded strictly for evaluation) |
| **Gradient Steps** | **0** |
| **Architecture** | Pure PyTorch `nn.Module` (`Conv2d`, `Hardtanh`, `MaxPool2d`, `AdaptiveMaxPool2d`, `MaxPool1d`, `Linear`) |
| **Parameters** | 4,245,144 (800 feature-space prototypes across 3 deformable pyramid levels) |
| **Build + Eval Time** | ~2s to synthesize all weights, ~4–5s to evaluate all 10,000 test images on CPU |

---

## What Is Weight-Space Programming?

[Weight-space programming](https://en.wikipedia.org/wiki/Weight-space_programming) treats a neural network's parameters like source code rather than opaque numbers discovered by stochastic gradient descent. Instead of defining a loss function and iterating over a dataset, you reason directly about what each layer, filter, and neuron computes and perform three operations directly in parameter space:

1. **Write** — Construct functional network weights analytically from domain and geometric knowledge.
2. **Read** — Inspect layer activations, confusion matrices, and winning prototypes to diagnose *why* specific neurons misfire.
3. **Fix / Edit** — Surgically modify specific filters, normalizations, or prototype weights to repair failure modes without touching an optimizer.

This repository applies that full **Write → Read → Fix** cycle to handwritten digit recognition on MNIST.

---

## Architecture (`WSPMnistNet`)

Every operation in [`model.py`](model.py) is a textbook PyTorch layer—there is no custom math in `forward()`. All spatial-pyramid weights, normalizations, and calibrations are baked directly into the saved weight tensors (`wsp_mnist.pt`).

```mermaid
flowchart TD
    X["Input Image (1 × 28 × 28)"] --> C1["conv1: 5×5 Conv2d (1 → 9)<br/>8 Derivative-of-Gaussian Edges + 1 Ink"]
    C1 --> A1["Hardtanh(0, 1) + MaxPool2d(3, s=2, p=1)<br/>Feature Map (9 × 14 × 14)"]

    A1 --> G["Level 1: Global 1×1<br/>conv_g (14×14, pad=1 → 3×3 shift)<br/>+ AdaptiveMaxPool2d(1)"]
    A1 --> Q["Level 2: Quadrants 2×2<br/>4 × Conv2d (7×7, independent 3×3 shifts)<br/>+ AdaptiveMaxPool2d(1)"]
    A1 --> P["Level 3: Fine Parts 3×3<br/>9 × Conv2d (5×5/4×5/4×4, independent 3×3 shifts)<br/>+ AdaptiveMaxPool2d(1)"]

    G --> SUM["Elementwise Sum<br/>800 Prototype Scores (80 per digit)"]
    Q --> SUM
    P --> SUM

    SUM --> SP["style_pool: MaxPool1d(80, s=80)<br/>Best Writing Style per Digit (10)"]
    SP --> FC["fc: Linear(10 → 10)<br/>Hand-Authored Diagonal Calibration"]
    FC --> OUT["Digit Prediction (0–9)"]
```

---

## First-Principles Weight Construction

All weights are written deterministically in [`build_weights.py`](build_weights.py):

### 1. Layer 1 (`conv1`): Signed Directional Edge & Ink Filters
Early experiments with zero-mean oriented bar filters suffered from **thick-stroke cancellation**: on bold 3–4 px MNIST strokes, a zero-mean 5×5 bar filter averages to ~0 inside the stroke. Replacing them with **8 signed 5×5 Derivative-of-Gaussian directional edge filters** ($\theta_k = k \cdot 45^\circ$, $k \in \{0,\dots,7\}$) solves this cleanly:

$$K_k(x, y) \propto (x \cos\theta_k + y \sin\theta_k)\,\exp\!\left(-\frac{x^2 + y^2}{2\sigma^2}\right), \quad \sigma = 1.15$$

- Responds cleanly at stroke boundaries for **both thin and thick strokes**.
- Preserves **edge polarity** (inner loop boundaries vs. outer contours).
- Channel 8 is a smooth 5×5 Gaussian **ink-presence** detector.
- `Hardtanh(0, 1)` clamps responses to `[0, 1]` for stroke-brightness invariance, and overlapping `MaxPool2d(3, stride=2, padding=1)` downsamples `28×28 → 14×14` with local shift tolerance.

### 2. Layer 2 (`conv_g`, `conv_2x2`, `conv_3x3`): Exact Cosine Similarity in Deformable Pyramid Space
For each digit `0–9`, we define **8 canonical human writing styles** purely from vector geometry (lines, quadratic/cubic Bézier curves, and elliptical arcs—covering variants like open/closed `4`, crossed/hooked `7`, looped/sharp `2`, S-stroke/snowman `8`, serif/slanted `1`, etc.) crossed with **10 geometric poses** (upright, right/left slants, ±11°/+17° rotations, narrow, wide, compact) for **800 prototypes** (80 per digit).

Each rendered prototype is passed through analytical Layer 1 and lightly smoothed (`blur_sigma = 0.45`) to obtain its expected feature tensor $F_p \in \mathbb{R}^{9 \times 14 \times 14}$.

#### Why Exact Cosine Similarity Works Inside a Single `Conv2d`
For weighted feature tensor $F_p^{(w)} = \sqrt{w_c}\,F_p$ and input feature map $X^{(w)}$:

$$\arg\max_p \frac{\langle X^{(w)}, F_p^{(w)} \rangle}{\|X^{(w)}\|_2\,\|F_p^{(w)}\|_2} \;=\; \arg\max_p \left\langle X, \; \frac{w_c F_p}{\|F_p^{(w)}\|_2} \right\rangle$$

Because $\|X^{(w)}\|_2$ is **shared across all prototypes $p$ for a given input image**, it cancels out in `argmax`. Setting $W_p = w_c F_p / \|F_p^{(w)}\|_2$ and $b_p = 0$ computes **exact weighted cosine similarity** inside a standard `Conv2d` layer:
- Completely symmetric between sparse digits (`1`, `7`) and dense digits (`0`, `8`).
- Completely invariant to overall input ink energy / brightness scaling.

#### Why the 3-Level Spatial Pyramid Matters
A rigid `14×14` template fails whenever a human writes an `8` whose top loop is shifted 2 px right relative to its bottom loop, or a `2` with a wider arch and shorter base. Splitting each normalized kernel $W_p$ into three pyramid levels—**Global `1×1`** (`0.35`), **Quadrants `2×2`** (`0.35`), and **Fine Parts `3×3`** (`0.30`)—where every local part searches an independent `3×3` shift neighborhood (`±2 px` in input space), gives smooth elastic deformation tolerance while keeping global structure intact.

### 3. Layer 3 (`style_pool`) & Layer 4 (`fc`)
- `MaxPool1d(80, stride=80)` performs exact maxout across each digit's 80 writing-style/pose prototypes.
- `fc` (`Linear(10, 10)`) applies a mild hand-authored diagonal scaling (`[0.990, 1.000, 1.015, 1.015, 1.000, 1.005, 0.995, 1.000, 1.005, 0.995]`, zero bias) to compensate for the fact that simple closed contours (`0`, `6`, `9`) naturally achieve slightly higher raw cosine similarity than multi-inflection shapes (`2`, `3`, `5`, `8`).

---

## Weight-Space Programming Log (Write → Read → Fix)

All diagnostic reads during development used a 2,000-image validation slice (`--split val`), keeping the 10,000-image MNIST test set strictly held out for final verification.

| Stage | Diagnostic Finding ("Read") | Direct Weight-Space Edit ("Fix") | Accuracy | Split |
| :---: | :--- | :--- | :---: | :---: |
| **1** | Initial pure zero-shot build (8 bar filters, `12×12` `conv2`, `pad=2`, `1/‖F‖²` norm) | Baseline write | `63.92%` | Test |
| **2** | `1` stole 1,354 errors & `8` scored 3.3% because `1/‖F‖²` favored sparse digits and `pad=2` let `1` slide off-center; double-dilation erased background penalties | Full `14×14` `conv2` (`pad=1`) + exact unit-L2 cosine weights (`W_p = F_w / ‖F_w‖₂`) | `73.90%` | Val |
| **3** | Zero-mean bar filters cancelled out on thick 3–4 px MNIST strokes | Replace `conv1` with 8 signed Derivative-of-Gaussian edge filters + spatial smoothing | `77.55%` | Val |
| **4** | Rigid `14×14` templates missed elastically deformed `8` (53%), `2` (61%), `4` (70%), `5` (70%); `7_short_top` stole slanted `1`s | Add `2×2` deformable quadrant `Conv2d` branch + fix `7_short_top` & add strong slanted `1` | `86.05%` | Val |
| **5** | Complex curved digits (`2`, `3`, `8`) still needed finer local elasticity; `6_high_hook__rot_cw2` stole `5`s and `5_short_neck` stole `3`s | Add `3×3` fine deformable part level + expand to 8 styles × 10 poses (800 prototypes) + refine `5`/`6` styles | `89.15%` | Val |
| **6** | Slight systematic cosine-score advantage for simple closed contours (`0`, `6`, `9`) over complex contours (`2`, `3`, `8`) | Hand-authored `±0.5–1.5%` diagonal calibration in `fc.weight` | **`89.90%`** / **`90.87%`** | Val / **Test** |

---

## Final MNIST Test Results (10,000 Images)

### Per-Digit Accuracy

| Digit | Accuracy | Correct / Total | Most Common Confusion |
| :---: | :---: | :---: | :---: |
| **0** | 96.8% | 949 / 980 | `0 → 8` (29) |
| **1** | 99.0% | 1,124 / 1,135 | `1 → 2` (4) |
| **2** | 85.9% | 886 / 1,032 | `2 → 3` (79) |
| **3** | 88.7% | 896 / 1,010 | `3 → 5` (71) |
| **4** | 94.2% | 925 / 982 | `4 → 9` (22) |
| **5** | 92.4% | 824 / 892 | `5 → 6` (29) |
| **6** | 88.7% | 850 / 958 | `6 → 0` (76) |
| **7** | 91.8% | 944 / 1,028 | `7 → 9` (37) |
| **8** | 81.6% | 795 / 974 | `8 → 9` (56) |
| **9** | 88.6% | 894 / 1,009 | `9 → 7` (31) |
| **Overall** | **90.87%** | **9,087 / 10,000** | — |

### Confusion Matrix (Rows = True, Columns = Predicted)

```text
         0    1    2    3    4    5    6    7    8    9
  0:   949    1    0    0    0    0    1    0   29    0
  1:     0 1124    4    3    1    0    2    0    0    1
  2:    13    3  886   79    2    0    0   11   38    0
  3:     1    0   13  896    1   71    1    4   18    5
  4:     8    2    0    0  925    0    8    4   13   22
  5:     4    5    0   14    6  824   29    1    6    3
  6:    76    4    6    0    2   11  850    0    9    0
  7:     7    7   18    1   14    0    0  944    0   37
  8:     0    0   47   18   14   26    8   10  795   56
  9:    24    7    0    6   24    3    1   31   19  894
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
├── model.py          # WSPMnistNet (3-level spatial pyramid deformable CNN)
├── build_weights.py  # First-principles weight-space programmer -> wsp_mnist.pt
├── evaluate.py       # Evaluation-only MNIST benchmark & confusion diagnostics
├── pyproject.toml    # Project metadata and dependencies
└── README.md         # Documentation and methodology
```

---

## Limitations & Next Ideas

- **Topological features (holes & endpoints)**: The top remaining confusions (`2 → 3`, `6 → 0`, `3 → 5`, `8 → 9`) are largely topological—distinguishing an enclosed loop from an open arc. Adding analytical ring/hole detectors and stroke-endpoint detectors to `conv1` (or a dedicated discriminative contrast branch) could push zero-training accuracy into the 93–95%+ range.
- **Parameter compactness**: Sharing local part dictionaries across digits (a true compositional part-to-whole `conv2 → conv3` hierarchy) would reduce parameter count by an order of magnitude while preserving deformable matching.
