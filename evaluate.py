"""Evaluate a Weight-Space Programmed MNIST model and inspect diagnostics.

Strictly evaluation-only: no gradients, no optimization, no parameter updates.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import WSPMnistNet


def load_model(checkpoint_path: str) -> tuple[WSPMnistNet, list[str]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = WSPMnistNet(
        prototypes_per_digit=ckpt["prototypes_per_digit"],
        stn_prototypes_per_digit=ckpt["stn_prototypes_per_digit"],
        num_orientations=ckpt["num_orientations"],
        num_topo_channels=ckpt.get("num_topo_channels", 9),
        scat_dim=ckpt.get("scat_dim", 14046),
        scat_proj_dim=ckpt.get("scat_proj_dim", 1024),
        subspace_k=ckpt.get("subspace_k", 85),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["proto_names"]


def evaluate(
    checkpoint_path: str = "wsp_mnist.pt",
    split: str = "test",
    val_size: int = 2000,
    batch_size: int = 256,
    device_name: str = "auto",
    show_diagnostics: bool = True,
) -> float:
    if device_name == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_name)

    model, proto_names = load_model(checkpoint_path)
    model = model.to(device)

    tfm = transforms.ToTensor()
    if split == "test":
        ds = datasets.MNIST(root="./data", train=False, download=True, transform=tfm)
    elif split == "val":
        full_train = datasets.MNIST(root="./data", train=True, download=True, transform=tfm)
        ds = Subset(full_train, list(range(val_size)))
    else:
        raise ValueError(f"Unknown split: {split}")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    conf = np.zeros((10, 10), dtype=np.int64)
    wrong_proto_pairs: Counter[tuple[int, int, str, str]] = Counter()
    score_margins: list[float] = []

    t0 = time.time()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits, scores_raw, _ = model.forward_all(x)
            logits = logits.cpu()
            scores_raw = scores_raw.cpu()
            B = x.shape[0]
            K = model.prototypes_per_digit
            _, best_idxs = scores_raw.view(B, 10, K).max(dim=2)
            preds = logits.argmax(dim=1)

            for i in range(B):
                yt = int(y[i].item())
                yp = int(preds[i].item())
                conf[yt, yp] += 1
                if yt != yp:
                    true_p = proto_names[yt * K + int(best_idxs[i, yt].item())]
                    pred_p = proto_names[yp * K + int(best_idxs[i, yp].item())]
                    wrong_proto_pairs[(yt, yp, true_p, pred_p)] += 1
                    score_margins.append(float((logits[i, yp] - logits[i, yt]).item()))

    elapsed = time.time() - t0
    total = int(conf.sum())
    correct = int(np.trace(conf))
    acc = 100.0 * correct / total

    print(f"\n=== MNIST {split.upper()} Evaluation ({total} images in {elapsed:.2f}s on {device}) ===")
    print(f"Overall Accuracy: {acc:.2f}% ({correct}/{total})")
    print("\nPer-digit accuracy:")
    for d in range(10):
        row_sum = int(conf[d].sum())
        d_acc = 100.0 * conf[d, d] / max(row_sum, 1)
        row_copy = conf[d].copy()
        row_copy[d] = -1
        top_err_d = int(row_copy.argmax())
        top_err_cnt = int(row_copy[top_err_d])
        print(
            f"  Digit {d}: {d_acc:5.1f}% ({conf[d, d]:4d}/{row_sum:4d})  "
            f"[most confused with {top_err_d}: {top_err_cnt}]"
        )

    if show_diagnostics:
        print("\nConfusion Matrix (rows = true, cols = predicted):")
        header = "     " + "".join(f"{d:5d}" for d in range(10))
        print(header)
        for d in range(10):
            row_str = f"  {d}: " + "".join(f"{conf[d, j]:5d}" for j in range(10))
            print(row_str)

        print("\nTop 15 confusion pairs (true -> pred):")
        pair_counts = []
        for t in range(10):
            for p in range(10):
                if t != p and conf[t, p] > 0:
                    pair_counts.append((int(conf[t, p]), t, p))
        pair_counts.sort(reverse=True)
        for cnt, t, p in pair_counts[:15]:
            print(f"  {t} -> {p}: {cnt:4d}")

        print("\nTop 12 misclassified prototype pairs (true -> pred):")
        for (yt, yp, tp, pp), cnt in wrong_proto_pairs.most_common(12):
            print(f"  {yt} -> {yp} ({cnt:3d}x): true_best={tp} | pred_best={pp}")

    return acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="wsp_mnist.pt")
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    evaluate(args.checkpoint, split=args.split, val_size=args.val_size, device_name=args.device)
