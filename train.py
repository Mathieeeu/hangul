"""
Entrainement du réseau

    python train.py
    python train.py --epochs 20 --per-class 400

Le meilleur modèle (selon la précision sur le jeu de test) est enregistré dans models/hangul_cnn.pt
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import HangulCNN
from predict import syllable_log_probs
from hangul import common_mask


def split_labels(y: torch.Tensor):
    """décomposer la syllabe en initiale, voyelle, finale par calcul"""
    return y // 588, (y % 588) // 28, y % 28


def augment(x: torch.Tensor) -> torch.Tensor:
    """
    Augmentation des données
    déformation lègère sur chaque image (rot, zoom, shear...) pour que le réseau ne voit jamais deux fois la même image et apprenne à ignorer ces variations"""
    b, dev = len(x), x.device

    def uniform(lo, hi):
        return torch.empty(b, device=dev).uniform_(lo, hi)

    angle = uniform(-10, 10) * math.pi / 180
    sx = uniform(0.95, 1.25)
    sy = sx * uniform(0.9, 1.1)
    shear = uniform(-0.2, 0.2)
    cos, sin = torch.cos(angle), torch.sin(angle)

    # matrice affine 2x3 = rotation x inclinaison x échelle + translation
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = cos * sx
    theta[:, 0, 1] = (cos * shear - sin) * sy
    theta[:, 1, 0] = sin * sx
    theta[:, 1, 1] = (sin * shear + cos) * sy
    theta[:, 0, 2] = uniform(-0.08, 0.08)
    theta[:, 1, 2] = uniform(-0.08, 0.08)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)

    # epaisseur = dilatation (max-pooling 3x3) = trait plus épais
    # érosion (min-pooling) = trait plus fin
    r = torch.rand(b, 1, 1, 1, device=dev)
    thick = F.max_pool2d(x, 3, 1, 1)
    thicker = F.max_pool2d(thick, 3, 1, 1)
    thin = -F.max_pool2d(-x, 3, 1, 1)
    x = torch.where(r < 0.15, thicker, torch.where(r < 0.5, thick, torch.where(r > 0.9, thin, x)))
    return x


def epoch_indices(by_class: list[np.ndarray], per_class: int, rng) -> np.ndarray:
    """
    échantillonnage équilibré 
    (évite d'avoir 10x plus de  가 que 꿰)

    à chaque époque, on tire au plus 'per_class' images par syllabe"""
    chosen = [rng.choice(idx, min(len(idx), per_class), replace=False) for idx in by_class]
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


def to_batch(x_np, y_np, idx, device):
    idx = np.sort(idx) # lecture plus rapide si les indices sont triés
    x = torch.from_numpy(np.ascontiguousarray(x_np[idx])).to(device).float().div_(255).unsqueeze(1)
    y = torch.from_numpy(y_np[idx].astype(np.int64)).to(device)
    return x, y


@torch.no_grad()
def evaluate(model, x_np, y_np, idx, device, mask, batch=512):
    model.eval()
    hits = np.zeros(5) # initiale, voyelle, finale, syllabe top-1, syllabe top-5
    for i in range(0, len(idx), batch):
        x, y = to_batch(x_np, y_np, idx[i:i + batch], device)
        outs = model(x)
        for h, (o, t) in enumerate(zip(outs, split_labels(y))):
            hits[h] += (o.argmax(1) == t).sum().item()
        top5 = syllable_log_probs(*outs, mask).topk(5).indices
        hits[3] += (top5[:, 0] == y).sum().item()
        hits[4] += (top5 == y[:, None]).any(1).sum().item()
    model.train()
    return hits / len(idx)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("models/hangul_cnn.pt"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--per-class", type=int, default=300, help="exemples max par syllabe et par époque")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-size", type=int, default=10000, help="taille du sous-ensemble de test évalué à chaque époque")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=Path, help="repartir des poids d'un modèle existant (fine-tuning)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.version.hip:
        # ROCm sous Windows : MIOpen n'arrive pas à compiler ses noyaux (batchnorm…),
        # on utilise les noyaux natifs de PyTorch à la place
        torch.backends.cudnn.enabled = False
        
    print(f"Appareil : {device}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)


    x_train = np.load(args.data / "train_x.npy", mmap_mode="r")
    y_train = np.load(args.data / "train_y.npy")
    x_test = np.load(args.data / "test_x.npy", mmap_mode="r")
    y_test = np.load(args.data / "test_y.npy")
    by_class = [np.where(y_train == c)[0] for c in np.unique(y_train)]
    eval_idx = rng.choice(len(y_test), min(args.eval_size, len(y_test)), replace=False)
    print(f"{len(y_train)} images d'entrainement, {len(by_class)} syllabes, test sur {len(eval_idx)} images")

    model = HangulCNN().to(device)
    best = 0.0
    if args.init:
        checkpoint = torch.load(args.init, map_location=device)
        model.load_state_dict(checkpoint["model"])
        best = checkpoint.get("accuracy", 0.0)
        print(f"Départ depuis {args.init} (précision {best:.1%})")
    mask = torch.tensor(common_mask(), device=device)
    steps_per_epoch = math.ceil(sum(min(len(i), args.per_class) for i in by_class) / args.batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.epochs * steps_per_epoch)

    args.out.parent.mkdir(exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        idx = epoch_indices(by_class, args.per_class, rng)
        t0, running = time.time(), 0.0
        for step in range(steps_per_epoch):
            x, y = to_batch(x_train, y_train, idx[step * args.batch:(step + 1) * args.batch], device)
            x = augment(x)
            outs = model(x)
            loss = sum(F.cross_entropy(o, t, label_smoothing=0.05) for o, t in zip(outs, split_labels(y)))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            running = 0.98 * running + 0.02 * loss.item() if step else loss.item()
            if step % 100 == 0 or step == steps_per_epoch - 1:
                speed = (step + 1) * args.batch / (time.time() - t0)
                eta = (steps_per_epoch - step - 1) * args.batch / speed
                print(f"  époque {epoch} [{step + 1}/{steps_per_epoch}] perte {running:.3f}  "
                      f"{speed:.0f} img/s  reste {eta / 60:.0f} min", flush=True)

        acc = evaluate(model, x_test, y_test, eval_idx, device, mask)
        print(f"Époque {epoch} : initiale {acc[0]:.1%}  voyelle {acc[1]:.1%}  finale {acc[2]:.1%}  "
              f"│ syllabe {acc[3]:.1%}  (dans le top 5 : {acc[4]:.1%})", flush=True)
        if acc[3] > best:
            best = float(acc[3])
            torch.save({"model": model.state_dict(), "epoch": epoch, "accuracy": best}, args.out)
            print(f"  -> modèle enregistré ({args.out})")

    print(f"\nMeilleure précision syllabe : {best:.1%}")


if __name__ == "__main__":
    main()
