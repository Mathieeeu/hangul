"""
Preidction : image -> les k syllabes les plus probables

utilisable seul pour tester une image :
    python predict.py mon_dessin.png
"""

import argparse
import numpy as np
import torch
from hangul import BASE, common_mask, jamo, romanize
from model import HangulCNN

DEFAULT_MODEL = "models/hangul_cnn.pt"

def syllable_log_probs(logits_cho, logits_jung, logits_jong, mask=None):
    """
    Combine les 3 tetes en une proba pour chacune des 11 172 syllabes : P(한) = P(initiale = ㅎ) x P(voyelle = ㅏ) x P(finale = ㄴ)

    - on utilise des logs pour que les produits deviennent des sommes (plus stable)
    - le broadcasting de PyTorch calcule les 19 x 21 x 28 combinaisons d'un coup et l'ordre obtenu après aplatissement est EXACTEMENT l'ordre Unicode :
    index = initiale x 588 + voyelle x 28 + finale = ord(syllabe) - 0xAC00.

    in : (B, 19), (B, 21), (B, 28)
    out : (B, 11172) (B = batch size)
    """
    lc = logits_cho.log_softmax(-1)[:, :, None, None]   # (B, 19, 1, 1)
    lv = logits_jung.log_softmax(-1)[:, None, :, None]  # (B, 1, 21, 1)
    lf = logits_jong.log_softmax(-1)[:, None, None, :]  # (B, 1, 1, 28)
    joint = (lc + lv + lf).reshape(len(logits_cho), -1)  # (B, 11172)
    if mask is not None:
        # Interdit les syllabes rares, puis renormalise pour que la somme refasse 1
        joint = joint.masked_fill(~mask, float("-inf")).log_softmax(-1)
    return joint


def load_model(path: str = DEFAULT_MODEL, device: str = "cpu") -> HangulCNN:
    checkpoint = torch.load(path, map_location=device)
    model = HangulCNN()
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


class Predictor:
    def __init__(self, path: str = DEFAULT_MODEL, common_only: bool = True):
        # common_only => ne proposer que les 2350 syllabes courantes (celles vues à l'entrainement)
        self.model = load_model(path)
        self.mask = torch.tensor(common_mask()) if common_only else None

    @torch.no_grad()
    def predict(self, img: np.ndarray, k: int = 5) -> list[dict]:
        """img: 64x64 uint8 normalisée (voir preprocess.normalize)"""
        x = torch.from_numpy(img).float().div(255)[None, None]  # -> (1, 1, 64, 64)
        log_p = syllable_log_probs(*self.model(x), self.mask)[0]
        top = log_p.topk(k)
        results = []
        for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
            char = chr(BASE + idx)
            results.append({"char": char, "prob": float(np.exp(lp)), "jamo": jamo(char), "roman": romanize(char)})
        return results


if __name__ == "__main__":
    from PIL import Image
    from preprocess import normalize

    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="image d'une syllabe (encre foncée sur fond clair)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--all", action="store_true", help="autoriser les 11 172 syllabes")
    args = ap.parse_args()

    gray = np.asarray(Image.open(args.image).convert("L"), dtype=np.float32) / 255
    img = normalize(1 - gray)
    if img is None:
        raise SystemExit("Image vide.")
    for r in Predictor(args.model, common_only=not args.all).predict(img):
        print(f"{r['char']}  {r['prob']:6.1%}  {' + '.join(r['jamo']):12} {r['roman']}")
