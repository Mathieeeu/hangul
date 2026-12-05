"""
Mise au format d'une image de syllabe avant de la donner au réseau
"""

import numpy as np
from PIL import Image

IMG_SIZE = 64   # taille de l'image vue par le réseau
GLYPH_SIZE = 56 # taille max du caractère dans ce carré (4px de marge
INK_THRESHOLD = 0.2


def normalize(ink: np.ndarray) -> np.ndarray | None:
    """
    ink : tableau2d de float dans [0,1], 1 = encre, 0 = fond
    Renvoie un tableau IMG_SIZE x IMG_SIZE de uint8 (255 = encre) ou None si l'image est vide
    """
    rows = np.where((ink > INK_THRESHOLD).any(axis=1))[0]
    cols = np.where((ink > INK_THRESHOLD).any(axis=0))[0]
    if len(rows) == 0:
        return None

    crop = ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = crop.shape
    scale = GLYPH_SIZE / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))

    img = Image.fromarray((crop * 255).astype(np.uint8))
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    out = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    top, left = (IMG_SIZE - new_h) // 2, (IMG_SIZE - new_w) // 2
    out[top:top + new_h, left:left + new_w] = np.asarray(img)
    return out
