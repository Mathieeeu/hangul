"""
DL le jeu de données HanDB et le convertit en tableaux np

HanDB (Université Handong) = fusion de PE92 et SERI95 :
    - 2 350 syllabes (toutes celles du standard KS X 1001),
    - ~1 000 exemples pour les 520 syllabes les plus fréquentes, ~100 pour les autres,
    - déjà séparé en entrainement (90 %) et test (10 %).

Output (data/):
    train_x.npy  (N, 64, 64) uint8   images normalisées, 255 = encre
    train_y.npy  (N,)        int16   index de la syllabe (0 = 가 … 11171 = 힣)
    test_x.npy / test_y.npy

    
    python prepare_data.py
"""

import argparse
import struct
import urllib.request
import zlib
from pathlib import Path

import numpy as np

from hangul import BASE
from preprocess import IMG_SIZE, normalize

REPO_URL = "https://raw.githubusercontent.com/callee2006/HangulDB/master/"
TRAIN_PARTS = [f"HanDB_train.z0{i}" for i in range(1, 7)] + ["HanDB_train.zip"]
TEST_PARTS = ["HanDB_test.zip"]


def download(name: str, folder: Path) -> Path:
    path = folder / name
    if path.exists():
        return path
    print(f"  téléchargement de {name} ...", flush=True)
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(REPO_URL + name, tmp)
    tmp.rename(path)
    return path


def iter_zip_entries(parts: list[Path]):
    """lecture du zip (découpé en plusieurs morceaux)
    Renvoie (nom, contenu décompressé) pour chaque fichier du zip"""
    data = b"".join(p.read_bytes() for p in parts)
    pos = 4 if data[:4] in (b"PK\x07\x08", b"PK00") else 0
    while data[pos:pos + 4] == b"PK\x03\x04": # signature d'un entete local
        (_, flags, method, _, _, _, comp_size, _, name_len, extra_len) = \
            struct.unpack("<HHHHHIIIHH", data[pos + 4:pos + 30])
        name = data[pos + 30:pos + 30 + name_len].decode("cp437")
        start = pos + 30 + name_len + extra_len
        raw = data[start:start + comp_size]
        content = raw if method == 0 else zlib.decompress(raw, -15)  # 8 = deflate
        yield name, content
        pos = start + comp_size


# lecture des fichiers .hgu1
# Format : "HGU1" (8 octets) puis, pour chaque image :
#   code (2 octets, EUC-KR) | largeur (1) | hauteur (1) | type (1) | réservé (1)
#   puis largeur x hauteur octets de niveaux de gris (255 = blanc)
# 
def iter_hgu1(content: bytes):
    """Renvoie (syllabe, image) pour chaque image d'un fichier .hgu1"""
    pos = 8
    while pos + 6 <= len(content):
        code, w, h = content[pos:pos + 2], content[pos + 2], content[pos + 3]
        pos += 6
        img = np.frombuffer(content[pos:pos + w * h], dtype=np.uint8).reshape(h, w)
        pos += w * h
        yield code.decode("euc-kr"), img


def count_images(content: bytes) -> int:
    n, pos = 0, 8
    while pos + 6 <= len(content):
        pos += 6 + content[pos + 2] * content[pos + 3]
        n += 1
    return n


def convert(parts: list[Path], out_x: Path, out_y: Path):
    # 1er passage : compter les images pour réserver le tableau sur le disque
    n = sum(count_images(c) for name, c in iter_zip_entries(parts) if name.endswith(".hgu1"))
    print(f"  {n} images -> {out_x}", flush=True)

    xs = np.lib.format.open_memmap(out_x, mode="w+", dtype=np.uint8, shape=(n, IMG_SIZE, IMG_SIZE))
    ys = np.zeros(n, dtype=np.int16)

    # 2e passage : normaliser chaque image et l'écrire
    i = 0
    hgu1_files = (c for name, c in iter_zip_entries(parts) if name.endswith(".hgu1"))
    for k, content in enumerate(hgu1_files):
        if k % 250 == 0:
            print(f"    fichier {k}/2350 ({i} images)", flush=True)
        for syllable, img in iter_hgu1(content):
            ink = 1.0 - img.astype(np.float32) / 255.0  # on inverse : 1 = encre
            norm = normalize(ink)
            if norm is not None:
                xs[i] = norm
                ys[i] = ord(syllable) - BASE
                i += 1

    xs.flush()
    del xs
    if i < n: # quelques images vides sont ignorées = tronque
        x = np.load(out_x, mmap_mode="r")[:i]
        np.save(out_x.with_suffix(".tmp.npy"), x)
        del x
        out_x.with_suffix(".tmp.npy").replace(out_x)
    np.save(out_y, ys[:i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, help="dossier contenant déjà les fichiers HanDB_*.z0x/.zip")
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    args.out.mkdir(exist_ok=True)
    folder = args.source or Path("downloads")
    folder.mkdir(exist_ok=True)

    for split, names in [("test", TEST_PARTS), ("train", TRAIN_PARTS)]:
        print(f"[{split}]")
        parts = [download(n, folder) for n in names]
        convert(parts, args.out / f"{split}_x.npy", args.out / f"{split}_y.npy")
    print("Terminé.")


if __name__ == "__main__":
    main()
