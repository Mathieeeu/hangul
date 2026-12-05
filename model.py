"""
Modèle :
- CNN classique avec un tronc commun + 3 tetes de sortie (initiale, voyelle, finale)


    image 64x64
        │
    [conv 1->32]        -> 32x32   (traits, bords)
    [bloc conv 32->64]  -> 16x16   (morceaux de jamo : coins, croisements)
    [bloc conv 64->128] -> 8x8     (jamo entiers)
    [bloc conv 128->256]-> 4x4     (jamo + leur position dans le bloc)
        │
    aplatissement (4096) -> couche dense 512
        │
        ├── tête "initiale" : 19 scores
        ├── tête "voyelle"  : 21 scores
        └── tête "finale"   : 28 scores
"""

import torch
from torch import nn
from hangul import N_CHO, N_JONG, N_JUNG


def conv_block(c_in: int, c_out: int, n_convs: int = 2) -> nn.Sequential:
    """n convolutions 3x3 (chacune + BatchNorm + ReLU), puis un max-pooling qui divise la taille par 2"""
    layers = []
    for i in range(n_convs):
        layers += [
            nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers, nn.MaxPool2d(2))


class HangulCNN(nn.Module):
    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32, n_convs=1),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        # On applatit plutot que de faire une moyenne globale: la pos d'un trait dans le bloc compte bcp (une initiale est en haut gauche, une finale en bas)
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.head_cho = nn.Linear(512, N_CHO)
        self.head_jung = nn.Linear(512, N_JUNG)
        self.head_jong = nn.Linear(512, N_JONG)

    def forward(self, x: torch.Tensor):
        """x: (Batch, 1, 64, 64) dans [0, 1]. Renvoie 3 tenseurs de scores (logits)"""

        h = self.shared(self.features(x))
        
        return self.head_cho(h), self.head_jung(h), self.head_jong(h)


if __name__ == "__main__":
    model = HangulCNN()
    n = sum(p.numel() for p in model.parameters())
    print(f"{n:,} paramètres")
    outs = model(torch.zeros(2, 1, 64, 64))
    print([tuple(o.shape) for o in outs])
