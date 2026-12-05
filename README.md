

## Installation

```sh
pip install -r requirements.txt
```

```sh
# torch avec rocm sur windows : https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html
```

## Execution

Entrainer le modèle :

```sh
python prepare_data.py    # télécharge HanDB (~400 Mo) et le convertit dans data/ (~3 Go, ~5 min)
python train.py           # entraîne et écrase models/hangul_cnn.pt dès que la précision s'améliore
```

App web: 

```sh
python app.py
```

Puis <http://localhost:5000>.