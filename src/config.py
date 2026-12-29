"""
config.py — Paramètres communs à tout le projet.

Toutes les approches (ML et DL) lisent leurs chemins et leurs constantes ici.
C'est ce qui garantit des « conditions communes » de comparaison :
même découpage, même graine aléatoire, mêmes classes, même taille d'image.
"""
import os
from pathlib import Path

# Chemins
# Racine du projet = dossier parent de src/
ROOT_DIR = Path(__file__).resolve().parent.parent

# Dossier où se trouve EuroSAT RGB (un sous-dossier par classe).
# On peut le changer sans toucher au code avec la variable d'environnement
# EUROSAT_DIR (pratique sur Colab : os.environ["EUROSAT_DIR"] = "/content/EuroSAT_RGB").
DATA_DIR = Path(os.environ.get("EUROSAT_DIR", ROOT_DIR / "data" / "EuroSAT_RGB"))

SPLIT_FILE = ROOT_DIR / "data" / "split.csv"          # découpage commun train/val/test
ARRAYS_FILE = ROOT_DIR / "data" / "eurosat_64.npz"    # images en mémoire (uint8)
FEATURES_FILE = ROOT_DIR / "data" / "features_ml.npz" # caractéristiques ML en cache

MODELS_ML_DIR = ROOT_DIR / "models" / "ml"
MODELS_DL_DIR = ROOT_DIR / "models" / "dl"
RESULTS_DIR = ROOT_DIR / "results"
PREDS_DIR = RESULTS_DIR / "preds"
FIGURES_DIR = RESULTS_DIR / "figures"

for _d in (MODELS_ML_DIR, MODELS_DL_DIR, RESULTS_DIR, PREDS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Données
GRAINE = 42                 # graine aléatoire unique pour tout le projet
IMG_SIZE = 64               # taille native des extraits EuroSAT (64 x 64 pixels)
TL_SIZE = 128               # taille utilisée en entrée des réseaux pré-entraînés
TEST_SIZE = 0.15            # 15 % test
VAL_SIZE = 0.15             # 15 % validation  -> 70 % entraînement

# Les 10 classes d'EuroSAT (ordre alphabétique = ordre des indices 0..9)
CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]

# Noms affichés en français (rapport, figures, application)
CLASSES_FR = {
    "AnnualCrop": "Cultures annuelles",
    "Forest": "Forêt",
    "HerbaceousVegetation": "Végétation herbacée",
    "Highway": "Autoroute / route",
    "Industrial": "Zone industrielle",
    "Pasture": "Pâturage",
    "PermanentCrop": "Cultures permanentes",
    "Residential": "Zone résidentielle",
    "River": "Rivière",
    "SeaLake": "Mer / lac",
}

# Regroupement thématique utilisé pour l'usage concret de l'application
# (organisation d'une archive d'images pour une étude d'occupation du sol)
GROUPES = {
    "Agricole": ["AnnualCrop", "PermanentCrop", "Pasture"],
    "Naturel / végétation": ["Forest", "HerbaceousVegetation"],
    "Eau": ["River", "SeaLake"],
    "Artificialisé": ["Highway", "Industrial", "Residential"],
}

NUM_CLASSES = len(CLASSES)

# Mode test rapide
# QUICK_TEST=1 réduit fortement les époques et les grilles d'hyperparamètres :
# utile uniquement pour vérifier que le code tourne, pas pour les résultats.
QUICK_TEST = os.environ.get("QUICK_TEST", "0") == "1"

# Poids pré-entraînés des réseaux (ImageNet). SANS_POIDS=1 sert uniquement aux
# tests hors connexion : les réseaux démarrent alors au hasard.
POIDS_PRE_ENTRAINES = None if os.environ.get("SANS_POIDS", "0") == "1" else "imagenet"

# Lien officiel du jeu EuroSAT RGB (Zenodo, ~95 Mo)
URL_EUROSAT = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
