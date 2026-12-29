"""
data.py — Chargement d'EuroSAT RGB et découpage commun train / validation / test.

Principe : le découpage est calculé UNE SEULE FOIS (fichier data/split.csv),
puis réutilisé par toutes les approches. Ainsi, les modèles ML et DL sont
entraînés et testés exactement sur les mêmes images.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def telecharger_eurosat(destination=None):
    """Télécharge et décompresse EuroSAT RGB (~95 Mo) si ce n'est pas déjà fait.

    Fonctionne sous Windows, Linux, macOS et Colab (pas besoin de wget).
    """
    import urllib.request
    import zipfile

    destination = Path(destination or config.DATA_DIR)
    try:
        dossier = trouver_dossier_dataset(destination)
        print("Dataset déjà présent :", dossier)
        return dossier
    except FileNotFoundError:
        pass

    destination.mkdir(parents=True, exist_ok=True)
    fichier_zip = destination.parent / "EuroSAT_RGB.zip"
    if not fichier_zip.exists():
        print("Téléchargement de EuroSAT RGB depuis Zenodo ...")

        def progression(n_blocs, taille_bloc, taille_totale):
            fait = n_blocs * taille_bloc
            if taille_totale > 0 and n_blocs % 200 == 0:
                print(f"  {min(100, 100 * fait / taille_totale):5.1f} %", end="\r")

        urllib.request.urlretrieve(config.URL_EUROSAT, fichier_zip, progression)
        print("\nTéléchargement terminé.")
    print("Décompression ...")
    with zipfile.ZipFile(fichier_zip) as z:
        z.extractall(destination)
    dossier = trouver_dossier_dataset(destination)
    print("Dataset prêt :", dossier)
    return dossier


def trouver_dossier_dataset(racine=None):
    """Retourne le dossier qui contient directement les 10 sous-dossiers de classes.

    Le zip officiel peut se décompresser en EuroSAT_RGB/..., EuroSAT/2750/...,
    etc. On cherche donc récursivement le premier dossier qui contient les classes.
    """
    racine = Path(racine or config.DATA_DIR)
    if not racine.exists():
        raise FileNotFoundError(
            f"Dossier introuvable : {racine}\n"
            "Téléchargez EuroSAT_RGB.zip, décompressez-le dans data/ "
            "ou définissez la variable d'environnement EUROSAT_DIR."
        )
    candidats = [racine] + [p for p in racine.rglob("*") if p.is_dir()]
    for dossier in candidats:
        sous_dossiers = {p.name for p in dossier.iterdir() if p.is_dir()}
        if set(config.CLASSES).issubset(sous_dossiers):
            return dossier
    raise FileNotFoundError(f"Aucun dossier contenant les 10 classes EuroSAT sous {racine}")


def lister_images(dossier=None):
    """Construit un DataFrame (chemin, classe, label) pour toutes les images."""
    dossier = trouver_dossier_dataset(dossier)
    lignes = []
    for label, cls in enumerate(config.CLASSES):
        fichiers = sorted(
            f for f in (dossier / cls).iterdir() if f.suffix.lower() in EXTENSIONS
        )
        for f in fichiers:
            # chemin relatif : le split reste valable si on déplace le dataset (Colab <-> local)
            lignes.append({"chemin": f"{cls}/{f.name}", "classe": cls, "label": label})
    return pd.DataFrame(lignes), dossier


def creer_split(forcer=False):
    """Crée (ou relit) le découpage stratifié 70 / 15 / 15 enregistré dans split.csv."""
    if config.SPLIT_FILE.exists() and not forcer:
        return pd.read_csv(config.SPLIT_FILE)

    df, _ = lister_images()

    # Split 1 : entraînement / reste (comme au TP6)
    idx_train, idx_reste = train_test_split(
        df.index, test_size=config.VAL_SIZE + config.TEST_SIZE,
        stratify=df["label"], random_state=config.GRAINE,
    )
    # Split 2 : validation / test (moitié-moitié du reste)
    part_test = config.TEST_SIZE / (config.VAL_SIZE + config.TEST_SIZE)
    idx_val, idx_test = train_test_split(
        idx_reste, test_size=part_test,
        stratify=df.loc[idx_reste, "label"], random_state=config.GRAINE,
    )

    df["ensemble"] = ""
    df.loc[idx_train, "ensemble"] = "train"
    df.loc[idx_val, "ensemble"] = "val"
    df.loc[idx_test, "ensemble"] = "test"
    df.to_csv(config.SPLIT_FILE, index=False)
    return df


def lire_image(chemin, taille=config.IMG_SIZE):
    """Lit une image en RGB uint8 et la ramène à taille x taille.

    Réduction : INTER_AREA ; agrandissement : INTER_LINEAR (règle vue en cours 3).
    """
    img = cv2.imread(str(chemin), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Image illisible : {chemin}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return redimensionner(img, taille)


def redimensionner(img, taille=config.IMG_SIZE):
    """Redimensionne une image RGB uint8 en taille x taille."""
    h, w = img.shape[:2]
    if (h, w) == (taille, taille):
        return img
    interp = cv2.INTER_AREA if min(h, w) > taille else cv2.INTER_LINEAR
    return cv2.resize(img, (taille, taille), interpolation=interp)


def charger_tableaux(forcer=False):
    """Charge toutes les images dans des tableaux NumPy (mis en cache dans un .npz).

    Retourne un dictionnaire :
        X_train, y_train, X_val, y_val, X_test, y_test  (images uint8 64x64x3)
        chemins_train, chemins_val, chemins_test
    27 000 images x 64 x 64 x 3 octets ≈ 330 Mo : tient sans problème en mémoire.
    """
    if config.ARRAYS_FILE.exists() and not forcer:
        d = np.load(config.ARRAYS_FILE, allow_pickle=False)
        return {k: d[k] for k in d.files}

    df = creer_split()
    dossier = trouver_dossier_dataset()
    sortie = {}
    for ens in ("train", "val", "test"):
        sous = df[df["ensemble"] == ens]
        print(f"Lecture des images « {ens} » ({len(sous)}) ...")
        X = np.stack([lire_image(dossier / c) for c in sous["chemin"]]).astype(np.uint8)
        sortie[f"X_{ens}"] = X
        sortie[f"y_{ens}"] = sous["label"].to_numpy(dtype=np.int64)
        sortie[f"chemins_{ens}"] = sous["chemin"].to_numpy(dtype=str)
    # np.savez (sans compression) : écriture beaucoup plus rapide, en particulier sur Google Drive
    print("Enregistrement du cache", config.ARRAYS_FILE, "...")
    np.savez(config.ARRAYS_FILE, **sortie)
    print("Cache enregistré.")
    return sortie
