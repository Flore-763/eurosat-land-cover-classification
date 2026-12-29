"""
evaluation.py — Évaluation identique pour toutes les approches.

Chaque modèle est évalué sur le MÊME ensemble de test avec les MÊMES critères :
  - exactitude (accuracy)
  - précision, rappel, F1-score en moyenne macro (toutes les classes ont le même poids)
  - temps d'entraînement, temps de prédiction par image, taille du modèle
Les résultats sont enregistrés dans results/<nom>.json et les prédictions dans
results/preds/<nom>.npz, puis rassemblés dans le notebook 04.
"""
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_fscore_support)

from . import config


def chronometrer_prediction(fonction_predict, X, repetitions=1):
    """Temps moyen de prédiction PAR IMAGE (en millisecondes)."""
    t0 = time.perf_counter()
    for _ in range(repetitions):
        sortie = fonction_predict(X)
    duree = (time.perf_counter() - t0) / repetitions
    return sortie, 1000.0 * duree / len(X)


def taille_fichier_mo(chemin):
    return os.path.getsize(chemin) / 1e6 if chemin and os.path.exists(chemin) else None


def evaluer(nom, famille, y_true, y_pred, y_prob=None, temps_entrainement_s=None,
            temps_inference_ms=None, chemin_modele=None, n_parametres=None,
            infos=None, afficher=True):
    """Calcule les métriques, les affiche et les enregistre.

    nom      : identifiant court du modèle (ex. "svm_rbf", "efficientnetb0")
    famille  : "ML", "DL" ou "Hybride"
    infos    : dictionnaire libre (hyperparamètres retenus, etc.)
    """
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_c, r_c, f1_c, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(config.NUM_CLASSES), zero_division=0)

    resultat = {
        "nom": nom,
        "famille": famille,
        "accuracy": float(acc),
        "precision_macro": float(p),
        "rappel_macro": float(r),
        "f1_macro": float(f1),
        "f1_par_classe": {c: float(v) for c, v in zip(config.CLASSES, f1_c)},
        "rappel_par_classe": {c: float(v) for c, v in zip(config.CLASSES, r_c)},
        "precision_par_classe": {c: float(v) for c, v in zip(config.CLASSES, p_c)},
        "temps_entrainement_s": None if temps_entrainement_s is None else float(temps_entrainement_s),
        "temps_inference_ms_par_image": None if temps_inference_ms is None else float(temps_inference_ms),
        "taille_modele_mo": taille_fichier_mo(chemin_modele),
        "n_parametres": None if n_parametres is None else int(n_parametres),
        "chemin_modele": None if chemin_modele is None else os.path.relpath(chemin_modele, config.ROOT_DIR),
        "infos": infos or {},
    }

    with open(config.RESULTS_DIR / f"{nom}.json", "w", encoding="utf-8") as f:
        json.dump(resultat, f, indent=2, ensure_ascii=False)
    np.savez_compressed(config.PREDS_DIR / f"{nom}.npz", y_true=y_true, y_pred=y_pred,
                        y_prob=y_prob if y_prob is not None else np.zeros((0,)))

    if afficher:
        print(f"===== {nom} ({famille}) =====")
        print(f"Accuracy : {acc:.4f} | Précision macro : {p:.4f} | "
              f"Rappel macro : {r:.4f} | F1 macro : {f1:.4f}")
        if temps_entrainement_s is not None:
            print(f"Temps d'entraînement : {temps_entrainement_s:.1f} s")
        if temps_inference_ms is not None:
            print(f"Temps de prédiction : {temps_inference_ms:.3f} ms / image")
        print(classification_report(y_true, y_pred, labels=range(config.NUM_CLASSES),
                                    target_names=config.CLASSES, digits=4, zero_division=0))
    return resultat


def tracer_confusion(y_true, y_pred, titre, normaliser=True, ax=None, enregistrer=None):
    """Matrice de confusion (lignes = classes réelles, colonnes = classes prédites)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(config.NUM_CLASSES),
                          normalize="true" if normaliser else None)
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 8))
    disp = ConfusionMatrixDisplay(cm, display_labels=[config.CLASSES_FR[c] for c in config.CLASSES])
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False,
              values_format=".2f" if normaliser else "d")
    ax.set_title(titre)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    plt.tight_layout()
    if enregistrer:
        plt.savefig(config.FIGURES_DIR / enregistrer, dpi=150, bbox_inches="tight")
    return cm


def tracer_historique(historique, titre, enregistrer=None):
    """Courbes perte / exactitude (entraînement en trait plein, validation en pointillés)."""
    h = historique.history if hasattr(historique, "history") else historique
    ep = range(1, len(h["loss"]) + 1)
    plt.figure(figsize=(11, 3.8))
    plt.subplot(1, 2, 1)
    plt.plot(ep, h["loss"], label="Entraînement")
    plt.plot(ep, h["val_loss"], "--", label="Validation")
    plt.title("Perte"); plt.xlabel("Époque"); plt.grid(alpha=.3); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(ep, h["accuracy"], label="Entraînement")
    plt.plot(ep, h["val_accuracy"], "--", label="Validation")
    plt.title("Exactitude"); plt.xlabel("Époque"); plt.grid(alpha=.3); plt.legend()
    plt.suptitle(titre)
    plt.tight_layout()
    if enregistrer:
        plt.savefig(config.FIGURES_DIR / enregistrer, dpi=150, bbox_inches="tight")
    plt.show()


def charger_resultats():
    """Rassemble tous les results/*.json dans un DataFrame trié par F1 macro."""
    lignes = []
    for f in sorted(config.RESULTS_DIR.glob("*.json")):
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        if "f1_macro" in r:
            lignes.append(r)
    if not lignes:
        return pd.DataFrame()
    df = pd.DataFrame(lignes)
    return df.sort_values("f1_macro", ascending=False).reset_index(drop=True)


def charger_predictions(nom):
    d = np.load(config.PREDS_DIR / f"{nom}.npz")
    y_prob = d["y_prob"] if d["y_prob"].size else None
    return d["y_true"], d["y_pred"], y_prob
