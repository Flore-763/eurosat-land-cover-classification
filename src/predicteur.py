"""
predicteur.py — Interface unique de prédiction utilisée par l'application.

Quel que soit le type de modèle (ML sur caractéristiques, CNN, transfer learning,
hybride CNN + SVM), on obtient le même service :
    pred = charger_predicteur("efficientnetb0")
    probas = pred.predire_probas(images)     # images : (N, 64, 64, 3) uint8
"""
import json

import joblib
import numpy as np

from . import config
from .data import redimensionner


class Predicteur:
    def __init__(self, nom, famille, objet, extracteur=None, infos=None):
        self.nom = nom
        self.famille = famille
        self.objet = objet              # pipeline sklearn ou modèle Keras
        self.extracteur = extracteur    # modèle Keras (approche hybride uniquement)
        self.infos = infos or {}

    def predire_probas(self, images):
        images = np.asarray(images, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        images = np.stack([redimensionner(im, config.IMG_SIZE) for im in images])

        if self.famille == "ML":
            from .features import extraire
            X = extraire(images, n_jobs=1)
            return self.objet.predict_proba(X)
        if self.famille == "Hybride":
            X = np.asarray(self.extracteur(images, training=False)) if len(images) <= 64 \
                else self.extracteur.predict(images, batch_size=256, verbose=0)
            return self.objet.predict_proba(X)
        # DL : softmax. Pour quelques images, l'appel direct évite de recompiler predict()
        if len(images) <= 64:
            return np.asarray(self.objet(images, training=False))
        return self.objet.predict(images, batch_size=256, verbose=0)

    def predire(self, images):
        p = self.predire_probas(images)
        return p.argmax(axis=1), p


def modeles_disponibles():
    """Liste des modèles évalués dont le fichier existe (nom -> résultat JSON)."""
    dispo = {}
    for f in sorted(config.RESULTS_DIR.glob("*.json")):
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        chemin = r.get("chemin_modele")
        if chemin and (config.ROOT_DIR / chemin).exists() and r.get("infos", {}).get("probas", True):
            dispo[r["nom"]] = r
    return dispo


def charger_keras(chemin, nom):
    """Charge un modèle Keras enregistré (.keras).

    1) chargement normal (load_model) ;
    2) si la version de Keras du PC est différente de celle de Colab, la
       configuration enregistrée peut être illisible : on reconstruit alors
       l'architecture avec le code du projet (src/dl_models.py) et on ne charge
       que les POIDS, dont le format ne dépend pas de la version.
    """
    import keras
    from . import dl_models

    try:
        return keras.models.load_model(chemin, compile=False)
    except Exception as erreur:
        constructeurs = {
            "cnn_baseline": lambda: dl_models.construire_cnn_baseline(),
            "efficientnetb0": lambda: dl_models.construire_transfer("efficientnetb0", poids=None),
            "resnet50": lambda: dl_models.construire_transfer("resnet50", poids=None),
            "extracteur_efficientnetb0": lambda: dl_models.construire_extracteur(poids=None),
        }
        if nom not in constructeurs:
            raise
        print(f"[{nom}] load_model impossible ({type(erreur).__name__}) : "
              "reconstruction de l'architecture et chargement des poids.")
        modele = constructeurs[nom]()
        modele.load_weights(chemin)
        return modele


def charger_predicteur(nom):
    resultat = modeles_disponibles()[nom]
    chemin = config.ROOT_DIR / resultat["chemin_modele"]
    famille = resultat["famille"]

    if famille == "ML":
        return Predicteur(nom, famille, joblib.load(chemin), infos=resultat)

    if famille == "Hybride":
        chemin_ext = config.ROOT_DIR / resultat["infos"]["chemin_extracteur"]
        extracteur = charger_keras(chemin_ext, chemin_ext.stem)
        return Predicteur(nom, famille, joblib.load(chemin), extracteur=extracteur, infos=resultat)
    return Predicteur(nom, famille, charger_keras(chemin, nom), infos=resultat)
