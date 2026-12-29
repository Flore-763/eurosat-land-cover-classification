"""
dl_models.py — Architectures Deep Learning (Keras), dans l'esprit du TP6.

Choix de conception important : chaque modèle reçoit directement l'image brute
(64 x 64 x 3, pixels entiers 0..255). La normalisation, le redimensionnement et
l'augmentation de données sont des COUCHES du modèle. Avantages :
  - le fichier .keras est autonome : l'application n'a aucun prétraitement à refaire ;
  - impossible d'oublier ou de mal reproduire un prétraitement à la prédiction ;
  - l'augmentation n'est active qu'à l'entraînement (Keras la désactive en inférence).
"""
import numpy as np
import tensorflow as tf
import keras
from keras import layers

from . import config


# Couche de prétraitement ResNet50 (mode « caffe » : RGB -> BGR puis centrage)
# Au TP6 on utilisait layers.Lambda(preprocess_input) : cela oblige ensuite à
# recharger le modèle avec safe_mode=False. Une petite couche enregistrée
# (sérialisable) évite ce problème.
@keras.saving.register_keras_serializable(package="eurosat")
class PretraitementResNet(layers.Layer):
    MOYENNE_BGR = (103.939, 116.779, 123.68)

    def call(self, x):
        x = tf.cast(x, tf.float32)
        x = x[..., ::-1]                       # RGB -> BGR
        return x - tf.constant(self.MOYENNE_BGR, dtype=tf.float32)


# Augmentation de données adaptée aux images satellites
def bloc_augmentation():
    """Une image vue du ciel n'a pas de « haut » ni de « bas » : on peut la retourner
    et la tourner librement sans changer sa classe. On ajoute une légère variation
    de contraste (conditions d'éclairage / atmosphère différentes)."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.25, fill_mode="reflect"),
        layers.RandomContrast(0.1),
    ], name="augmentation")


# 1. CNN baseline (conçu et entraîné de zéro) — architecture inspirée du TP6
def construire_cnn_baseline(augmentation=True):
    entree = keras.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 3), name="image")
    x = layers.Rescaling(1.0 / 255, name="normalisation")(entree)   # [0, 255] -> [0, 1]
    if augmentation:
        x = bloc_augmentation()(x)

    for i, (filtres, drop) in enumerate([(32, 0.25), (64, 0.25), (128, 0.3)], start=1):
        x = layers.Conv2D(filtres, 3, padding="same", activation="relu", name=f"conv{i}a")(x)
        x = layers.BatchNormalization(name=f"bn{i}a")(x)
        x = layers.Conv2D(filtres, 3, padding="same", activation="relu", name=f"conv{i}b")(x)
        x = layers.BatchNormalization(name=f"bn{i}b")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
        x = layers.Dropout(drop, name=f"drop{i}")(x)

    x = layers.Conv2D(256, 3, padding="same", activation="relu", name="conv4")(x)   # 8x8x256
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", name="fc")(x)
    x = layers.Dropout(0.4, name="drop_fc")(x)
    sortie = layers.Dense(config.NUM_CLASSES, activation="softmax", name="sortie")(x)
    return keras.Model(entree, sortie, name="cnn_baseline")


# 2. Transfer Learning : EfficientNetB0 et ResNet50 (pré-entraînés sur ImageNet)
def construire_transfer(nom_backbone="efficientnetb0", poids="imagenet", augmentation=True):
    """Backbone gelé + tête de classification (même tête que le TP6).

    Les images 64x64 sont agrandies en 128x128 (INTER bilinéaire) : les réseaux
    pré-entraînés ont été appris sur des images plus grandes et leurs filtres
    fonctionnent mieux quand les objets ne sont pas trop petits.
    """
    taille = config.TL_SIZE
    entree = keras.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 3), name="image")
    x = layers.Resizing(taille, taille, interpolation="bilinear", name="agrandissement")(entree)
    if augmentation:
        x = bloc_augmentation()(x)

    if nom_backbone == "efficientnetb0":
        # EfficientNet contient déjà sa propre normalisation : il attend des pixels 0..255
        backbone = keras.applications.EfficientNetB0(
            include_top=False, weights=poids, input_shape=(taille, taille, 3))
    elif nom_backbone == "resnet50":
        x = PretraitementResNet(name="pretraitement_resnet")(x)
        backbone = keras.applications.ResNet50(
            include_top=False, weights=poids, input_shape=(taille, taille, 3))
    else:
        raise ValueError(nom_backbone)

    # Remarque : on ne renomme PAS le backbone (name=...) car Keras utilise son nom
    # pour retrouver le fichier de poids ImageNet à télécharger.
    backbone.trainable = False          # phase 1 : on gèle les poids pré-entraînés
    x = backbone(x, training=False)     # BatchNorm du backbone en mode inférence

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn_tete")(x)
    x = layers.Dropout(0.3, name="drop1")(x)
    x = layers.Dense(256, activation="relu", name="fc")(x)
    x = layers.Dropout(0.4, name="drop2")(x)
    sortie = layers.Dense(config.NUM_CLASSES, activation="softmax", name="sortie")(x)
    return keras.Model(entree, sortie, name=f"tl_{nom_backbone}")


def trouver_backbone(modele):
    """Retourne le réseau pré-entraîné inclus dans le modèle (None pour le CNN baseline)."""
    for couche in modele.layers:
        if isinstance(couche, keras.Model) and couche.name != "augmentation":
            return couche
    return None


def degeler_pour_fine_tuning(modele, n_couches=30):
    """Phase 2 (fine-tuning) : on dégèle les n dernières couches du backbone.
    Les couches BatchNormalization restent gelées (recommandation Keras) pour ne
    pas détruire les statistiques apprises sur ImageNet avec de petits lots."""
    backbone = trouver_backbone(modele)
    backbone.trainable = True
    for couche in backbone.layers[:-n_couches]:
        couche.trainable = False
    for couche in backbone.layers:
        if isinstance(couche, layers.BatchNormalization):
            couche.trainable = False
    return modele


# 3. Extracteur pour l'approche hybride (CNN pré-entraîné + SVM)
def construire_extracteur(poids="imagenet"):
    """EfficientNetB0 gelé -> vecteur de 1280 caractéristiques par image."""
    taille = config.TL_SIZE
    entree = keras.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 3), name="image")
    x = layers.Resizing(taille, taille, interpolation="bilinear")(entree)
    backbone = keras.applications.EfficientNetB0(
        include_top=False, weights=poids, input_shape=(taille, taille, 3), pooling="avg")
    backbone.trainable = False
    sortie = backbone(x, training=False)
    return keras.Model(entree, sortie, name="extracteur_efficientnetb0")


# Outils
def dataset_tf(X, y, batch_size=64, melanger=False):
    """tf.data à partir des tableaux uint8 (pas de copie float32 de tout le jeu en mémoire)."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if melanger:
        ds = ds.shuffle(len(X), seed=config.GRAINE, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def callbacks_standard(chemin_checkpoint, patience=6):
    """Mêmes callbacks que le TP6 : EarlyStopping, ModelCheckpoint, ReduceLROnPlateau."""
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(chemin_checkpoint), monitor="val_accuracy",
                                        save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2,
                                          min_lr=1e-6, verbose=1),
    ]


def fusionner_historiques(*historiques):
    """Concatène les historiques de plusieurs appels à fit() (phase 1 + fine-tuning)."""
    h = {}
    for hist in historiques:
        for k, v in hist.history.items():
            h.setdefault(k, []).extend(v)
    return h


# Grad-CAM : quelles zones de l'image ont guidé la décision ?
def gradcam(modele, image, classe=None):
    """Carte Grad-CAM (H x W dans [0, 1]) pour une image uint8 64x64x3.

    Fonctionne pour le CNN baseline (dernière couche « conv4 ») et pour les modèles
    de transfer learning (dernière couche convolutive du backbone).
    """
    x = tf.convert_to_tensor(image[None].astype("float32"))
    backbone = trouver_backbone(modele)

    if backbone is not None:
        derniere_conv = [l for l in backbone.layers if len(l.output.shape) == 4][-1]
        sous_modele = keras.Model(backbone.inputs, [derniere_conv.output, backbone.output])

    with tf.GradientTape() as tape:
        cartes = None
        for couche in modele.layers[1:]:          # on saute la couche Input
            if couche is backbone:
                cartes, x = sous_modele(x, training=False)
                tape.watch(cartes)
            else:
                x = couche(x, training=False)
                if backbone is None and couche.name == "conv4":
                    cartes = x
                    tape.watch(cartes)
        probas = x
        if classe is None:
            classe = int(tf.argmax(probas[0]))
        score = probas[:, classe]

    grads = tape.gradient(score, cartes)
    poids = tf.reduce_mean(grads, axis=(0, 1, 2))            # importance de chaque filtre
    cam = tf.nn.relu(tf.reduce_sum(cartes[0] * poids, axis=-1)).numpy()
    cam = cam / (cam.max() + 1e-8)
    import cv2
    cam = cv2.resize(cam, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cam, classe, probas.numpy()[0]
