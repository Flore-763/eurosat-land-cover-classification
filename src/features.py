"""
features.py — Extraction de caractéristiques « faites à la main » pour les modèles ML.

Un modèle ML classique (kNN, SVM, CART, Random Forest) ne voit pas l'image :
il reçoit un vecteur de descripteurs. On combine trois familles de descripteurs,
chacune répondant à une question différente sur le paysage :

  1. COULEUR   (cours 4 : caractéristiques photométriques et de couleur)
     - histogrammes normalisés par canal RGB (cv2.calcHist)
     - histogrammes HSV (teinte / saturation / valeur)
     - statistiques : intensité moyenne µ et contraste RMS (écart-type) par canal
     -> « Quelles couleurs sont présentes ? » (eau bleue, forêt vert foncé, ville grise)

  2. TEXTURE
     - LBP (Local Binary Patterns) : micro-motifs locaux
     - GLCM (matrice de co-occurrence) : contraste, homogénéité, énergie, corrélation…
     -> « La surface est-elle lisse (lac) ou granuleuse (forêt, ville) ? »

  3. FORME / ORIENTATION
     - HOG (Histogram of Oriented Gradients) : orientation des contours
     -> « Y a-t-il des lignes droites (route, rivière, rangées de vergers) ? »
"""
import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

# 1. Couleur
BINS_RGB = 16
BINS_HSV = (18, 8, 8)   # H est codé sur [0, 180[ par OpenCV


def hist_rgb(img):
    """Histogramme normalisé de chaque canal R, G, B (16 classes chacun) -> 48 valeurs."""
    feats = []
    for c in range(3):
        h = cv2.calcHist([img], [c], None, [BINS_RGB], [0, 256]).ravel()
        feats.append(h / h.sum())          # histogramme normalisé : proportions
    return np.concatenate(feats)


def hist_hsv(img):
    """Histogrammes normalisés H, S, V -> 18 + 8 + 8 = 34 valeurs."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    plages = ([0, 180], [0, 256], [0, 256])
    feats = []
    for c in range(3):
        h = cv2.calcHist([hsv], [c], None, [BINS_HSV[c]], plages[c]).ravel()
        feats.append(h / h.sum())
    return np.concatenate(feats)


def stats_couleur(img):
    """Intensité moyenne µ et contraste RMS (écart-type) par canal RGB et HSV -> 12 valeurs."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    feats = []
    for espace in (img, hsv):
        x = espace.reshape(-1, 3).astype(np.float32)
        feats.extend(x.mean(axis=0) / 255.0)
        feats.extend(x.std(axis=0) / 255.0)
    return np.array(feats, dtype=np.float32)


# 2. Texture
LBP_PARAMS = ((8, 1), (16, 2))      # (P voisins, rayon R)
GLCM_DISTANCES = (1, 2)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


def lbp(gris):
    """Histogrammes LBP « uniformes » à deux échelles -> (8+2) + (16+2) = 28 valeurs."""
    feats = []
    for P, R in LBP_PARAMS:
        codes = local_binary_pattern(gris, P, R, method="uniform")
        h, _ = np.histogram(codes, bins=P + 2, range=(0, P + 2))
        feats.append(h / h.sum())
    return np.concatenate(feats)


def glcm(gris):
    """Propriétés de Haralick moyennées sur 4 orientations, pour 2 distances -> 12 valeurs."""
    g = (gris // 8).astype(np.uint8)    # 32 niveaux de gris : matrice plus stable
    M = graycomatrix(g, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
                     levels=32, symmetric=True, normed=True)
    feats = [graycoprops(M, p).mean(axis=1) for p in GLCM_PROPS]   # moyenne sur les angles
    return np.concatenate(feats)


# 3. Forme / orientation
def hog_feats(gris):
    """HOG : 9 orientations, cellules 16x16, blocs 2x2 -> 3x3 blocs x 4 x 9 = 324 valeurs."""
    return hog(gris, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)


# Assemblage
# Indices des groupes dans le vecteur final (utile pour l'étude d'ablation)
GROUPES_FEATURES = {
    "couleur": (0, 48 + 34 + 12),
    "texture": (94, 94 + 28 + 12),
    "hog": (134, 134 + 324),
}
DIM_FEATURES = 458


def extraire_une_image(img):
    """Vecteur de 458 caractéristiques pour une image RGB uint8 (64 x 64)."""
    gris = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    v = np.concatenate([
        hist_rgb(img), hist_hsv(img), stats_couleur(img),   # couleur : 94
        lbp(gris), glcm(gris),                              # texture : 40
        hog_feats(gris),                                    # HOG     : 324
    ]).astype(np.float32)
    return v


def extraire(X, n_jobs=-1, taille_lot=500):
    """Extrait les caractéristiques d'un tableau d'images (N, 64, 64, 3) en parallèle."""
    lots = [X[i:i + taille_lot] for i in range(0, len(X), taille_lot)]
    res = Parallel(n_jobs=n_jobs)(
        delayed(lambda lot: np.stack([extraire_une_image(im) for im in lot]))(lot)
        for lot in lots
    )
    return np.concatenate(res)


def noms_features():
    """Noms lisibles des 458 caractéristiques (pour l'importance des variables)."""
    noms = []
    noms += [f"RGB_{c}_{i}" for c in "RGB" for i in range(BINS_RGB)]
    noms += [f"HSV_{c}_{i}" for c, n in zip("HSV", BINS_HSV) for i in range(n)]
    noms += [f"{s}_{c}" for esp in ("RGB", "HSV") for s in ("moy", "std") for c in esp]
    noms += [f"LBP_P{P}_{i}" for P, _ in LBP_PARAMS for i in range(P + 2)]
    noms += [f"GLCM_{p}_d{d}" for p in GLCM_PROPS for d in GLCM_DISTANCES]
    noms += [f"HOG_{i}" for i in range(324)]
    return noms
