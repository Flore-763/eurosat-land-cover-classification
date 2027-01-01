# Classification de l'occupation du sol avec EuroSAT

## Présentation du projet

Ce projet porte sur la classification d'images satellites
à partir du jeu de données EuroSAT RGB.

L'objectif est d'identifier la catégorie dominante
d'occupation du sol dans une image satellite et de faciliter
l'organisation des archives d'images satellites.

## Jeu de données

EuroSAT RGB contient 27 000 extraits d'images satellites
répartis en 10 classes d'occupation du sol.

Chaque image a une résolution de 64 × 64 pixels.

## Méthodologie

Le projet étudie plusieurs approches :

### Apprentissage automatique (Machine Learning)
- k plus proches voisins (kNN)
- Machine à vecteurs de support (SVM)
- Arbre de décision (CART)
- Forêt aléatoire

L'extraction des caractéristiques comprend :
- Descripteurs de couleur
- Motifs binaires locaux (LBP)
- Matrice de cooccurrence des niveaux de gris (GLCM)
- Histogramme des gradients orientés (HOG)

### Apprentissage profond (Deep Learning)
- CNN entraîné à partir de zéro
- EfficientNetB0
- ResNet50
- Approche hybride EfficientNetB0 + SVM

## Évaluation

Les modèles sont comparés selon :
- L'exactitude
- La précision macro
- Le rappel macro
- Le F1-score macro
- Le temps d'inférence
- Les matrices de confusion

Les expériences utilisent un même découpage stratifié
en ensembles d'entraînement, de validation et de test
(70 % / 15 % / 15 %).

## Application

Une application Streamlit propose :

- La classification d'une image satellite
- La classification d'images par lot
- La comparaison des modèles
- L'analyse des erreurs
- La visualisation du niveau de confiance
- La visualisation Grad-CAM

## Structure du projet

```text
eurosat-land-cover-classification/
├── app/
├── src/
|__ docs/
├── notebooks/
├── results/
├── models/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
git clone https://github.com/TON-USERNAME/eurosat-land-cover-classification.git

cd eurosat-land-cover-classification

python -m venv .venv

pip install -r requirements.txt
```

## Lancer l'application

```bash
streamlit run app/app.py
```
## lien  de l'application déployée sur streamlit
https://eurosat-satellite-image-classification.streamlit.app/

Le rapport et le ppt de présentation du projet dans le dossier docs.


## Technologies

Python, NumPy, Pandas, OpenCV, Scikit-learn,
TensorFlow, Keras, Matplotlib et Streamlit.

## Auteures

EL YAMANI Oumaima
SIMPORE Windpouiré Flore

## Projet académique

IDSI3 - FSTM