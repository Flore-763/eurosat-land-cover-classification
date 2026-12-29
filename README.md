# Projet 6 : Classification de scènes dans des images satellites (EuroSAT RGB)

**Module :** Apprentissage automatique pour le traitement d'images (FI – IDSI3, S5)

L'application attribue à un extrait d'image satellite (Sentinel-2) son **type de paysage dominant** parmi 10 catégories :
cultures annuelles, forêt, végétation herbacée, autoroute, zone industrielle, pâturage, cultures permanentes,
zone résidentielle, rivière, mer/lac. Elle le range aussi dans 4 grands thèmes : agricole, naturel, eau, artificialisé.

**Usage visé :** trier automatiquement une archive d'extraits satellites pour une étude d'occupation du sol
(aménagement du territoire, suivi de l'artificialisation des terres).

---

## Structure du projet

```
projet_eurosat/
├── README.md
├── requirements.txt
├── src/                         # code commun (importé par les notebooks et l'application)
│   ├── config.py                # chemins, classes, graine, tailles : conditions communes
│   ├── data.py                  # téléchargement, découpage 70/15/15 stratifié, chargement
│   ├── features.py              # caractéristiques ML : couleur, LBP, GLCM, HOG
│   ├── dl_models.py             # CNN baseline, EfficientNetB0, ResNet50, extracteur, Grad-CAM
│   ├── evaluation.py            # métriques identiques pour toutes les approches
│   └── predicteur.py            # interface de prédiction unique (ML / DL / hybride)
├── notebooks/
│   ├── 01_exploration_donnees.ipynb   # usage, données, découpage, analyse couleur/texture
│   ├── 02_approches_ML.ipynb          # pixels bruts, caractéristiques, kNN/SVM/CART/RF, ablation
│   ├── 03_approches_DL.ipynb          # CNN, transfer learning + fine-tuning, hybride (Colab GPU)
│   └── 04_comparaison_analyse.ipynb   # comparaison, McNemar, erreurs, Grad-CAM, galerie
├── app/
│   └── app.py                   # application Streamlit de démonstration
├── data/                        # EuroSAT + split.csv + caches .npz (créés automatiquement)
├── models/ml, models/dl/        # modèles entraînés (créés par les notebooks)
└── results/                     # résultats JSON, prédictions, figures pour le rapport
```

## Approches comparées (dans les mêmes conditions)

| Famille | Modèle | Entrée |
|---|---|---|
| ML (baseline) | kNN, SVM | pixels bruts + ACP (100) |
| ML | kNN, SVM (RBF), CART, Random Forest | 458 caractéristiques : histogrammes RGB/HSV, µ et contraste RMS, LBP, GLCM, HOG |
| DL | CNN baseline (de zéro) | image 64×64 + augmentation |
| DL | EfficientNetB0, ResNet50 (transfer learning, 2 phases avec fine-tuning) | image agrandie en 128×128 + augmentation |
| Hybride | EfficientNetB0 gelé + SVM | 1 280 caractéristiques profondes |

**Conditions communes :** même découpage stratifié 70/15/15 (`data/split.csv`, graine 42), même ensemble de test,
hyperparamètres choisis **uniquement** sur la validation, mêmes métriques (accuracy, précision, rappel, F1 macro,
F1 par classe, temps d'entraînement, temps de prédiction, taille du modèle).

---

## Ordre d'exécution

### Étape 1 : installation (en local)
Python 3.10 à 3.12 conseillé.
```bash
pip install -r requirements.txt
```

### Étape 2 : notebooks 01 et 02 (en local, CPU)
Ouvrir `notebooks/01_exploration_donnees.ipynb` et tout exécuter. Le notebook télécharge EuroSAT RGB (~95 Mo),
crée le découpage et met les images en cache (`data/eurosat_64.npz`).

Si le téléchargement automatique échoue, téléchargez `EuroSAT_RGB.zip` depuis Zenodo
(https://zenodo.org/records/7711810) et décompressez-le dans `data/`.

Ensuite, exécuter `02_approches_ML.ipynb` (≈ 15 à 30 min selon la machine).

### Étape 3 : notebook 03 (Google Colab, GPU)
1. Copier tout le dossier `projet_eurosat/` (avec `data/eurosat_64.npz` et `data/split.csv`) dans `MyDrive/`.
2. Ouvrir `notebooks/03_approches_DL.ipynb` dans Colab.
3. Exécution → Modifier le type d'exécution → **GPU T4**.
4. Tout exécuter (≈ 30 à 60 min). Les modèles sont enregistrés dans `models/` sur le Drive.
5. Rapatrier `models/` et `results/` dans la copie locale du projet.

> Si le chemin de votre Drive est différent, modifiez la ligne `os.chdir(...)` de la première cellule.

### Étape 4 : notebook 04 (en local ou sur Colab)
Il compare toutes les approches, choisit la solution, analyse les erreurs et prépare la galerie de l'application.

### Étape 5 : application
Depuis la racine du projet :
```bash
streamlit run app/app.py
```
- **Classer des images** : importer un ou plusieurs extraits et lire la catégorie, le thème, la confiance et le top 5.
  Avec plusieurs images, on obtient un tableau de classement exportable en CSV.
- **Galerie** : prédictions de la solution retenue sur le test, avec un filtre par classe et un filtre bonnes prédictions / erreurs.
- **Comparaison des méthodes** : tableau comparatif et figures des notebooks.

---

## Vérifier rapidement que tout fonctionne
Pour tester le code de bout en bout en quelques minutes (résultats non significatifs) :
```bash
# Linux / macOS
QUICK_TEST=1 jupyter nbconvert --to notebook --execute --inplace notebooks/02_approches_ML.ipynb
# Windows (PowerShell)
$env:QUICK_TEST="1"; jupyter nbconvert --to notebook --execute --inplace notebooks/02_approches_ML.ipynb
```
**Pensez à relancer ensuite sans `QUICK_TEST`** pour obtenir les vrais résultats du rapport.

---

## Correspondance avec le rapport (30 pages)

| Section du rapport | Où trouver le contenu |
|---|---|
| Résumé | chiffres clés du notebook 04 (solution retenue, F1, accuracy) |
| Introduction | usage concret (en-tête du notebook 01), enjeux, objectifs |
| Données | notebook 01 : figures `01_*.png`, tableau des classes, découpage |
| Méthode : ML | notebook 02 : tableau des descripteurs, `02_illustration_descripteurs.png`, protocole de réglage |
| Méthode : DL | notebook 03 : architectures, augmentation, 2 phases du transfer learning, hybride |
| Résultats expérimentaux | notebook 04 : `tableau_comparatif.csv`, `04_comparaison_globale.png`, `04_f1_par_classe.png`, McNemar |
| Analyse des erreurs | notebook 04 : matrice de confusion, paires confondues, erreurs, confiance, Grad-CAM |
| Conclusion | choix justifié, limites, perspectives (bandes multispectrales EuroSAT MS, ViT, ensemble de modèles) |

Toutes les figures sont enregistrées en 150 dpi dans `results/figures/`.

## Référence
P. Helber, B. Bischke, A. Dengel, D. Borth. *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and
Land Cover Classification.* IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2019.
