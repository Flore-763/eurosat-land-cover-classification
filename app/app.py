
"""
Application de démonstration — Classification de scènes satellites (EuroSAT RGB)

Lancement (depuis la racine du projet) :
    streamlit run app/app.py

Pages :
  Présentation          le projet, les données, la démarche, les chiffres clés
  Classer une image     import ou exemple -> paysage, thème, confiance, Grad-CAM
  Trier une archive     plusieurs images -> tableau de classement exportable
  Comparer les méthodes ML vs DL dans les mêmes conditions, test de McNemar
  Analyser les erreurs  matrice de confusion, paires confondues, galerie
  À propos              méthode, limites, références
"""
import io
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from scipy.stats import chi2

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib.metadata as metadata
import sys

print("=== ENVIRONNEMENT STREAMLIT ===")
print("Python :", sys.version)

for package in ["tensorflow", "keras", "numpy", "scikit-learn"]:
    try:
        print(package, ":", metadata.version(package))
    except metadata.PackageNotFoundError:
        print(package, ": NON INSTALLÉ")

import ui                                                          # noqa: E402
from src import config                                             # noqa: E402
from src.data import redimensionner                                # noqa: E402
from src.evaluation import charger_resultats, charger_predictions  # noqa: E402
from src.predicteur import charger_predicteur, modeles_disponibles  # noqa: E402



st.set_page_config(page_title="Scènes satellites · EuroSAT", page_icon="🛰️", layout="wide")
st.markdown(ui.css(), unsafe_allow_html=True)

FR = config.CLASSES_FR
THEME_DE = {c: g for g, cl in config.GROUPES.items() for c in cl}
NOMS_LISIBLES = {
    "resnet50": "ResNet50 (transfer learning)",
    "efficientnetb0": "EfficientNetB0 (transfer learning)",
    "cnn_baseline": "CNN entraîné de zéro",
    "hybride_effnet_svm": "Hybride EfficientNetB0 + SVM",
    "svm": "SVM sur caractéristiques",
    "random_forest": "Random Forest sur caractéristiques",
    "knn": "kNN sur caractéristiques",
    "cart": "CART sur caractéristiques",
    "svm_pixels": "SVM sur pixels bruts",
    "knn_pixels": "kNN sur pixels bruts",
}


def nom_lisible(n):
    return NOMS_LISIBLES.get(n, n)


# Données mises en cache
@st.cache_resource(show_spinner="Chargement du modèle…")
def predicteur(nom):
    return charger_predicteur(nom)


@st.cache_data
def resultats():
    df = charger_resultats()
    # on ne garde que les vrais résultats de modèles (meilleur_modele.json n'en est pas un)
    if not df.empty:
        df = df[df["f1_par_classe"].apply(lambda v: isinstance(v, dict))].reset_index(drop=True)
    fichier = config.RESULTS_DIR / "tableau_comparatif.csv"
    if not df.empty and fichier.exists():
        t = pd.read_csv(fichier)
        col = "Prédiction même machine (ms/img)"
        if col in t.columns:
            df = df.merge(t[["Modèle", col]].rename(columns={"Modèle": "nom", col: "temps_meme_machine"}),
                          on="nom", how="left")
    return df


@st.cache_data
def galerie():
    f = config.RESULTS_DIR / "galerie.npz"
    if not f.exists():
        return None
    g = np.load(f)
    return {k: g[k] for k in g.files}


@st.cache_data
def predictions(nom):
    try:
        return charger_predictions(nom)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def probas_demo(nom):
    """Prédictions sur les images d'exemple, gardées en mémoire : instantané à partir du 2e affichage."""
    return predicteur(nom).predire_probas(galerie()["images"])


def solution_retenue():
    f = config.RESULTS_DIR / "meilleur_modele.json"
    if f.exists():
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)["nom"]
    return None


def exemples_par_classe(g):
    """Un exemple bien classé par classe (pour la mosaïque et les essais)."""
    ex = {}
    for k in range(config.NUM_CLASSES):
        idx = np.where((g["y_true"] == k) & (g["y_pred"] == k))[0]
        if not len(idx):
            idx = np.where(g["y_true"] == k)[0]
        if len(idx):
            ex[k] = int(idx[0])
    return ex


def choisir_exemple(i, fichier_id):
    st.session_state["exemple"] = i
    st.session_state["dernier_fichier"] = fichier_id


def lire_image_importee(fichier):
    return np.array(Image.open(io.BytesIO(fichier.getvalue())).convert("RGB"))


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def style_graphique(chart):
    return (chart.configure(font="Archivo, system-ui, Segoe UI, sans-serif")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=ui.ENCRE, titleColor=ui.ENCRE_2, gridColor="#DDE3E1",
                            domainColor=ui.ENCRE_2, labelFontSize=12, titleFontSize=12,
                            labelLimit=280, labelOverlap=False)
            .configure_legend(labelFontSize=12, titleFontSize=12))


def graphique_probas(p, k=5):
    ordre = np.argsort(p)[::-1][:k]
    df = pd.DataFrame({
        "Catégorie": [FR[config.CLASSES[i]] for i in ordre],
        "Probabilité": p[ordre],
        "couleur": [ui.COULEURS_CLASSES[config.CLASSES[i]] for i in ordre],
    })
    base = alt.Chart(df).encode(
        y=alt.Y("Catégorie:N", sort=None, title=None),
        x=alt.X("Probabilité:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1])))
    barres = base.mark_bar(height=18).encode(color=alt.Color("couleur:N", scale=None))
    texte = base.mark_text(align="left", dx=5, color=ui.ENCRE).encode(text=alt.Text("Probabilité:Q", format=".1%"))
    return style_graphique((barres + texte).properties(height=alt.Step(32)))


def mcnemar(y, a, b):
    ok_a, ok_b = a == y, b == y
    n01, n10 = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b))
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if (n01 + n10) else 0.0
    return n01, n10, stat, float(chi2.sf(stat, 1))


# Barre latérale : navigation et réglages
dispo = modeles_disponibles()
retenue = solution_retenue()
df_res = resultats()
G = galerie()

st.sidebar.title("Scènes satellites")
st.sidebar.caption("Projet 6 : apprentissage automatique pour le traitement d'images (IDSI3)")
page = st.sidebar.radio("Navigation", [
    "Présentation", "Classer une image", "Trier une archive",
    "Comparer les méthodes", "Analyser les erreurs", "À propos"], label_visibility="collapsed")

st.sidebar.divider()
st.sidebar.subheader("Réglages de la prédiction")
if not dispo:
    st.error("Aucun modèle entraîné n'a été trouvé dans `models/`. Exécutez les notebooks 02 et 03, "
             "puis copiez les dossiers `models/` et `results/` dans le projet.")
    st.stop()

noms = sorted(dispo, key=lambda n: -dispo[n]["f1_macro"])
nom_modele = st.sidebar.selectbox(
    "Modèle", noms, index=noms.index(retenue) if retenue in noms else 0,
    format_func=lambda n: nom_lisible(n) + ("  ★" if n == retenue else ""))
seuil = st.sidebar.slider("Seuil de confiance", 0.0, 1.0, 0.70, 0.05,
                          help="Sous ce seuil, la prédiction est signalée comme à vérifier.")
r = dispo[nom_modele]
st.sidebar.markdown(f"Exactitude sur le test : **{100 * r['accuracy']:.2f} %**  \n"
                    f"F1 macro : **{100 * r['f1_macro']:.2f} %**")
if retenue:
    st.sidebar.caption("★ solution retenue après la comparaison des méthodes")


def charger_modele_courant():
    try:
        return predicteur(nom_modele)
    except Exception as e:  # message clair plutôt qu'une trace Python
        st.error(f"Le modèle « {nom_lisible(nom_modele)} » n'a pas pu être chargé : {type(e).__name__}. "
                 "Vérifiez que les versions de TensorFlow, Keras et scikit-learn correspondent à celles de "
                 "Colab (voir README), ou choisissez un autre modèle.")
        with st.expander("Détail technique"):
            st.code(str(e)[:2000])
        st.stop()


# PRÉSENTATION
if page == "Présentation":
    html(ui.cartouche(
        "Classification de scènes satellites",
        "Reconnaître le paysage dominant d'un extrait Sentinel-2 pour trier automatiquement une archive "
        "d'images destinée à une étude d'occupation du sol.",
        ["<b>EuroSAT RGB</b>", "27 000 extraits de 64 × 64 pixels", "10 m par pixel, 10 classes"]))

    if G is not None:
        ex = exemples_par_classe(G)
        tuiles = "".join(
            f'<figure><img src="{ui.png_base64(G["images"][i], 192)}" alt="{FR[config.CLASSES[k]]}">'
            f'<figcaption style="--c:{ui.COULEURS_CLASSES[config.CLASSES[k]]}">{FR[config.CLASSES[k]]}</figcaption></figure>'
            for k, i in ex.items())
        html(f'<div class="mosaique">{tuiles}</div>')
        st.caption("Un extrait de chaque classe, issu de l'ensemble de test (640 m × 640 m au sol).")

    st.markdown("## La démarche")
    html("""<div class="etapes">
      <div><div class="num">1</div><div class="titre">Données</div><div class="texte">
        Découpage stratifié 70 / 15 / 15, identique pour toutes les méthodes.</div></div>
      <div><div class="num">2</div><div class="titre">Machine Learning</div><div class="texte">
        458 caractéristiques (couleur, LBP, GLCM, HOG), puis kNN, SVM, CART et Random Forest.</div></div>
      <div><div class="num">3</div><div class="titre">Deep Learning</div><div class="texte">
        CNN entraîné de zéro, transfer learning EfficientNetB0 et ResNet50, approche hybride.</div></div>
      <div><div class="num">4</div><div class="titre">Comparaison</div><div class="texte">
        Mêmes métriques sur le même test, test de McNemar, analyse des confusions.</div></div>
    </div>""")

    if not df_res.empty:
        meilleur = df_res.iloc[0]
        ml = df_res[df_res["famille"] == "ML"]
        st.markdown("## Résultats")
        blocs = [
            (nom_lisible(retenue or meilleur["nom"]).split(" (")[0], "solution retenue"),
            (f"{100 * meilleur['accuracy']:.1f} %", "exactitude sur 4 050 images de test"),
            (f"{100 * meilleur['f1_macro']:.1f} %", "F1 macro"),
        ]
        if not ml.empty:
            blocs.append((f"{100 * ml.iloc[0]['accuracy']:.1f} %", f"meilleur ML ({nom_lisible(ml.iloc[0]['nom']).split(' sur')[0]})"))
        blocs.append((str(len(df_res)), "modèles comparés"))
        html('<div class="chiffres">' + "".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in blocs) + "</div>")

    st.markdown("## Les quatre thèmes d'occupation du sol")
    cols = st.columns(4)
    for col, (theme, classes) in zip(cols, config.GROUPES.items()):
        with col:
            st.markdown(f"### {theme}")
            html(ui.legende(classes, FR))

# CLASSER UNE IMAGE
elif page == "Classer une image":
    html(ui.cartouche(
        "Classer une image",
        "Importez un extrait satellite ou choisissez un exemple. Le modèle indique le paysage dominant, "
        "son thème et son niveau de confiance.",
        [f"Modèle : <b>{nom_lisible(nom_modele)}</b>", f"Famille : {r['famille']}"]))

    fichier = st.file_uploader("Importer un extrait (JPG, PNG ou TIF)", type=["jpg", "jpeg", "png", "tif", "tiff"])

    # Choix de l'image : un nouvel import l'emporte sur l'exemple
    image, nom_source, vraie_classe = None, None, None
    if fichier is not None and st.session_state.get("dernier_fichier") != fichier.file_id:
        st.session_state.pop("exemple", None)
    if "exemple" in st.session_state and G is not None:
        i = st.session_state["exemple"]
        image, nom_source, vraie_classe = G["images"][i], "exemple du jeu de test", int(G["y_true"][i])
    elif fichier is not None:
        image, nom_source = lire_image_importee(fichier), fichier.name

    if image is None:
        st.info("Importez une image ou cliquez sur un exemple pour lancer la classification.")
    else:
        with st.spinner("Classification en cours…"):
            pred = charger_modele_courant()
            image64 = redimensionner(image)
            p = pred.predire_probas(image64)[0]
        k = int(p.argmax())
        cls = config.CLASSES[k]
        couleur = ui.COULEURS_CLASSES[cls]

        st.divider()
        c1, c2 = st.columns([1, 1.35], gap="large")
        with c1:
            html(ui.cadre_image(image64, 320))
            st.caption(f"Source : {nom_source}" + (f" ({image.shape[1]} × {image.shape[0]} px, ramenée à 64 × 64)"
                                                  if image.shape[:2] != (64, 64) else ""))
        with c2:
            html(f"""<div class="resultat" style="--c:{couleur}">
                <div class="classe">{FR[cls]}</div>
                <div class="theme">Thème : {THEME_DE[cls]}</div>
                <div class="confiance">Confiance <b>{100 * p[k]:.1f} %</b>
                  <div class="jauge"><div style="width:{100 * p[k]:.1f}%"></div></div></div>
            </div>""")
            if p[k] < seuil:
                second = config.CLASSES[int(np.argsort(p)[-2])]
                html(f'<div class="note incertaine">Prédiction à vérifier : la confiance est sous le seuil de '
                     f'{100 * seuil:.0f} %. Deuxième hypothèse : {FR[second]}.</div>')
            if vraie_classe is not None:
                ok = vraie_classe == k
                html(f'<div class="note{"" if ok else " incertaine"}">Classe réelle de cet exemple : '
                     f'<b>{FR[config.CLASSES[vraie_classe]]}</b> ({"bonne réponse" if ok else "erreur du modèle"}).</div>')
            st.markdown("**Les cinq catégories les plus probables**")
            st.altair_chart(graphique_probas(p), width="stretch")

        if r["famille"] == "DL":
            st.divider()
            if st.toggle("Montrer les zones qui ont guidé la décision (Grad-CAM)"):
                from matplotlib import colormaps
                from src.dl_models import gradcam
                with st.spinner("Calcul de la carte Grad-CAM…"):
                    cam, _, _ = gradcam(pred.objet, image64, classe=k)
                chaleur = (colormaps["inferno"](cam)[..., :3] * 255).astype(np.uint8)
                melange = (0.55 * image64 + 0.45 * chaleur).astype(np.uint8)
                g1, g2 = st.columns([1, 1.35], gap="large")
                with g1:
                    html(ui.cadre_image(melange, 320, legende_echelle=False))
                with g2:
                    st.markdown(f"Les zones claires sont celles qui ont le plus pesé dans la décision "
                                f"« {FR[cls]} ». On vérifie ainsi que le réseau s'appuie sur les bons éléments "
                                "du paysage (route, berge, bâtiments, parcelles) et non sur un détail sans rapport.")

    if G is not None:
        st.markdown("**Ou essayer un exemple du jeu de test**")
        ex = exemples_par_classe(G)
        cols = st.columns(5) + st.columns(5)
        for col, (k, i) in zip(cols, ex.items()):
            with col:
                st.image(Image.fromarray(G["images"][i]).resize((128, 128), Image.NEAREST), width="stretch")
                st.button(
                    FR[config.CLASSES[k]],
                    key=f"ex{k}",
                    width="stretch",
                    on_click=choisir_exemple,
                    args=(i, fichier.file_id if fichier else None),
                )

# TRIER UNE ARCHIVE
elif page == "Trier une archive":
    html(ui.cartouche(
        "Trier une archive",
        "Importez plusieurs extraits à la fois. Chaque image reçoit une catégorie et un thème ; "
        "les prédictions peu sûres sont signalées pour une vérification manuelle.",
        [f"Modèle : <b>{nom_lisible(nom_modele)}</b>", f"Seuil de vérification : {100 * seuil:.0f} %"]))

    fichiers = st.file_uploader("Importer des extraits", type=["jpg", "jpeg", "png", "tif", "tiff"],
                                accept_multiple_files=True)
    demo = G is not None and st.button("Trier les images d'exemple du jeu de test")
    if demo:
        st.session_state["demo_tri"] = True
    if fichiers:
        st.session_state["demo_tri"] = False

    if fichiers:
        images = [redimensionner(lire_image_importee(f)) for f in fichiers]
        noms_f = [f.name for f in fichiers]
    elif st.session_state.get("demo_tri") and G is not None:
        images = list(G["images"])
        noms_f = [f"test_{i:03d}_{config.CLASSES[c]}" for i, c in enumerate(G["y_true"])]
    else:
        images = []

    if not images:
        st.info("Importez des images (sélection multiple possible) ou lancez le tri des images d'exemple.")
    else:
        with st.spinner(f"Chargement du modèle et classification de {len(images)} images… "
                        "(quelques secondes la première fois)"):
            if fichiers:
                P = charger_modele_courant().predire_probas(np.stack(images))
            else:
                charger_modele_courant()          # message clair si le modèle ne se charge pas
                P = probas_demo(nom_modele)
        k = P.argmax(axis=1)
        conf = P.max(axis=1)
        df = pd.DataFrame({
            "Fichier": noms_f,
            "Catégorie": [FR[config.CLASSES[i]] for i in k],
            "Thème": [THEME_DE[config.CLASSES[i]] for i in k],
            "Confiance (%)": (100 * conf).round(1),
            "À vérifier": np.where(conf < seuil, "oui", ""),
        })

        html('<div class="chiffres">'
             f'<div><b>{len(df)}</b><span>images classées</span></div>'
             f'<div><b>{df["Thème"].mode()[0]}</b><span>thème majoritaire</span></div>'
             f'<div><b>{int((conf < seuil).sum())}</b><span>à vérifier à la main</span></div></div>')

        st.markdown("## Répartition")
        rep = df.groupby("Catégorie").size().reset_index(name="Images")
        inv = {v: c for c, v in FR.items()}
        rep["couleur"] = [ui.COULEURS_CLASSES[inv[c]] for c in rep["Catégorie"]]
        rep["Thème"] = [THEME_DE[inv[c]] for c in rep["Catégorie"]]
        rep = rep.sort_values("Images", ascending=False)
        chart = alt.Chart(rep).mark_bar(height=20).encode(
            y=alt.Y("Catégorie:N", sort=list(rep["Catégorie"]), title=None),
            x=alt.X("Images:Q", title="Nombre d'images", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("couleur:N", scale=None),
            tooltip=["Catégorie", "Thème", "Images"]).properties(height=alt.Step(32))
        st.altair_chart(style_graphique(chart), width="stretch")

        st.markdown("## Tableau de classement")
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Télécharger le classement (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           "classement_archive.csv", "text/csv")

        st.markdown("## Aperçu")
        tuiles = "".join(
            f'<figure class="{"faux" if conf[j] < seuil else ""}"><img src="{ui.png_base64(images[j], 128)}" '
            f'style="--c:{ui.COULEURS_CLASSES[config.CLASSES[k[j]]]}" alt="">'
            f'<figcaption>{FR[config.CLASSES[k[j]]]} <span class=pc>{100 * conf[j]:.0f} %</span></figcaption></figure>'
            for j in range(min(len(images), 60)))
        html(f'<div class="galerie">{tuiles}</div>')

# COMPARER LES MÉTHODES
elif page == "Comparer les méthodes":
    html(ui.cartouche(
        "Comparer les méthodes",
        "Toutes les approches ont été entraînées sur le même découpage et évaluées sur les mêmes "
        "4 050 images de test, avec les mêmes métriques.",
        ["Découpage stratifié 70 / 15 / 15", "Graine aléatoire 42"]))

    if df_res.empty:
        st.info("Aucun résultat : exécutez les notebooks 02, 03 et 04.")
        st.stop()

    d = df_res.copy()
    d["Modèle"] = d["nom"].map(nom_lisible)
    d["Famille"] = d["famille"]
    d["temps"] = d["temps_meme_machine"] if "temps_meme_machine" in d and d["temps_meme_machine"].notna().any() \
        else d["temps_inference_ms_par_image"]

    st.markdown("## Performance sur le test")
    couleurs = alt.Scale(domain=list(ui.COULEURS_FAMILLES), range=list(ui.COULEURS_FAMILLES.values()))
    base = alt.Chart(d).encode(
        y=alt.Y("Modèle:N", sort=list(d.sort_values("f1_macro", ascending=False)["Modèle"]), title=None),
        x=alt.X("f1_macro:Q", title="F1 macro", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1])))
    barres = base.mark_bar(height=20).encode(
        color=alt.Color("Famille:N", scale=couleurs, legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("Modèle"), alt.Tooltip("accuracy", format=".2%", title="Exactitude"),
                 alt.Tooltip("f1_macro", format=".2%", title="F1 macro")])
    texte = base.mark_text(align="left", dx=5, color=ui.ENCRE).encode(text=alt.Text("f1_macro:Q", format=".1%"))
    st.altair_chart(style_graphique((barres + texte).properties(height=alt.Step(30))), width="stretch")

    st.markdown("## Précision ou rapidité")
    st.caption("Temps de prédiction par image, extraction des caractéristiques comprise, mesuré sur la même "
               "machine (processeur). Échelle logarithmique.")
    dt = d.dropna(subset=["temps"])
    if not dt.empty:
        pts = alt.Chart(dt).encode(
            x=alt.X("temps:Q", scale=alt.Scale(type="log"), title="Temps de prédiction (ms par image)"),
            y=alt.Y("f1_macro:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="%", tickCount=6), title="F1 macro"))
        chart = (pts.mark_circle(size=130, opacity=1).encode(
                     color=alt.Color("Famille:N", scale=couleurs, legend=alt.Legend(orient="bottom", title=None)),
                     tooltip=["Modèle", alt.Tooltip("temps", format=".2f", title="ms / image"),
                              alt.Tooltip("f1_macro", format=".2%", title="F1 macro")])
                 + pts.mark_text(align="left", dx=9, dy=-8, fontSize=11, color=ui.ENCRE).encode(text="Modèle:N"))
        st.altair_chart(style_graphique(chart.properties(height=380)), width="stretch")

    st.markdown("## Tableau comparatif")
    tab = pd.DataFrame({
        "Modèle": d["Modèle"], "Famille": d["Famille"],
        "Exactitude (%)": (100 * d["accuracy"]).round(2),
        "F1 macro (%)": (100 * d["f1_macro"]).round(2),
        "Précision macro (%)": (100 * d["precision_macro"]).round(2),
        "Rappel macro (%)": (100 * d["rappel_macro"]).round(2),
        "Entraînement (min)": (d["temps_entrainement_s"] / 60).round(1),
        "Prédiction (ms/image)": d["temps"].round(2),
        "Taille (Mo)": d["taille_modele_mo"].round(1),
    })
    st.dataframe(tab, width="stretch", hide_index=True)

    st.markdown("## F1 par classe")
    st.caption("Quels paysages chaque méthode reconnaît bien, et lesquels lui posent problème.")
    lignes = [{"Modèle": nom_lisible(row["nom"]), "Classe": FR[c], "F1": v}
              for _, row in d.iterrows() for c, v in row["f1_par_classe"].items()]
    hf = pd.DataFrame(lignes)
    ordre_modeles = list(d["Modèle"])
    base = alt.Chart(hf).encode(
        x=alt.X("Classe:N", sort=[FR[c] for c in config.CLASSES], title=None, axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("Modèle:N", sort=ordre_modeles, title=None))
    carte = base.mark_rect().encode(
        color=alt.Color("F1:Q", scale=alt.Scale(domain=[0.4, 1], range=["#FFFFFF", ui.ACCENT]), legend=None),
        tooltip=["Modèle", "Classe", alt.Tooltip("F1", format=".3f")])
    txt = base.mark_text(fontSize=11).encode(
        text=alt.Text("F1:Q", format=".2f"),
        color=alt.condition("datum.F1 > 0.78", alt.value("white"), alt.value(ui.ENCRE)))
    st.altair_chart(style_graphique((carte + txt).properties(height=34 * len(ordre_modeles))), width="stretch")

    st.markdown("## L'écart est-il significatif ?")
    st.markdown("Le test de McNemar compare deux modèles sur les mêmes images, en ne regardant que celles où "
                "ils ne sont pas d'accord. Une p-value inférieure à 0,05 indique un écart qui n'est pas dû au hasard.")
    comparaisons = []
    ml, dl = d[d["famille"] == "ML"], d[d["famille"] != "ML"]
    if not ml.empty and not dl.empty:
        comparaisons.append((dl.iloc[0]["nom"], ml.iloc[0]["nom"]))
    dl_seul = d[d["famille"] == "DL"]
    if len(dl_seul) >= 2:
        comparaisons.append((dl_seul.iloc[0]["nom"], dl_seul.iloc[1]["nom"]))
    lignes = []
    for a, b in comparaisons:
        pa, pb = predictions(a), predictions(b)
        if pa is None or pb is None:
            continue
        n01, n10, stat, pv = mcnemar(pa[0], pa[1], pb[1])
        lignes.append({"Comparaison": f"{nom_lisible(a)} contre {nom_lisible(b)}",
                       f"Seul le 1er a raison": n01, "Seul le 2e a raison": n10,
                       "χ²": round(stat, 2), "p-value": f"{pv:.1e}",
                       "Conclusion": "écart significatif" if pv < 0.05 else "écart non significatif"})
    if lignes:
        st.dataframe(pd.DataFrame(lignes), width="stretch", hide_index=True)

# ANALYSER LES ERREURS
elif page == "Analyser les erreurs":
    html(ui.cartouche(
        "Analyser les erreurs",
        "Quels paysages le modèle distingue bien, lesquels il confond, et pourquoi.",
        [f"Modèle analysé : <b>{nom_lisible(nom_modele)}</b>", "Ensemble de test : 4 050 images"]))

    pr = predictions(nom_modele)
    if pr is None:
        st.info("Les prédictions de ce modèle sur le test sont introuvables.")
    else:
        y_true, y_pred, _ = pr
        n = config.NUM_CLASSES
        cm = np.zeros((n, n), dtype=int)
        np.add.at(cm, (y_true, y_pred), 1)
        cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        erreurs = y_true != y_pred
        themes = np.array([THEME_DE[c] for c in config.CLASSES])
        meme = themes[y_true] == themes[y_pred]

        html('<div class="chiffres">'
             f'<div><b>{int(erreurs.sum())}</b><span>erreurs sur {len(y_true)} images</span></div>'
             f'<div><b>{int((erreurs & meme).sum())}</b><span>dans le même thème</span></div>'
             f'<div><b>{int((erreurs & ~meme).sum())}</b><span>entre thèmes différents</span></div>'
             f'<div><b>{100 * np.mean(themes[y_true] == themes[y_pred]):.1f} %</b><span>exactitude au niveau des 4 thèmes</span></div>'
             '</div>')

        st.markdown("## Matrice de confusion")
        st.caption("Lignes : classe réelle. Colonnes : classe prédite. Chaque ligne donne la part des images de la classe.")
        noms = [FR[c] for c in config.CLASSES]
        mc = pd.DataFrame([{"Réelle": noms[i], "Prédite": noms[j], "Part": cmn[i, j], "Images": int(cm[i, j])}
                           for i in range(n) for j in range(n)])
        base = alt.Chart(mc).encode(
            x=alt.X("Prédite:N", sort=noms, title="Classe prédite", axis=alt.Axis(labelAngle=-35)),
            y=alt.Y("Réelle:N", sort=noms, title="Classe réelle"))
        rect = base.mark_rect().encode(
            color=alt.Color("Part:Q", scale=alt.Scale(domain=[0, 1], range=["#FFFFFF", "#1C4C85"]), legend=None),
            tooltip=["Réelle", "Prédite", "Images", alt.Tooltip("Part", format=".1%")])
        txt = base.mark_text(fontSize=11).encode(
            text=alt.condition("datum.Part >= 0.005", alt.Text("Part:Q", format=".0%"), alt.value("")),
            color=alt.condition("datum.Part > 0.5", alt.value("white"), alt.value(ui.ENCRE)))
        st.altair_chart(style_graphique((rect + txt).properties(height=430)), width="stretch")

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("## Les mieux reconnus")
            rappel = pd.DataFrame({"Classe": noms, "Rappel (%)": (100 * np.diag(cmn)).round(1)})
            st.dataframe(rappel.sort_values("Rappel (%)", ascending=False), width="stretch", hide_index=True)
        with c2:
            st.markdown("## Les plus confondus")
            paires = [{"Classe réelle": noms[i], "Prédite comme": noms[j], "Images": int(cm[i, j]),
                       "Même thème": "oui" if themes[i] == themes[j] else "non"}
                      for i in range(n) for j in range(n) if i != j and cm[i, j] > 0]
            if paires:
                st.dataframe(pd.DataFrame(paires).sort_values("Images", ascending=False).head(10),
                             width="stretch", hide_index=True)
            else:
                st.write("Aucune confusion.")

    st.markdown("## Galerie")
    if G is None:
        st.info("Galerie indisponible : exécutez la section 5 du notebook 04.")
    else:
        st.caption(f"Prédictions de la solution retenue ({nom_lisible(str(G['modele']))}) sur un échantillon du test. "
                   "Le bandeau de couleur indique la classe prédite ; un contour rouge signale une erreur.")
        f1, f2 = st.columns([1, 1])
        choix = f1.selectbox("Classe réelle", ["Toutes"] + [FR[c] for c in config.CLASSES])
        filtre = f2.segmented_control("Afficher", ["Toutes", "Bonnes réponses", "Erreurs"], default="Toutes")
        idx = np.arange(len(G["y_true"]))
        if choix != "Toutes":
            idx = idx[G["y_true"][idx] == [FR[c] for c in config.CLASSES].index(choix)]
        if filtre == "Bonnes réponses":
            idx = idx[G["y_true"][idx] == G["y_pred"][idx]]
        elif filtre == "Erreurs":
            idx = idx[G["y_true"][idx] != G["y_pred"][idx]]
        tuiles = []
        for i in idx[:120]:
            vrai, predit = config.CLASSES[G["y_true"][i]], config.CLASSES[G["y_pred"][i]]
            conf = f"<span class=pc>{100 * G['y_prob'][i].max():.0f} %</span>" if G["y_prob"].size else ""
            ok = vrai == predit
            tuiles.append(
                f'<figure class="{"" if ok else "faux"}"><img src="{ui.png_base64(G["images"][i], 128)}" '
                f'style="--c:{ui.COULEURS_CLASSES[predit]}" alt="">'
                f'<figcaption>{FR[predit]} {conf}'
                f'{"" if ok else f"<span class=vrai>en réalité : {FR[vrai]}</span>"}</figcaption></figure>')
        st.write(f"{len(idx)} image(s)")
        html(f'<div class="galerie">{"".join(tuiles)}</div>')

# À PROPOS
else:
    html(ui.cartouche("À propos", "Le contexte, la méthode et les limites du projet."))
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        st.markdown("""
## Usage visé
Un bureau d'études en aménagement du territoire reçoit des milliers d'extraits Sentinel-2. L'application
attribue à chacun son paysage dominant et son thème (agricole, naturel, eau, artificialisé). L'archive peut
ainsi être triée avant une étude d'occupation du sol, par exemple le suivi de l'artificialisation des terres
agricoles.

## Méthode
- **Données :** EuroSAT RGB, 27 000 extraits de 64 × 64 pixels (10 m par pixel), 10 classes.
  Découpage stratifié 70 / 15 / 15, commun à toutes les approches.
- **Machine Learning :** histogrammes RGB et HSV, intensité moyenne et contraste RMS, texture LBP et GLCM,
  orientation des contours HOG (458 valeurs), puis kNN, SVM, CART et Random Forest réglés sur la validation.
- **Deep Learning :** CNN entraîné de zéro, transfer learning EfficientNetB0 et ResNet50 (backbone gelé, puis
  fine-tuning des 30 dernières couches), augmentation de données (retournements, rotations, contraste).
- **Hybride :** caractéristiques d'EfficientNetB0 pré-entraîné, classées par un SVM.
- **Évaluation :** exactitude, précision, rappel, F1 macro et par classe, temps de prédiction, taille du
  modèle, test de McNemar.
""")
    with c2:
        st.markdown("""
## Limites
- Les extraits font 640 m de côté : un extrait qui mélange plusieurs paysages reçoit une seule étiquette.
- Seules les 3 bandes visibles sont utilisées. Les bandes infrarouges de Sentinel-2 aideraient à séparer
  les classes végétales.
- Les images d'EuroSAT proviennent d'Europe : les performances sur d'autres régions ne sont pas garanties.

## Pistes d'amélioration
- Utiliser les 13 bandes d'EuroSAT MS.
- Combiner plusieurs modèles (vote).
- Classer une grande image par fenêtres glissantes pour produire une carte d'occupation du sol.

## Référence
Helber P., Bischke B., Dengel A., Borth D. *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land
Use and Land Cover Classification.* IEEE JSTARS, 2019.
""")
        st.markdown("## Légende des classes")
        html(ui.legende(config.CLASSES, FR))
