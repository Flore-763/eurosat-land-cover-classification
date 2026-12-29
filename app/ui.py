"""
ui.py — Identité visuelle de l'application (style « feuille de carte d'occupation du sol »).

Principe : les couleurs de la légende des 10 classes portent le sens partout
(pastilles, graphiques, bordures de la galerie) ; le reste de l'interface reste
sobre (encre ardoise sur fond minéral clair, filets fins plutôt que cartes ombrées).
"""
import base64
import io

import numpy as np
from PIL import Image

# Palette
FOND = "#F2F4F3"
ENCRE = "#18262F"
ENCRE_2 = "#5B6B73"
FILET = "#C9D2D0"
ACCENT = "#1F5E3B"
ALERTE = "#A4462F"

# Légende inspirée des cartes d'occupation du sol (teintes conventionnelles)
COULEURS_CLASSES = {
    "AnnualCrop": "#E0B13A",
    "Forest": "#1F5E3B",
    "HerbaceousVegetation": "#8DB95A",
    "Highway": "#7A7F84",
    "Industrial": "#8E4A8A",
    "Pasture": "#C3D57C",
    "PermanentCrop": "#D4802F",
    "Residential": "#C2453A",
    "River": "#3C80C2",
    "SeaLake": "#1C4C85",
}

COULEURS_FAMILLES = {"ML": "#D4802F", "DL": "#1C4C85", "Hybride": "#8E4A8A"}


def css():
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,300..800&display=swap');

html, body, .stApp, .stMarkdown p, .stMarkdown li, .stButton button p, label p,
[data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p {{
    font-family: 'Archivo', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}
[data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
.stApp {{ background: {FOND}; color: {ENCRE}; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
h1, h2, h3 {{ font-family: 'Archivo', system-ui, sans-serif; color: {ENCRE}; letter-spacing: -0.01em; }}
h1 {{ font-stretch: 75%; font-weight: 800; font-size: 2.9rem; line-height: 1.02; }}
h2 {{ font-stretch: 82%; font-weight: 700; font-size: 1.75rem; margin-top: 1.6rem; }}
h3 {{ font-stretch: 90%; font-weight: 650; font-size: 1.2rem; }}
p, li {{ line-height: 1.55; }}
section[data-testid="stSidebar"] {{ background: #E6EBE9; border-right: 1px solid {FILET}; }}
section[data-testid="stSidebar"] h1 {{ font-size: 1.55rem; }}

/* --- Cartouche de page (titre façon feuille de carte) ------------------- */
.cartouche {{ display: flex; justify-content: space-between; align-items: flex-end;
    gap: 2rem; border-bottom: 2px solid {ENCRE}; padding-bottom: .7rem; margin-bottom: 1.4rem; }}
.cartouche h1 {{ margin: 0; padding: 0; }}
.cartouche .sous-titre {{ color: {ENCRE_2}; font-size: 1.02rem; max-width: 62ch; margin-top: .45rem; }}
.cartouche .feuille {{ text-align: right; color: {ENCRE_2}; font-size: .85rem; line-height: 1.45;
    border-left: 1px solid {FILET}; padding-left: 1rem; white-space: nowrap; }}
.cartouche .feuille b {{ color: {ENCRE}; font-weight: 650; }}

/* --- Cadre gradué (bord de carte) : l'élément signature ----------------- */
.cadre {{ display: inline-block; padding: 11px; position: relative; background:
    linear-gradient({ENCRE},{ENCRE}) top left / 100% 1px no-repeat,
    linear-gradient({ENCRE},{ENCRE}) bottom left / 100% 1px no-repeat,
    linear-gradient({ENCRE},{ENCRE}) top left / 1px 100% no-repeat,
    linear-gradient({ENCRE},{ENCRE}) top right / 1px 100% no-repeat,
    repeating-linear-gradient(90deg, {ENCRE} 0 1px, transparent 1px 16px) top left / 100% 6px no-repeat,
    repeating-linear-gradient(90deg, {ENCRE} 0 1px, transparent 1px 16px) bottom left / 100% 6px no-repeat,
    repeating-linear-gradient(0deg, {ENCRE} 0 1px, transparent 1px 16px) top left / 6px 100% no-repeat,
    repeating-linear-gradient(0deg, {ENCRE} 0 1px, transparent 1px 16px) top right / 6px 100% no-repeat,
    #fff; }}
.cadre img {{ display: block; image-rendering: pixelated; }}
.echelle {{ color: {ENCRE_2}; font-size: .8rem; margin-top: .35rem; }}
.echelle span {{ display: inline-block; width: 64px; height: 5px; border: 1px solid {ENCRE};
    border-top: none; margin-right: .45rem; vertical-align: middle; }}

/* --- Résultat façon entrée de légende ----------------------------------- */
.resultat {{ border-left: 6px solid var(--c); padding: .2rem 0 .2rem 1.1rem; }}
.resultat .classe {{ font-stretch: 75%; font-weight: 800; font-size: 3.1rem; line-height: 1; color: {ENCRE}; }}
.resultat .theme {{ color: {ENCRE_2}; font-size: 1.05rem; margin-top: .4rem; }}
.resultat .confiance {{ font-size: 1.05rem; margin-top: .9rem; }}
.resultat .confiance b {{ font-size: 1.6rem; font-stretch: 80%; }}
.jauge {{ height: 8px; background: #DDE3E1; margin-top: .35rem; max-width: 360px; }}
.jauge div {{ height: 100%; background: var(--c); }}
.note {{ margin-top: 1rem; padding: .6rem .8rem; border: 1px solid {FILET}; background: #fff;
    font-size: .95rem; max-width: 60ch; }}
.note.incertaine {{ border-color: {ALERTE}; color: {ALERTE}; }}

/* --- Légende ------------------------------------------------------------ */
.legende {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
    gap: .35rem 1.2rem; margin: .4rem 0 1rem; }}
.legende > div {{ display: flex; align-items: center; gap: .55rem; font-size: .93rem; }}
.pastille {{ width: 14px; height: 14px; flex: none; background: var(--c); border: 1px solid rgba(0,0,0,.25); }}

/* --- Mosaïque d'accueil -------------------------------------------------- */
.mosaique {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 0; border: 1px solid {ENCRE}; }}
.mosaique figure {{ margin: 0; position: relative; }}
.mosaique img {{ width: 100%; display: block; image-rendering: pixelated; }}
.mosaique figcaption {{ position: absolute; left: 0; bottom: 0; background: rgba(255,255,255,.92);
    font-size: .78rem; padding: .15rem .45rem; border-top: 3px solid var(--c); }}

/* --- Étapes de la démarche (vraie séquence) ------------------------------ */
.etapes {{ display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid {ENCRE}; margin-top: .6rem; }}
.etapes > div {{ padding: .9rem 1rem .4rem 0; border-right: 1px solid {FILET}; margin-right: 1rem; }}
.etapes > div:last-child {{ border-right: none; }}
.etapes .num {{ font-stretch: 75%; font-weight: 800; font-size: 1.9rem; color: {ACCENT}; line-height: 1; }}
.etapes .titre {{ font-weight: 650; margin: .3rem 0 .25rem; }}
.etapes .texte {{ color: {ENCRE_2}; font-size: .92rem; }}

/* --- Chiffres clés : tableau à filets, pas de cartes ---------------------- */
.chiffres {{ display: flex; flex-wrap: wrap; gap: 0; border-top: 1px solid {FILET}; border-bottom: 1px solid {FILET}; }}
.chiffres > div {{ padding: .75rem 1.6rem .75rem 0; margin-right: 1.6rem; border-right: 1px solid {FILET}; }}
.chiffres > div:last-child {{ border-right: none; }}
.chiffres b {{ display: block; font-stretch: 78%; font-weight: 750; font-size: 1.75rem; color: {ENCRE}; }}
.chiffres span {{ color: {ENCRE_2}; font-size: .88rem; }}

/* --- Galerie ------------------------------------------------------------- */
.galerie {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(118px, 1fr)); gap: .9rem; }}
.galerie figure {{ margin: 0; }}
.galerie img {{ width: 100%; display: block; image-rendering: pixelated; border-top: 5px solid var(--c); }}
.galerie figure.faux img {{ outline: 2px solid {ALERTE}; outline-offset: -2px; }}
.galerie figcaption {{ font-size: .78rem; line-height: 1.3; margin-top: .3rem; color: {ENCRE}; }}
.galerie figcaption .pc {{ color: {ENCRE_2}; white-space: nowrap; }}
.galerie figcaption .vrai {{ color: {ALERTE}; display: block; }}

/* --- Widgets -------------------------------------------------------------- */
.stButton > button, .stDownloadButton > button {{ border-radius: 2px; border: 1px solid {ENCRE};
    background: #fff; color: {ENCRE}; font-weight: 600; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
.stButton > button:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 2px; }}
[data-testid="stFileUploaderDropzone"] {{ border-radius: 2px; border: 1px dashed {ENCRE_2}; background: #fff; }}
div[data-testid="stDataFrame"] {{ border: 1px solid {FILET}; }}

@media (max-width: 760px) {{
    h1 {{ font-size: 2.1rem; }}
    .cartouche {{ flex-direction: column; align-items: flex-start; }}
    .cartouche .feuille {{ text-align: left; border-left: none; padding-left: 0; }}
    .mosaique {{ grid-template-columns: repeat(2, 1fr); }}
    .etapes {{ grid-template-columns: 1fr 1fr; }}
    .resultat .classe {{ font-size: 2.3rem; }}
}}
</style>
"""


# Composants HTML
def png_base64(img, taille=None):
    """Tableau RGB uint8 -> data URI PNG (agrandi sans lissage si taille est donnée)."""
    im = Image.fromarray(np.asarray(img, dtype=np.uint8))
    if taille:
        im = im.resize((taille, taille), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def cartouche(titre, sous_titre, lignes_feuille=()):
    feuille = "<br>".join(lignes_feuille)
    bloc = f'<div class="feuille">{feuille}</div>' if lignes_feuille else ""
    return (f'<div class="cartouche"><div><h1>{titre}</h1>'
            f'<div class="sous-titre">{sous_titre}</div></div>{bloc}</div>')


def cadre_image(img, taille=320, legende_echelle=True):
    echelle = ('<div class="echelle"><span></span>64 pixels = 640 m au sol</div>'
               if legende_echelle else "")
    return (f'<div class="cadre"><img src="{png_base64(img, taille)}" width="{taille}" '
            f'height="{taille}" alt="Extrait satellite"></div>{echelle}')


def legende(classes, noms_fr):
    items = "".join(
        f'<div><span class="pastille" style="--c:{COULEURS_CLASSES[c]}"></span>{noms_fr[c]}</div>'
        for c in classes)
    return f'<div class="legende">{items}</div>'
