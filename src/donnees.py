"""Images, étiquettes et géométrie. Azimut : 0° = nord, 90° = est, sens horaire ; direction que regarde le rotor."""

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
M_PAR_PX = 0.2          # images de 700 px pour 140 m
LARGE_M, FENETRE_M, TAILLE = 140, 48, 160


def azimut(rotor, arriere) -> float:
    return math.degrees(math.atan2(rotor[0] - arriere[0], arriere[1] - rotor[1])) % 360


def ecart(a, b):
    """Écart angulaire signé, entre -180 et 180 : 359° et 1° sont à 2° l'un de l'autre."""
    return (np.asarray(a, float) - np.asarray(b, float) + 180) % 360 - 180


def ecart_axe(a, b):
    """Écart entre deux axes, entre 0 et 90 : ignore la confusion avant/arrière."""
    d = np.abs(ecart(a, b))
    return np.minimum(d, 180 - d)


def moyenne(angles, poids=None) -> float:
    r = np.radians(angles)
    return math.degrees(math.atan2(np.average(np.sin(r), weights=poids), np.average(np.cos(r), weights=poids))) % 360


def charger(partie=None, annotees=True):
    notes = json.loads((RACINE / "data/annotations.json").read_text())
    sortie = []
    for x in csv.DictReader((RACINE / "data/eoliennes.csv").open(encoding="utf-8")):
        if (partie and x["partie"] != partie) or (annotees and x["id"] not in notes):
            continue
        if x["id"] in notes:
            x |= notes[x["id"]]
            x["azimut"] = azimut(x["rotor"], x["arriere"])
        elif x["annoter"] == "1":
            continue            # regardée à la main : aucune éolienne visible
        x["image"] = cv2.imread(str(RACINE / f"data/images/{x['id']}.jpg"))[:, :, ::-1]
        sortie.append(x)
    return sortie


def fenetre(image, centre, cote_m, rotation=0.0, miroir=False, taille=TAILLE):
    """Découpe carrée centrée sur `centre`. Une rotation de r degrés ajoute r à l'azimut ; le miroir l'inverse."""
    e = taille * M_PAR_PX / cote_m
    c, s = math.cos(math.radians(rotation)) * e, math.sin(math.radians(rotation)) * e
    m = np.array([[c, -s, 0], [s, c, 0]])
    if miroir:
        m = np.array([[-1, 0, 0], [0, 1, 0]]) @ np.vstack([m, [0, 0, 1]])
    m[:, 2] = taille / 2 - m[:, :2] @ np.asarray(centre, float)
    if e < 1:               # évite le repliement quand on réduit
        image = cv2.GaussianBlur(image, (0, 0), 0.4 / e)
    return cv2.warpAffine(image, m, (taille, taille), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), m


def degrader(carre, cote_m, resolution_m):
    """Simule un capteur moins fin : moyenne par pixel au sol, puis retour à la taille d'entrée du réseau."""
    n = max(4, round(cote_m / resolution_m))
    if n >= carre.shape[0]:
        return carre
    petit = cv2.resize(carre, (n, n), interpolation=cv2.INTER_AREA)
    return cv2.resize(petit, carre.shape[:2], interpolation=cv2.INTER_LINEAR)
