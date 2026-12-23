"""Évalue la chaîne complète sur les parcs de test, jamais vus à l'entraînement. Écrit reports/resultats.json.

Chaîne : image 140 m -> position du rotor -> fenêtre de 48 m -> azimut et confiance.
"""

import json
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch

from donnees import FENETRE_M, LARGE_M, M_PAR_PX, RACINE, charger, degrader, ecart, ecart_axe, fenetre, moyenne
from entrainer import reseau, tenseur

RESOLUTIONS = (0.2, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0)
ROTATIONS = np.arange(0, 360, 45)


def modele(tache):
    m = reseau(False)
    m.load_state_dict({k: v.float() if v.is_floating_point() else v
                       for k, v in torch.load(RACINE / f"modeles/{tache}_0.pt").items()})
    return m.eval()


def simuler(image, res):
    return image if res <= M_PAR_PX else degrader(image, LARGE_M, res)


@torch.no_grad()
def trouver_rotor(m, image):
    """Moyenne de quatre orientations de la même image."""
    points, vues = [], [fenetre(image, (350, 350), LARGE_M, r) for r in (0, 90, 180, 270)]
    for s, (carre, mat) in zip(m(tenseur([v[0] for v in vues])).numpy(), vues, strict=True):
        c = carre.shape[0] / 2
        points.append(np.linalg.solve(mat[:, :2], s * c + c - mat[:, 2]))
    return np.median(points, 0)


@torch.no_grad()
def estimer_azimut(m, image, rotor):
    """Huit rotations de la même fenêtre, ramenées au nord puis moyennées. Renvoie l'angle et la confiance (0 à 1)."""
    s = m(tenseur([fenetre(image, rotor, FENETRE_M, r)[0] for r in ROTATIONS])).numpy()
    a = np.radians(np.degrees(np.arctan2(s[:, 0], s[:, 1])) - ROTATIONS)
    k = np.hypot(s[:, 0], s[:, 1])
    v = np.array([np.mean(k * np.sin(a)), np.mean(k * np.cos(a))])
    return float(np.degrees(np.arctan2(*v)) % 360), float(np.hypot(*v))


def methode_geometrique(image, rotor):
    """Sans apprentissage : axe principal des pixels clairs (les pales) autour du rotor ; l'azimut lui est
    perpendiculaire. Ne distingue pas l'avant de l'arrière : seul l'écart d'axe a un sens."""
    carre, _ = fenetre(image, rotor, 60)
    hsv = cv2.cvtColor(carre, cv2.COLOR_RGB2HSV).astype(float)
    score = hsv[:, :, 2] - hsv[:, :, 1]
    masque = (score > np.percentile(score, 90)).astype(np.uint8)
    _, zones, stats, _ = cv2.connectedComponentsWithStats(masque)
    centre = zones[60:100, 60:100]
    n = np.bincount(centre[centre > 0]).argmax() if (centre > 0).any() else 1 + stats[1:, 4].argmax()
    y, x = np.nonzero(zones == n)
    _, vec = np.linalg.eigh(np.cov(np.stack([x, -y])))
    return float((np.degrees(np.arctan2(vec[0, 1], vec[1, 1])) + 90) % 360)


def resume(pred, vrai):
    e = np.abs(ecart(pred, vrai))
    return {"n": len(e), "mediane": round(float(np.median(e)), 1), "p90": round(float(np.percentile(e, 90)), 1),
            "moins_10": round(float(np.mean(e <= 10)), 3), "inversions": int(np.sum(e > 90)),
            "axe_mediane": round(float(np.median(ecart_axe(pred, vrai))), 1)}


def intervalle(erreurs, parcs, f=np.median, n=2000):
    """Intervalle à 95 % en retirant au sort des parcs entiers : les machines d'un même parc se ressemblent."""
    g = defaultdict(list)
    for e, p in zip(erreurs, parcs, strict=True):
        g[p].append(e)
    g, rng = list(g.values()), np.random.default_rng(0)
    t = [f(np.concatenate([g[i] for i in rng.choice(len(g), len(g))])) for _ in range(n)]
    return [round(float(v), 1) for v in np.percentile(t, [2.5, 97.5])]


def main(partie):
    torch.set_num_threads(4)
    mp, ma = modele("position"), modele("azimut")
    d = charger(partie)
    vrai = np.array([x["azimut"] for x in d])
    parcs = [x["parc"] for x in d]
    sortie, details = {"partie": partie, "eoliennes": len(d), "parcs": len(set(parcs)), "resolutions": {}}, []
    dominant = moyenne([x["azimut"] for x in charger("entrainement")])
    sortie["toujours_direction_dominante"] = resume(np.full(len(d), dominant), vrai)
    for res in RESOLUTIONS:
        pos, pred, conf, geo = [], [], [], []
        for x in d:
            im = simuler(x["image"], res)
            p = trouver_rotor(mp, im)
            a, c = estimer_azimut(ma, im, p)
            pos.append(float(np.linalg.norm(p - x["rotor"]) * M_PAR_PX))
            pred.append(a)
            conf.append(c)
            geo.append(methode_geometrique(im, x["rotor"]))  # avantage : vraie position du rotor
        r = resume(pred, vrai)
        e = np.abs(ecart(pred, vrai))
        r["mediane_ic95"] = intervalle(e, parcs)
        r["position_mediane_m"] = round(float(np.median(pos)), 1)
        r["position_plus_10_m"] = int(np.sum(np.array(pos) > 10))
        r["geometrique_axe_mediane"] = round(float(np.median(ecart_axe(geo, vrai))), 1)
        haut = np.argsort(conf)[len(conf) // 5:]
        r["sans_les_20_pct_moins_surs"] = resume(np.array(pred)[haut], vrai[haut])
        sortie["resolutions"][str(res)] = r
        print(res, r, flush=True)
        details += [{"id": x["id"], "resolution": res, "vrai": round(v, 1), "predit": round(a, 1),
                     "confiance": round(c, 2), "erreur_position_m": round(q, 1), "modele": x["modele"]}
                    for x, v, a, c, q in zip(d, vrai, pred, conf, pos, strict=True)]
    (RACINE / f"reports/{partie}.json").write_text(json.dumps(sortie, indent=1, ensure_ascii=False))
    (RACINE / f"reports/{partie}_details.json").write_text(json.dumps(details, indent=0, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")
