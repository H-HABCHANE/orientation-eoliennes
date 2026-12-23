"""Figures du README : erreur selon la résolution, et exemples de prédictions sur le test."""

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from donnees import FENETRE_M, LARGE_M, RACINE, charger, degrader, ecart, fenetre  # noqa: E402

BLEU, ORANGE, GRIS = "#2a6fbb", "#d9762b", "#666666"


def courbe():
    r = json.loads((RACINE / "reports/test.json").read_text())["resolutions"]
    x = [float(k) for k in r]
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=140)
    bas, haut = zip(*[v["mediane_ic95"] for v in r.values()], strict=True)
    ax.fill_between(x, bas, haut, color=BLEU, alpha=0.15, lw=0)
    ax.plot(x, [v["mediane"] for v in r.values()], "o-", color=BLEU, label="Réseau : azimut complet (0 à 360°)")
    ax.plot(x, [v["geometrique_axe_mediane"] for v in r.values()], "s--", color=ORANGE,
            label="Sans apprentissage : axe seul, sans avant/arrière")
    ax.set(xlabel="Taille d'un pixel au sol (m)", ylabel="Erreur médiane (°)", ylim=(0, None))
    ax.grid(axis="y", color="#dddddd", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RACINE / "reports/erreur_resolution.png")


def exemples():
    details = json.loads((RACINE / "reports/test_details.json").read_text())
    d = {x["id"]: x for x in charger("test")}
    choix = [i for i in np.random.default_rng(3).permutation(list(d))[:6]]
    pire = max((v for v in details if v["resolution"] == 0.5), key=lambda v: abs(ecart(v["vrai"], v["predit"])))["id"]
    choix = [i for i in choix if i != pire][:5] + [pire]
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.3), dpi=120)
    for j, i in enumerate(choix):
        for ax, res in zip(axes[:, j], (0.5, 2.0), strict=True):
            v = next(v for v in details if v["id"] == i and v["resolution"] == res)
            im, _ = fenetre(degrader(d[i]["image"], LARGE_M, res), d[i]["rotor"], FENETRE_M, taille=240)
            ax.imshow(cv2.convertScaleAbs(im))
            for angle, couleur in ((v["vrai"], "#ffffff"), (v["predit"], "#ff8c1a")):
                a = np.radians(angle)
                ax.annotate("", (120 + 95 * np.sin(a), 120 - 95 * np.cos(a)), (120, 120),
                            arrowprops={"arrowstyle": "->", "color": couleur, "lw": 2.2})
            ax.set_title(f"{res:g} m, écart {abs(ecart(v['vrai'], v['predit'])):.0f}°", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(RACINE / "reports/exemples.jpg", pil_kwargs={"quality": 88})


if __name__ == "__main__":
    courbe()
    exemples()
