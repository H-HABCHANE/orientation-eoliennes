"""Refaire des étiquettes à la main, sans voir celles qui existent : deux clics par éolienne.

1er clic : centre du rotor. 2e clic : arrière de la nacelle. Touches : e = aucune éolienne, z = refaire, q = quitter.
Usage : python src/annoter.py [--nombre 30] ; le résultat va dans data/annotations_relecture.json, avec l'écart médian.
"""

import argparse
import csv
import json
import random
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk

RACINE = Path(__file__).resolve().parents[1]
FICHIER = RACINE / "data/annotations_relecture.json"
ZOOM, COTE = 2.2, 400


def bilan(relecture):
    from donnees import azimut, ecart

    notes = json.loads((RACINE / "data/annotations.json").read_text())
    e = sorted(abs(float(ecart(azimut(**v), azimut(**notes[i])))) for i, v in relecture.items() if v and i in notes)
    if e:
        print(f"{len(e)} relues : écart médian {e[len(e) // 2]:.1f}°, maximum {e[-1]:.1f}°")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nombre", type=int, default=30)
    fait = json.loads(FICHIER.read_text()) if FICHIER.exists() else {}
    lignes = csv.DictReader((RACINE / "data/eoliennes.csv").open(encoding="utf-8"))
    ids = [x["id"] for x in lignes if x["annoter"] == "1" and x["partie"] == "test"]
    random.Random(0).shuffle(ids)
    reste = [i for i in ids[:p.parse_args().nombre] if i not in fait]
    f = tk.Tk()
    toile = tk.Canvas(f, width=COTE * ZOOM, height=COTE * ZOOM)
    toile.pack()
    clics = []

    def montrer():
        clics.clear()
        toile.delete("all")
        if not reste:
            return f.destroy()
        im = Image.open(RACINE / f"data/images/{reste[0]}.jpg").crop((150, 150, 150 + COTE, 150 + COTE))
        toile.photo = ImageTk.PhotoImage(im.resize((int(COTE * ZOOM),) * 2))
        toile.create_image(0, 0, anchor="nw", image=toile.photo)
        f.title(f"{len(reste)} restantes : rotor puis arrière de la nacelle (e = aucune, z = refaire, q = quitter)")

    def valider(valeur):
        fait[reste.pop(0)] = valeur
        FICHIER.write_text(json.dumps(fait, indent=0))
        montrer()

    def clic(ev):
        clics.append([round(150 + ev.x / ZOOM), round(150 + ev.y / ZOOM)])
        toile.create_oval(ev.x - 4, ev.y - 4, ev.x + 4, ev.y + 4, outline="cyan", width=2)
        if len(clics) == 2:
            valider({"rotor": clics[0], "arriere": clics[1]})

    toile.bind("<Button-1>", clic)
    f.bind("e", lambda _: reste and valider(None))
    f.bind("z", lambda _: montrer())
    f.bind("q", lambda _: f.destroy())
    montrer()
    f.mainloop()
    bilan(fait)


if __name__ == "__main__":
    main()
