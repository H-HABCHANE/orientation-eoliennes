"""Planches numérotées pour relire les étiquettes : trait rouge arrière -> rotor (cercle). python src/planche.py"""

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

RACINE = Path(__file__).resolve().parents[1]
N, CASE, DEMI = 4, 375, 90


def main():
    sortie = RACINE / "data/controle"
    sortie.mkdir(exist_ok=True)
    notes = json.loads((RACINE / "data/annotations.json").read_text())
    lignes = [x for x in csv.DictReader((RACINE / "data/eoliennes.csv").open()) if x["annoter"] == "1"]
    f = CASE / (2 * DEMI)
    for debut in range(0, len(lignes), N * N):
        planche = Image.new("RGB", (N * CASE, N * CASE))
        for k, x in enumerate(lignes[debut:debut + N * N]):
            if x["id"] not in notes:
                continue
            r, a = notes[x["id"]]["rotor"], notes[x["id"]]["arriere"]
            gx, gy = int((r[0] + a[0]) / 2 - DEMI), int((r[1] + a[1]) / 2 - DEMI)
            im = Image.open(RACINE / f"data/images/{x['id']}.jpg")
            im = im.crop((gx, gy, gx + 2 * DEMI, gy + 2 * DEMI)).resize((CASE, CASE))
            d = ImageDraw.Draw(im)
            u, v = [((p[0] - gx) * f, (p[1] - gy) * f) for p in (r, a)]
            d.line((*v, *u), fill="red", width=2)
            d.ellipse((u[0] - 4, u[1] - 4, u[0] + 4, u[1] + 4), outline="cyan", width=2)
            d.text((10, 8), str(debut + k), fill="yellow", font_size=26, stroke_width=2, stroke_fill="black")
            planche.paste(im, (CASE * (k % N), CASE * (k // N)))
        planche.save(sortie / f"fleches_{debut // (N * N):02d}.jpg", quality=88)


if __name__ == "__main__":
    main()
