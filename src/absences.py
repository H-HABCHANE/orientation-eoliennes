"""La confiance du réseau sépare-t-elle les sites sans éolienne visible ? Ces sites n'ont pas servi à l'entraînement."""

import csv
import json

import cv2
import torch

from donnees import RACINE
from evaluer import estimer_azimut, modele, trouver_rotor


def main():
    torch.set_num_threads(4)
    mp, ma = modele("position"), modele("azimut")
    notes = json.loads((RACINE / "data/annotations.json").read_text())
    vides = []
    for x in csv.DictReader((RACINE / "data/eoliennes.csv").open(encoding="utf-8")):
        if x["annoter"] == "1" and x["id"] not in notes:
            im = cv2.imread(str(RACINE / f"data/images/{x['id']}.jpg"))[:, :, ::-1]
            vides.append((round(estimer_azimut(ma, im, trouver_rotor(mp, im))[1], 2), x["partie"]))
    details = json.loads((RACINE / "reports/test_details.json").read_text())
    pleins = sorted(v["confiance"] for v in details if v["resolution"] == 0.2)
    sortie = {"sites_vides": sorted(vides), "eoliennes_test_plus_basses": pleins[:8], "n_test": len(pleins)}
    print(json.dumps(sortie))
    (RACINE / "reports/absences.json").write_text(json.dumps(sortie, indent=0))


if __name__ == "__main__":
    main()
