"""Contrôle sans étiquette : les machines d'un même parc, vues le même jour, regardent à peu près le même vent.

Prend toutes les éoliennes des parcs de test sans étiquette, et compare chacune à la direction moyenne des autres.
"""

import json
from collections import defaultdict

import numpy as np
import torch

from donnees import RACINE, charger, ecart, moyenne
from evaluer import estimer_azimut, modele, trouver_rotor


def autres(groupes):
    """Écart de chaque machine à la moyenne des autres machines de son parc (au moins 3 machines)."""
    return np.array([abs(ecart(a, moyenne(g[:i] + g[i + 1:])))
                     for g in groupes.values() if len(g) >= 3 for i, a in enumerate(g)])


def main():
    torch.set_num_threads(4)
    mp, ma = modele("position"), modele("azimut")
    mains, preds, lignes = defaultdict(list), defaultdict(list), []
    for x in charger("test"):
        mains[x["parc"]].append(x["azimut"])
    for x in charger("test", annotees=False):
        if "azimut" in x:
            continue
        a, c = estimer_azimut(ma, x["image"], trouver_rotor(mp, x["image"]))
        preds[x["parc"]].append(a)
        lignes.append({"id": x["id"], "parc": x["parc"], "predit": round(a, 1), "confiance": round(c, 2)})
    sortie = {}
    for nom, g in (("etiquettes_a_la_main", mains), ("predictions_sans_etiquette", preds)):
        e = autres(g)
        sortie[nom] = {"machines": len(e), "mediane": round(float(np.median(e)), 1),
                       "plus_de_45": int(np.sum(e > 45)), "plus_de_90": int(np.sum(e > 90))}
    print(json.dumps(sortie, indent=1))
    (RACINE / "reports/coherence.json").write_text(json.dumps({**sortie, "details": lignes}, indent=0))


if __name__ == "__main__":
    main()
