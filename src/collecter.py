"""Choisit des éoliennes dans OpenStreetMap et télécharge leur image aérienne IGN (BD ORTHO, 20 cm par pixel).

Les parcs (éoliennes à moins de 1,5 km les unes des autres) sont répartis entre réglage et test : aucun parc commun.
"""

import csv
import json
import math
import random
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN

RACINE = Path(__file__).resolve().parents[1]
ZONES = [(49.5, 1.8, 50.2, 3.3), (42.7, 2.3, 43.4, 3.1), (48.2, 3.5, 49.0, 4.8)]   # Somme, Aude, Marne/Aube
COTE_M, COTE_PX = 140, 700
R = 6378137.0


def lire(url, data=None):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "orientation-eoliennes/1.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read()


def eoliennes():
    noeuds = "".join(f'node["generator:source"="wind"]{z};' for z in ZONES)
    q = urllib.parse.urlencode({"data": f"[out:json][timeout:60];({noeuds});out;"}).encode()
    elements = json.loads(lire("https://overpass-api.de/api/interpreter", q))["elements"]
    return [e for e in elements if e["tags"].get("rotor:diameter", "").replace(".", "").isdigit()
            and float(e["tags"]["rotor:diameter"]) >= 60]


def image(lat, lon):
    x = math.radians(lon) * R
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * R
    h = COTE_M / 2 / math.cos(math.radians(lat))       # Web Mercator étire les distances de 1/cos(latitude)
    p = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": "ORTHOIMAGERY.ORTHOPHOTOS", "STYLES": "",
         "CRS": "EPSG:3857", "BBOX": f"{x-h},{y-h},{x+h},{y+h}", "WIDTH": COTE_PX, "HEIGHT": COTE_PX,
         "FORMAT": "image/jpeg"}
    return lire("https://data.geopf.fr/wms-r/wms?" + urllib.parse.urlencode(p))


def main(n_parcs=60, par_parc=3, graine=0):
    e = eoliennes()
    c = np.radians([(a["lat"], a["lon"]) for a in e])
    parc = DBSCAN(eps=1.5 / 6371, min_samples=4, metric="haversine").fit_predict(c)
    rng = random.Random(graine)
    parcs = sorted(set(parc) - {-1})
    rng.shuffle(parcs)
    lignes = []
    for k, p in enumerate(parcs[:n_parcs]):
        membres = [a for a, q in zip(e, parc, strict=True) if q == p]
        rng.shuffle(membres)
        partie = "test" if k % 3 == 0 else ("validation" if k % 6 == 1 else "entrainement")
        # Sur le test, d'autres éoliennes du parc servent à mesurer la cohérence, sans étiquette
        for j, a in enumerate(membres[:12 if partie == "test" else par_parc]):
            lignes.append(dict(id=a["id"], parc=int(p), partie=partie, annoter=int(j < par_parc), lat=a["lat"],
                               lon=a["lon"], rotor_m=float(a["tags"]["rotor:diameter"]),
                               modele=a["tags"].get("model", "")))

    def charger(ligne):
        f = RACINE / f"data/images/{ligne['id']}.jpg"
        if not f.exists():
            f.write_bytes(image(ligne["lat"], ligne["lon"]))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(charger, lignes))
    with (RACINE / "data/eoliennes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, lignes[0])
        w.writeheader()
        w.writerows(lignes)
    print(len(parcs), "parcs trouvés ;", len(lignes), "éoliennes ;", sum(x["annoter"] for x in lignes), "à annoter")


if __name__ == "__main__":
    main()
