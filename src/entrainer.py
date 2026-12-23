"""Deux petits réseaux ResNet-18 : l'un trouve le rotor, l'autre estime l'azimut et sa confiance.

Usage : python src/entrainer.py position|azimut [--pas 500]
Les images sont tournées au hasard : le réseau ne peut pas apprendre « presque toutes regardent l'est ».
"""

import argparse
import time

import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18

from donnees import FENETRE_M, LARGE_M, M_PAR_PX, RACINE, charger, degrader, ecart, fenetre

MOY, ECT = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def reseau(pretrain=True):
    m = resnet18(weights=ResNet18_Weights.DEFAULT if pretrain else None)
    m.fc = torch.nn.Linear(512, 2)
    return m


def tenseur(images):
    x = (np.stack(images) / 255.0 - MOY) / ECT
    return torch.from_numpy(x.transpose(0, 3, 1, 2).astype(np.float32))


def nll_von_mises(sortie, azimut):
    """La direction du vecteur prédit donne l'angle, sa longueur donne la confiance (kappa)."""
    k = sortie.norm(dim=1) + 1e-6
    cible = torch.stack([torch.sin(azimut), torch.cos(azimut)], 1)
    return (torch.log(torch.special.i0e(k)) + k - (sortie * cible).sum(1)).mean()


def lot(donnees, tache, rng, n, decalage_m=1.6):
    images, cibles = [], []
    for x in rng.choice(len(donnees), n):
        x = donnees[x]
        rot, mir = rng.uniform(0, 360), rng.random() < 0.5
        if tache == "position":
            carre, m = fenetre(x["image"], np.array([350, 350]) + rng.uniform(-25, 25, 2), LARGE_M, rot, mir)
            cibles.append((m @ [*x["rotor"], 1] - carre.shape[0] / 2) / (carre.shape[0] / 2))
            carre = degrader(carre, LARGE_M, rng.uniform(0.3, 1.5))
        else:
            carre, _ = fenetre(x["image"], np.array(x["rotor"]) + rng.normal(0, decalage_m / M_PAR_PX, 2), FENETRE_M,
                               rot, mir)
            a = x["azimut"] + rot
            cibles.append(np.radians(-a if mir else a))
            carre = degrader(carre, FENETRE_M, np.exp(rng.uniform(np.log(0.3), np.log(2.0))))
        c = (carre.astype(float) - 128) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-25, 25)
        images.append(np.clip(c + rng.normal(0, rng.uniform(0, 6), c.shape), 0, 255))
    return tenseur(images), torch.tensor(np.array(cibles), dtype=torch.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tache", choices=["position", "azimut"])
    p.add_argument("--pas", type=int, default=500)
    p.add_argument("--decalage-m", type=float, default=1.6, help="erreur de centrage simulée (écart-type, azimut)")
    p.add_argument("--reprise", action="store_true", help="repart du modèle déjà enregistré")
    p.add_argument("--fils", type=int, default=4)
    p.add_argument("--graine", type=int, default=0)
    o = p.parse_args()
    torch.manual_seed(o.graine)
    torch.set_num_threads(o.fils)
    rng = np.random.default_rng(o.graine)
    train, val = charger("entrainement"), charger("validation")
    xv, yv = lot(val, o.tache, np.random.default_rng(1), 96, o.decalage_m)
    m, taux = reseau(), 1e-3
    if o.reprise:
        poids = torch.load(RACINE / f"modeles/{o.tache}_{o.graine}.pt")
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in poids.items()})
        taux = 5e-4
        rng = np.random.default_rng(o.graine + 1000)
    opt = torch.optim.AdamW(m.parameters(), taux, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, taux, total_steps=o.pas)
    t0 = time.time()
    for i in range(1, o.pas + 1):
        m.train()
        x, y = lot(train, o.tache, rng, 24, o.decalage_m)
        s = m(x)
        perte = nll_von_mises(s, y) if o.tache == "azimut" else torch.nn.functional.smooth_l1_loss(s, y, beta=0.05)
        opt.zero_grad()
        perte.backward()
        opt.step()
        plan.step()
        if i % 50 == 0 or i == o.pas:
            m.eval()
            with torch.no_grad():
                s = m(xv)
            if o.tache == "azimut":
                e = np.abs(ecart(np.degrees(np.arctan2(s[:, 0], s[:, 1])), np.degrees(yv)))
                info = f"erreur médiane {np.median(e):.1f}°, > 90° : {np.mean(e > 90):.0%}"
            else:
                e = (s - yv).norm(dim=1).numpy() * LARGE_M / 2
                info = f"erreur médiane {np.median(e):.1f} m, > 10 m : {np.mean(e > 10):.0%}"
            print(f"{i} perte {perte.item():.3f} | validation {info} | {time.time() - t0:.0f} s", flush=True)
    (RACINE / "modeles").mkdir(exist_ok=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()},
               RACINE / f"modeles/{o.tache}_{o.graine}.pt")


if __name__ == "__main__":
    main()
