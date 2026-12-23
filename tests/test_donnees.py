import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from donnees import azimut, charger, degrader, ecart, ecart_axe, fenetre, moyenne  # noqa: E402
from entrainer import nll_von_mises  # noqa: E402


@pytest.mark.parametrize("rotor,attendu", [((10, 0), 0), ((20, 10), 90), ((10, 20), 180), ((0, 10), 270)])
def test_azimut_points_cardinaux(rotor, attendu):
    assert azimut(rotor, (10, 10)) == pytest.approx(attendu)


def test_angles_autour_du_nord():
    assert abs(ecart(359, 1)) == 2 and ecart_axe(1, 180) == 1
    assert min(moyenne([350, 10]), 360 - moyenne([350, 10])) < 1e-6


@pytest.mark.parametrize("rot,miroir", [(0, False), (37, False), (200, True), (90, True)])
def test_rotation_et_miroir_transforment_l_azimut(rot, miroir):
    rotor, arriere = np.array([380, 300]), np.array([330, 340])
    _, m = fenetre(np.zeros((700, 700, 3), np.uint8), rotor, 48, rot, miroir)
    a = azimut(rotor, arriere) + rot
    obtenu = azimut(m @ [*rotor, 1], m @ [*arriere, 1])
    assert abs(ecart(obtenu, -a if miroir else a)) < 1e-6


def test_degrader_garde_la_taille_et_lisse():
    x = np.random.default_rng(0).integers(0, 255, (160, 160, 3), dtype=np.uint8)
    y = degrader(x, 48, 1.0)
    assert y.shape == x.shape and y.std() < x.std()


def test_perte_minimale_dans_la_bonne_direction():
    a = torch.tensor([1.0])
    bon = torch.stack([torch.sin(a), torch.cos(a)], 1) * 10
    assert nll_von_mises(bon, a) < nll_von_mises(-bon, a)


def test_aucun_parc_commun_entre_les_parties():
    parcs = {p: {x["parc"] for x in charger(p)} for p in ("entrainement", "validation", "test")}
    assert not parcs["test"] & (parcs["entrainement"] | parcs["validation"])
    assert not parcs["entrainement"] & parcs["validation"]
