# Orientation des éoliennes à partir d'images aériennes

À quelques degrés près, dans quelle direction regarde une éolienne vue du ciel ? Et jusqu'à quelle finesse d'image la réponse reste-t-elle fiable ?

![Exemples](reports/exemples.jpg)

*Parcs de test. Blanc : étiquette. Orange : prédiction. En haut, pixels de 0,5 m ; en bas, 2 m. La dernière colonne montre la pire erreur de la série à 0,5 m : à 2 m, le modèle se trompe de 81° sur cette éolienne.*

## Résultats

53 éoliennes de 18 parcs, dont aucun n'a servi à l'entraînement. Le modèle a été choisi sur 10 autres parcs ; le test a été lancé une seule fois.

| Pixel au sol | Erreur médiane [intervalle à 95 %] | 9 cas sur 10 sous | Écart ≤ 10° | Avant/arrière inversé | Méthode sans apprentissage (axe seul) |
|---|---|---|---|---|---|
| 0,2 m (image d'origine) | 2,3° [1,5 ; 3,0] | 6,6° | 96 % | 0 | 7,0° |
| 0,5 m | 2,2° [1,6 ; 2,9] | 6,5° | 96 % | 0 | 6,7° |
| 1 m | 1,8° [1,6 ; 3,1] | 6,4° | 96 % | 0 | 8,5° |
| 2 m | 1,9° [1,3 ; 3,1] | 7,7° | 94 % | 0 | 10,6° |
| 3 m | 3,5° [2,8 ; 5,6] | 78,8° | 75 % | 5 | 12,6° |

- **L'erreur est du même ordre que celle des étiquettes.** 20 éoliennes de test ont été étiquetées une seconde fois à l'aveugle, sous une rotation inconnue : écart médian de 2,9°, maximum 13,9°. Les différences entre 0,2 et 2 m ne sont donc pas significatives.
- **La rupture se situe entre 2 et 3 m** : les confusions avant/arrière apparaissent.
- **La confiance repère les sites sans éolienne** (démontée, ou pas encore construite sur la photo). À 0,2 m, elle vaut au plus 0,33 sur les 11 sites vides et au moins 3,47 sur les 53 éoliennes.
- **Repères** : répondre toujours la direction dominante des données d'entraînement donne 25,7° d'erreur médiane. La méthode sans apprentissage reçoit la vraie position du rotor, et ne distingue pas l'avant de l'arrière.

![Erreur selon la résolution](reports/erreur_resolution.png)

### Contrôle sans étiquette

Sur 104 autres sites des parcs de test, 11 prédictions s'écartent de plus de 45° de la moyenne de leur parc. Vérification à l'œil : 4 sites n'ont pas d'éolienne (confiance proche de 0), et les 7 autres flèches sont correctes. Des machines voisines peuvent donc regarder ailleurs, et l'accord entre voisines n'est pas une vérité terrain.

## Méthode

1. **Localiser** : un ResNet-18 trouve le centre du rotor dans une image de 140 m de côté (erreur médiane 3,1 m).
2. **Orienter** : un second ResNet-18 lit une fenêtre de 48 m et donne un vecteur. Sa direction est l'azimut, sa longueur la confiance (perte de von Mises, adaptée aux angles : 359° et 1° sont voisins).
3. **Moyenner** : huit rotations de la fenêtre sont ramenées au nord puis combinées.

Les images d'entraînement sont tournées au hasard sur 360°, pour que le réseau ne retienne pas le vent dominant. Le premier modèle inversait l'avant et l'arrière quand le rotor était mal centré (2 cas sur 30 en validation) ; un second entraînement avec des fenêtres décalées a supprimé ces cas à 0,2 m.

L'azimut est mesuré de l'arrière de la nacelle vers le rotor. Les deux points sont presque à la même hauteur : l'inclinaison de la prise de vue déplace l'éolienne, mais change peu cette direction.

## Limites

- **Ce sont des images aériennes, pas satellitaires.** Les résolutions de 0,3 à 3 m sont simulées en moyennant les pixels. Le flou du capteur, l'atmosphère, le bruit et les vues très obliques ne sont pas reproduits : ces résultats sont probablement optimistes pour un vrai satellite.
- **Les étiquettes sont provisoires** : elles ont été posées sur les images avec l'aide d'un assistant IA, pas mesurées sur les machines. `src/annoter.py` sert à les refaire à la main.
- Petit test : 53 éoliennes en France, rotor d'au moins 60 m, images prises par temps clair. L'effet du modèle d'éolienne ne peut pas être établi (1 à 5 machines par modèle). Les plus petites, N60, ont les erreurs les plus fortes (3 machines, médiane 10°).
- La position approximative de l'éolienne est connue (OpenStreetMap). La recherche dans une grande image n'est pas traitée.
- Une seule graine d'entraînement.

## Reproduire

```bash
pip install -r requirements.txt
python src/collecter.py                                  # facultatif : les images sont dans data/images
python src/entrainer.py position --pas 400
python src/entrainer.py azimut --pas 500
python src/entrainer.py azimut --reprise --decalage-m 3.5 --pas 400
python src/evaluer.py test && python src/coherence.py && python src/absences.py && python src/figures.py
pytest -q tests
```

Les poids des réseaux ne sont pas dans le dépôt : il faut refaire l'entraînement. Compter environ 35 minutes sur un processeur 8 fils, sans carte graphique. Étiquettes : 86 éoliennes d'entraînement, 30 de validation, 53 de test. `python src/planche.py` crée les planches de relecture.

## Sources

- Images : BD ORTHO®, © IGN, [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/), service de la Géoplateforme.
- Positions, modèles et diamètres : © contributeurs [OpenStreetMap](https://www.openstreetmap.org/copyright), licence ODbL.
