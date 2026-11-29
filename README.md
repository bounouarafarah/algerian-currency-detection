# Détection de pièces et de billets par traitement d’image

**Projet académique — Python, OpenCV et NumPy**

Ce projet expérimente la détection de pièces de monnaie et de billets de banque en dinars algériens (DZD) à partir d’images. Il s’appuie sur des techniques classiques de traitement d’image et de vision par ordinateur.

> **À savoir :** il s’agit d’un prototype académique basé sur des règles géométriques et des seuils fixes en pixels. Ce n’est pas un modèle d’intelligence artificielle entraîné et les valeurs retournées sont des estimations expérimentales, pas une reconnaissance fiable des coupures dans toutes les conditions.

## Fonctionnalités

- Conversion de l’image en niveaux de gris.
- Lissage par filtre passe-bas gaussien.
- Binarisation automatique avec le seuillage d’Otsu.
- Nettoyage du masque par opération morphologique d’ouverture.
- Extraction des contours et détection des objets candidats.
- Classification géométrique des objets en pièces ou billets.
- Estimation expérimentale de la valeur en DZD à partir de la surface et de la largeur en pixels.
- Détection de groupes d’objets dont les rectangles englobants se chevauchent.
- Affichage des détections et interaction par clic pour mettre un objet en évidence.

## Technologies

- **Python 3**
- **OpenCV** pour le traitement d’image et l’affichage
- **NumPy** pour les calculs numériques

## Structure du dépôt

```text
coin-banknote-detection/
├── data/
│   ├── money.jpg
│   ├── mmoney.jpeg
│   └── photo2.jpg
├── image_processing/
│   ├── __init__.py
│   ├── detect.py
│   └── filters.py
├── outputs/
│   └── .gitkeep
├── .gitignore
├── main.py
├── README.md
├── README_EN.md
└── requirements.txt
```

## Installation

1. Cloner le dépôt et ouvrir un terminal dans son dossier :

   ```bash
   git clone <URL_DU_DEPOT>
   cd coin-banknote-detection
   ```

2. Créer et activer un environnement virtuel (recommandé) :

   **Windows**
   ```bash
   python -m venv .venv
   .venv\\Scripts\\activate
   ```

   **Linux / macOS**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Installer les dépendances :

   ```bash
   pip install -r requirements.txt
   ```

## Exécution

Lancer le programme avec l’image d’exemple par défaut :

```bash
python main.py
```

Choisir une autre image :

```bash
python main.py --image data/mmoney.jpeg
```

Enregistrer une image annotée :

```bash
python main.py --image data/money.jpg --save outputs/money_result.png
```

Exécuter sans ouvrir de fenêtre graphique :

```bash
python main.py --image data/money.jpg --save outputs/money_result.png --no-display
```

Dans la fenêtre OpenCV, cliquer sur un objet détecté pour afficher sa zone mise en évidence et obtenir les informations correspondantes dans le terminal.

## Principe de traitement

1. **Prétraitement :** passage en niveaux de gris, puis réduction du bruit par filtrage gaussien.
2. **Segmentation :** seuillage d’Otsu, inversion du masque et nettoyage morphologique.
3. **Extraction :** recherche des contours externes et filtrage par aire minimale.
4. **Classification :** calcul du rapport largeur/hauteur et de la circularité pour distinguer les objets ronds des objets allongés.
5. **Estimation :** application de seuils fixes sur l’aire ou la largeur pour associer une valeur indicative en DZD.
6. **Analyse des chevauchements :** regroupement des objets dont les rectangles englobants se recouvrent.

## Limites et pistes d’amélioration

- Les seuils de taille sont exprimés en pixels : les résultats dépendent donc de la résolution, de la distance de prise de vue et de l’échelle des objets.
- L’éclairage, les ombres, le contraste et le fond peuvent affecter la segmentation.
- Les objets très proches ou fortement superposés peuvent être fusionnés en un seul contour.
- La classification repose sur la forme et des seuils prédéfinis ; elle ne vérifie pas les éléments visuels de sécurité ni les inscriptions des billets.
- Une amélioration possible serait de constituer un jeu de données annoté, calibrer les seuils sur des images variées et évaluer séparément la précision de détection et celle de l’estimation des valeurs.

## Langue

Une version anglaise de cette documentation est disponible dans [`README_EN.md`](README_EN.md).
