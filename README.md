# Dashboard Freelance — Analyse de Données & Machine Learning

Application web interactive d'aide à la décision pour une plateforme de mise en relation freelance/client. Le projet combine statistique descriptive, apprentissage non supervisé et apprentissage supervisé pour segmenter et prédire le statut commercial (Standard / Premium) d'un freelance à partir de deux indicateurs mesurables.

Ce projet est né d'un travail pratique universitaire (statistiques et analyse de données) puis retravaillé et complété en projet personnel.

## Aperçu

L'application permet de :
- explorer la base de données brute des freelances,
- analyser la distribution du score de satisfaction (statistique univariée),
- mesurer et visualiser la relation entre satisfaction et chiffre d'affaires (statistique bivariée),
- découvrir des groupes naturels de profils par apprentissage non supervisé (K-Means),
- entraîner et visualiser un arbre de décision pour prédire le statut d'un freelance (apprentissage supervisé),
- simuler en temps réel le statut prédit d'un nouveau freelance à partir de curseurs interactifs.

## Fonctionnalités par onglet

### 1. Visualisation de données
Aperçu tabulaire complet de la base de données, et analyse univariée du score de satisfaction : moyenne, médiane, écart-type, min/max, détection des valeurs atypiques (règle interquartile), histogramme avec courbe de densité et boxplot.

### 2. Analyse bivariée
Calcul du coefficient de corrélation de Pearson (r) et du coefficient de détermination (r²) entre le chiffre d'affaires et le score de satisfaction, test de significativité statistique (p-value), et nuage de points avec droite de régression.

### 3. Segmentation K-Means
Standardisation des variables (StandardScaler), sélection du nombre de clusters via la méthode du coude et le score de silhouette, application de K-Means, visualisation des groupes et de leurs centroïdes (ramenés à l'échelle réelle), et comparaison a posteriori avec le classement commercial existant.

### 4. Entraînement de l'arbre de décision
Entraînement d'un arbre de décision (profondeur limitée pour éviter le surapprentissage) et visualisation graphique de la logique de décision extraite.

### 5. Tester le modèle
Formulaire interactif permettant de simuler un nouveau profil de freelance (curseurs de satisfaction et de chiffre d'affaires) et d'obtenir une prédiction instantanée de son statut.

## Stack technique

- **Python 3**
- **Streamlit** — interface web interactive
- **Pandas / NumPy** — manipulation de données
- **Scikit-learn** — StandardScaler, KMeans, DecisionTreeClassifier, silhouette_score
- **SciPy** — test de corrélation de Pearson
- **Matplotlib / Seaborn** — visualisation de données

## Installation

```bash
git clone https://github.com/lalanelarcier-ai/freelance-classification-dashboard.git
cd freelance-classification-dashboard

python3 -m venv venv
source venv/bin/activate      # Windows : venv\Scripts\activate

pip install -r requirements.txt
```

## Lancement

```bash
streamlit run app.py
```

L'application s'ouvre automatiquement dans le navigateur à l'adresse `http://localhost:8501`.

## Structure du projet

```
.
├── app.py                              # Application Streamlit principale
├── donnees_plateforme_freelance.csv    # Jeu de données
├── requirements.txt                    # Dépendances Python
└── README.md
```

## Jeu de données

Le fichier `donnees_plateforme_freelance.csv` contient 1000 observations avec trois colonnes :

| Colonne | Description |
|---|---|
| `Indicateur1_Satisfaction` | Score de satisfaction du freelance (0-100) |
| `Indicateur2_CA_FCFA` | Chiffre d'affaires annuel estimé (FCFA) |
| `Classement` | Statut commercial existant : `Standard` ou `Premium` |

## Limites connues

- Les données sont simulées, la relation entre les variables y est donc plus nette que dans un contexte réel.
- L'arbre de décision affiché dans l'interface est réentraîné à la volée sur l'ensemble des données pour la démonstration interactive ; une évaluation rigoureuse (accuracy, matrice de confusion) nécessite une séparation entraînement/test distincte.
- K-Means suppose des clusters de forme globalement sphérique ; d'autres variables (ancienneté, secteur d'activité, type de client) pourraient révéler une structure différente.

## Licence

Projet personnel à but pédagogique.
