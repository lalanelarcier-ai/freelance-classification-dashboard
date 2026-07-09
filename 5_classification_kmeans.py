import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans



CHEMIN_CSV = "donnees_plateforme_freelance.csv"
df = pd.read_csv(CHEMIN_CSV)

COL_CA = "Indicateur2_CA_FCFA"
COL_SATISFACTION = "Indicateur1_Satisfaction"
COL_LABEL_COMMERCIAL = "Classement"  

print(f"Données chargées : {df.shape[0]} freelances, colonnes = {list(df.columns)}")


def preparer_donnees(df: pd.DataFrame):

    X = df[[COL_CA, COL_SATISFACTION]].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


X_scaled, scaler = preparer_donnees(df)


def trouver_k_optimal(X_scaled: np.ndarray, k_min: int = 2, k_max: int = 7,
                       chemin_sauvegarde: str = "choix_du_k_coude_silhouette.png") -> dict:
    
    resultats = {}
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        resultats[k] = {
            "inertie": km.inertia_,
            "silhouette": silhouette_score(X_scaled, labels)
        }

    ks = list(resultats.keys())
    inerties = [resultats[k]["inertie"] for k in ks]
    silhouettes = [resultats[k]["silhouette"] for k in ks]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(ks, inerties, marker="o", color="steelblue")
    axes[0].set_title("Méthode du coude")
    axes[0].set_xlabel("Nombre de clusters (k)")
    axes[0].set_ylabel("Inertie intra-cluster")

    axes[1].plot(ks, silhouettes, marker="o", color="seagreen")
    axes[1].set_title("Score de silhouette")
    axes[1].set_xlabel("Nombre de clusters (k)")
    axes[1].set_ylabel("Score de silhouette")

    plt.tight_layout()
    plt.savefig(chemin_sauvegarde, dpi=150)
    plt.show()
    print(f"\n Graphique de choix de k sauvegardé : {chemin_sauvegarde}")

    return resultats

resultats_k = trouver_k_optimal(X_scaled)

k_optimal = max(resultats_k, key=lambda k: resultats_k[k]["silhouette"])

print("\n Choix du nombre de clusters")
for k, r in resultats_k.items():
    marqueur = "  <-- retenu" if k == k_optimal else ""
    print(f"k={k} : inertie={r['inertie']:.1f}  silhouette={r['silhouette']:.4f}{marqueur}")
print(f"\n Valeur de k retenue : {k_optimal} (meilleur score de silhouette)")


def appliquer_kmeans(df: pd.DataFrame, X_scaled: np.ndarray, scaler: StandardScaler, k: int) -> tuple:
   
    modele = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = modele.fit_predict(X_scaled)

    df_resultat = df.copy()
    df_resultat["cluster"] = clusters

    centroides_reels = scaler.inverse_transform(modele.cluster_centers_)
    centroides_df = pd.DataFrame(
        centroides_reels,
        columns=[COL_CA, COL_SATISFACTION]
    )
    centroides_df.index.name = "cluster"
    centroides_df["effectif"] = df_resultat["cluster"].value_counts().sort_index().values

    return df_resultat, centroides_df, modele

df, centroides, modele_kmeans = appliquer_kmeans(df, X_scaled, scaler, k_optimal)

print("\n Caractérisation des clusters (centroïdes en unités réelles)")
print(centroides.round(1))


def tracer_clusters(df: pd.DataFrame, centroides: pd.DataFrame,
                     chemin_sauvegarde: str = "clusters_freelances_kmeans.png"):
   
    plt.figure(figsize=(8, 6))
    palette = sns.color_palette("Set2", n_colors=df["cluster"].nunique())

    sns.scatterplot(
        data=df, x=COL_CA, y=COL_SATISFACTION,
        hue="cluster", palette=palette, alpha=0.6, s=30, legend="full"
    )

    plt.scatter(
        centroides[COL_CA], centroides[COL_SATISFACTION],
        marker="X", s=250, c="black", label="Centroïdes", zorder=5
    )

    plt.title("Groupes de freelances identifiés par K-Means (indépendamment du classement commercial)")
    plt.xlabel("Chiffre d'affaires annuel (FCFA)")
    plt.ylabel("Score de satisfaction (%)")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.savefig(chemin_sauvegarde, dpi=150)
    plt.show()
    print(f"\n Graphique des clusters sauvegardé : {chemin_sauvegarde}")

tracer_clusters(df, centroides)

tableau_croise = pd.crosstab(df["cluster"], df[COL_LABEL_COMMERCIAL])
print("\n Tableau croisé : cluster K-Means vs classement commercial existant")
print(tableau_croise)
