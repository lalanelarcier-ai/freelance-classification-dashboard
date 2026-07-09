import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy import stats
import matplotlib.pyplot as plt

st.set_page_config(page_title="Dashboard Freelance", layout="wide")

@st.cache_data
def charger_donnees():
    try:
        return pd.read_csv("donnees_plateforme_freelance.csv")
    except Exception as e:
        st.error(f"Erreur de chargement du fichier CSV : {e}")
        return None

df = charger_donnees()

st.title("Système de Classification des Freelances")

if df is not None:
    tab_visu, tab_biv, tab_kmeans, tab_train, tab_test = st.tabs([
        "Visualisation de données", 
        "Analyse bivariée",
        "Segmentation K-Means",
        "Entraînement de l'arbre de décision", 
        "Tester le modèle"
    ])

    with tab_visu:
        st.subheader("Aperçu de la Base de Données")
        st.dataframe(df)

        st.markdown("---")
        st.subheader("Analyse Univariée : Score de Satisfaction")

        COL_SAT_UNIV = "Indicateur1_Satisfaction"
        serie_sat = df[COL_SAT_UNIV]

        moyenne = serie_sat.mean()
        mediane = serie_sat.median()
        ecart_type = serie_sat.std()
        minimum = serie_sat.min()
        maximum = serie_sat.max()

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Moyenne", f"{moyenne:.1f}")
        col2.metric("Médiane", f"{mediane:.1f}")
        col3.metric("Écart-type", f"{ecart_type:.1f}")
        col4.metric("Minimum", f"{minimum:.1f}")
        col5.metric("Maximum", f"{maximum:.1f}")

        Q1 = serie_sat.quantile(0.25)
        Q3 = serie_sat.quantile(0.75)
        IQR = Q3 - Q1
        borne_inf = Q1 - 1.5 * IQR
        borne_sup = Q3 + 1.5 * IQR
        outliers = df[(serie_sat < borne_inf) | (serie_sat > borne_sup)]

        st.write(
            f"Valeurs atypiques détectées (règle IQR, en dehors de "
            f"[{borne_inf:.1f} ; {borne_sup:.1f}]) : **{len(outliers)}** freelance(s)."
        )

        col_hist, col_box = st.columns(2)
        with col_hist:
            fig_hist, ax_hist = plt.subplots(figsize=(5, 4))
            sns.histplot(serie_sat, kde=True, ax=ax_hist, color="skyblue")
            ax_hist.set_title("Distribution du Score de Satisfaction")
            ax_hist.set_xlabel("Satisfaction (%)")
            st.pyplot(fig_hist)
        with col_box:
            fig_box, ax_box = plt.subplots(figsize=(5, 4))
            sns.boxplot(x=serie_sat, ax=ax_box, color="lightgreen")
            ax_box.set_title("Boxplot de la Satisfaction")
            ax_box.set_xlabel("Satisfaction (%)")
            st.pyplot(fig_box)

        st.write(
            f"La moyenne ({moyenne:.1f}) et la médiane ({mediane:.1f}) sont proches, "
            f"mais l'histogramme révèle une distribution bimodale : il n'y a pas "
            f"un freelance 'moyen', mais deux profils distincts sur la plateforme."
        )

    with tab_biv:
        st.subheader("Analyse Bivariée : Corrélation de Pearson")
        st.write(
            "Étude du lien entre le chiffre d'affaires et le score de satisfaction "
            "des freelances, à l'aide du coefficient de corrélation de Pearson."
        )

        COL_CA_BIV = "Indicateur2_CA_FCFA"
        COL_SAT_BIV = "Indicateur1_Satisfaction"

        r, p_value = stats.pearsonr(df[COL_CA_BIV], df[COL_SAT_BIV])
        r_carre = r ** 2

        r_abs = abs(r)
        if r_abs < 0.1:
            force = "quasiment nulle"
        elif r_abs < 0.3:
            force = "faible"
        elif r_abs < 0.5:
            force = "modérée"
        elif r_abs < 0.7:
            force = "assez forte"
        else:
            force = "forte"

        sens = "positive (les deux variables augmentent ensemble)" if r > 0 else \
               "négative (l'une augmente quand l'autre diminue)"
        significatif = p_value < 0.05

        col1, col2, col3 = st.columns(3)
        col1.metric("Coefficient r", f"{r:.3f}")
        col2.metric("r carré", f"{r_carre:.3f}")
        col3.metric("p-value", f"{p_value:.2e}")

        st.write(f"Corrélation **{force}**, de direction **{sens}**.")
        st.write(
            f"Statistiquement significative au seuil de 5% : "
            f"**{'oui' if significatif else 'non'}**."
        )

        fig_biv, ax_biv = plt.subplots(figsize=(8, 5))
        sns.regplot(
            data=df, x=COL_CA_BIV, y=COL_SAT_BIV,
            scatter_kws={"alpha": 0.5, "s": 20, "color": "steelblue"},
            line_kws={"color": "red", "label": "Tendance linéaire (régression)"},
            ax=ax_biv
        )
        ax_biv.set_title("Relation entre Chiffre d'Affaires et Score de Satisfaction")
        ax_biv.set_xlabel("Chiffre d'affaires annuel (FCFA)")
        ax_biv.set_ylabel("Score de satisfaction (%)")
        ax_biv.legend()
        st.pyplot(fig_biv)

        st.markdown("---")
        conclusion_signif = "est" if significatif else "n'est pas"
        st.write(
            f"Le lien entre le chiffre d'affaires et le score de satisfaction est "
            f"{force} et {sens.split(' (')[0]} (r = {r:.3f}). Environ "
            f"{round(r_carre*100, 1)}% de la variation du score de satisfaction "
            f"peut être associée à la variation du chiffre d'affaires ; le reste "
            f"s'explique par d'autres facteurs non mesurés ici. Cette corrélation "
            f"{conclusion_signif} statistiquement significative, "
            f"ce qui ne permet pas d'affirmer un lien de causalité directe."
        )

    with tab_kmeans:
        st.subheader("Segmentation Non-Supervisée (K-Means)")
        st.write(
            "Indépendamment de l'étiquette Premium/Standard, cette analyse cherche "
            "si des groupes de freelances apparaissent naturellement à partir de "
            "leur satisfaction et de leur chiffre d'affaires."
        )

        COL_CA = "Indicateur2_CA_FCFA"
        COL_SAT = "Indicateur1_Satisfaction"

        # --- Étape 1 : standardisation ---
        X = df[[COL_CA, COL_SAT]].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # --- Étape 2 : choix de k (coude + silhouette) ---
        k_min, k_max = 2, 7
        resultats_k = {}
        for k in range(k_min, k_max + 1):
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_scaled)
            resultats_k[k] = {
                "inertie": km.inertia_,
                "silhouette": silhouette_score(X_scaled, labels)
            }
        k_optimal = max(resultats_k, key=lambda k: resultats_k[k]["silhouette"])

        col1, col2 = st.columns(2)
        with col1:
            fig_coude, ax_coude = plt.subplots(figsize=(5, 4))
            ax_coude.plot(list(resultats_k.keys()),
                          [r["inertie"] for r in resultats_k.values()], marker="o")
            ax_coude.set_title("Méthode du coude")
            ax_coude.set_xlabel("k")
            ax_coude.set_ylabel("Inertie")
            st.pyplot(fig_coude)
        with col2:
            fig_sil, ax_sil = plt.subplots(figsize=(5, 4))
            ax_sil.plot(list(resultats_k.keys()),
                        [r["silhouette"] for r in resultats_k.values()], marker="o", color="seagreen")
            ax_sil.set_title("Score de silhouette")
            ax_sil.set_xlabel("k")
            ax_sil.set_ylabel("Silhouette")
            st.pyplot(fig_sil)

        st.info(f"k retenu (meilleur score de silhouette) : **{k_optimal}**")

        # --- Étape 3 : K-Means avec k retenu ---
        modele = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
        clusters = modele.fit_predict(X_scaled)
        df_clusters = df.copy()
        df_clusters["cluster"] = clusters

        centroides_reels = scaler.inverse_transform(modele.cluster_centers_)
        centroides_df = pd.DataFrame(centroides_reels, columns=[COL_CA, COL_SAT])
        centroides_df.index.name = "cluster"

        st.write("**Centroïdes (en unités réelles, FCFA et %) :**")
        st.dataframe(centroides_df.round(1))

        # --- Étape 4 : visualisation ---
        fig_cl, ax_cl = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=df_clusters, x=COL_CA, y=COL_SAT, hue="cluster",
                         palette="Set2", alpha=0.6, ax=ax_cl)
        ax_cl.scatter(centroides_df[COL_CA], centroides_df[COL_SAT],
                       marker="X", s=250, c="black", label="Centroïdes")
        ax_cl.set_title("Groupes de freelances identifiés par K-Means")
        ax_cl.legend()
        st.pyplot(fig_cl)

        # --- Étape 5 : comparaison avec l'étiquette commerciale ---
        st.write("**Comparaison avec le classement commercial existant (a posteriori uniquement) :**")
        tableau_croise = pd.crosstab(df_clusters["cluster"], df_clusters["Classement"])
        st.dataframe(tableau_croise)

    with tab_train:
        st.subheader("Configuration et Visualisation de l'Arbre")
        
        X = df[['Indicateur1_Satisfaction', 'Indicateur2_CA_FCFA']]
        y = df['Classement']
        
        clf_global = DecisionTreeClassifier(max_depth=3, random_state=42)
        clf_global.fit(X, y)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        plot_tree(clf_global, feature_names=X.columns, class_names=clf_global.classes_, filled=True, ax=ax)
        st.pyplot(fig)

    with tab_test:
        st.subheader("Formulaire d'Aide à la Décision (Simulation)")
        st.write("Faites varier les curseurs pour simuler un nouveau freelance.")

        X_ia = df[['Indicateur1_Satisfaction', 'Indicateur2_CA_FCFA']]
        y_ia = df['Classement']
        
        clf_test = DecisionTreeClassifier(max_depth=3, random_state=42)
        clf_test.fit(X_ia, y_ia)
        
        sat_input = st.slider("Note de satisfaction du freelance (1 à 5) :", 1.0, 5.0, 4.0, step=0.1)
        ca_input = st.slider("Chiffre d'Affaires annuel estimé (FCFA) :", 0, 10000000, 3500000, step=100000)
        
        prediction = clf_test.predict([[sat_input, ca_input]])[0]
        
        st.markdown("---")
        st.write(f"### Statut prédit pour ce profil : **{prediction}**")
        
        if prediction == 'Premium':
            st.success("Profil éligible au statut Premium !")
        else:
            st.info("Profil Standard.")

else:
    st.error("Impossible de démarrer l'application car le fichier 'donnees_plateforme_freelance.csv' est manquant.")
