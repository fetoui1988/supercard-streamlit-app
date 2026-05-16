# ==========================================
# Application Streamlit - Projet SuperCard
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

import sklearn.model_selection as ms
import sklearn.linear_model as lm
import sklearn.tree as tree

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn import metrics


# ==========================================
# Configuration Streamlit
# ==========================================

st.set_page_config(
    page_title="Projet SuperCard",
    page_icon="💳",
    layout="wide"
)


# ==========================================
# CSS personnalisé
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f4f6f9;
}

h1 {
    color: #003366;
    text-align: center;
    font-size: 42px;
}

h2, h3 {
    color: #004080;
}

.stButton>button {
    background-color: #003366;
    color: white;
    border-radius: 10px;
    padding: 10px 20px;
    font-size: 16px;
}

.stButton>button:hover {
    background-color: #0059b3;
    color: white;
}

[data-testid="stDataFrame"] th {
    background-color: #003366 !important;
    color: white !important;
    text-align: center !important;
}

[data-testid="stDataFrame"] td {
    text-align: center !important;
}

[data-testid="stDataFrame"] tbody tr:hover {
    background-color: #d9ecff !important;
    transition: 0.3s;
    cursor: pointer;
}

.info-box {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border-left: 6px solid #003366;
    box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}

.chart-card {
    background-color: white;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 2px 2px 12px rgba(0,0,0,0.12);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
    margin-bottom: 20px;
}

.chart-card:hover {
    transform: scale(1.03);
    box-shadow: 4px 4px 20px rgba(0,0,0,0.25);
}

.chart-title {
    color: #003366;
    font-size: 20px;
    font-weight: bold;
    text-align: center;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# Fonctions
# ==========================================

def afficher_graphique(fig, titre):
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown(f'<div class="chart-title">{titre}</div>', unsafe_allow_html=True)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)


def calculer_metriques(y_true, y_pred):
    cm = metrics.confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    sensibilite = tp / (tp + fn)
    specificite = tn / (tn + fp)

    return cm, accuracy, sensibilite, specificite


def afficher_resultats(nom_modele, y_true, y_pred):
    cm, accuracy, sensibilite, specificite = calculer_metriques(y_true, y_pred)

    st.subheader(nom_modele)

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", round(accuracy, 3))
    c2.metric("Sensibilité", round(sensibilite, 3))
    c3.metric("Spécificité", round(specificite, 3))

    cm_df = pd.DataFrame(
        cm,
        columns=["Predicted 0", "Predicted 1"],
        index=["Réel 0", "Réel 1"]
    )

    st.write("Matrice de confusion")
    st.dataframe(
        cm_df.style.highlight_max(axis=0, color="#90EE90"),
        use_container_width=True
    )

    return accuracy, sensibilite, specificite


# ==========================================
# Titre
# ==========================================

st.title("💳 Projet Machine Learning - SuperCard")

st.markdown("""
<div class="info-box">

<h3>Projet de session universitaire</h3>

<p>
Cette application a été réalisée par Atef Fetoui dans le cadre d’un projet de session
sur la prédiction du paiement régulier des clients de la carte SuperCard.
</p>

<p>
Le projet compare :
<ul>
<li>Régression logistique</li>
<li>Régression logistique avec LASSO</li>
<li>Arbre de classification</li>
<li>Réseau de neurones</li>
</ul>
</p>

<p>
🏆 <b>Note obtenue : 96 %</b>
</p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# Chargement des données
# ==========================================

url = "https://raw.githubusercontent.com/janoschortmann/AOT5325/main/clients-SuperCard.csv"

df = pd.read_csv(url)

df.set_index("ID", inplace=True)


# ==========================================
# Préparation des données
# ==========================================

df_dummies = df.copy()

mapping = {
    "no": 0,
    "yes": 1,
    "No": 0,
    "Yes": 1,
    "Non": 0,
    "Oui": 1
}

for col in ["default", "housing", "loan", "y"]:
    df_dummies[col] = df_dummies[col].map(mapping)

df_dummies["y"] = df_dummies["y"].astype(int)

df_dummies = pd.get_dummies(
    df_dummies,
    columns=["education"],
    drop_first=True,
    dtype="int64"
)

cols = [col for col in df_dummies.columns if col != "y"] + ["y"]
df_dummies = df_dummies[cols]

X = df_dummies.drop("y", axis=1)
y = df_dummies["y"]

X_train, X_test, y_train, y_test = ms.train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=1
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# Modèle 1 : Régression logistique
# ==========================================

logistic_regressor = lm.LogisticRegression(max_iter=1000)

logistic_regression = logistic_regressor.fit(
    X_train_scaled,
    y_train
)

y_test_predict_log = logistic_regression.predict(
    X_test_scaled
)


# ==========================================
# Modèle 2 : Régression logistique avec LASSO
# ==========================================

alpha_range = np.logspace(-4, 1, 100)

logreg_lasso_object = lm.LogisticRegressionCV(
    cv=5,
    Cs=alpha_range,
    penalty="l1",
    solver="liblinear",
    max_iter=1000
)

logreg_lasso = logreg_lasso_object.fit(
    X_train_scaled,
    y_train
)

y_test_predict_lasso = logreg_lasso.predict(
    X_test_scaled
)


# ==========================================
# Modèle 3 : Arbre de classification
# ==========================================

full_tree_object = tree.DecisionTreeClassifier(
    random_state=1
)

full_tree = full_tree_object.fit(
    X_train,
    y_train
)

y_test_predict_tree = full_tree.predict(
    X_test
)


# ==========================================
# Modèle 4 : Réseau de neurones avec scikit-learn
# ==========================================

model = MLPClassifier(
    hidden_layer_sizes=(10,),
    activation="relu",
    solver="adam",
    max_iter=1000,
    random_state=1
)

model.fit(
    X_train_scaled,
    y_train
)

y_test_predict_nn = model.predict(
    X_test_scaled
)

y_test_prob_nn = model.predict_proba(
    X_test_scaled
)[:, 1]


# ==========================================
# Sidebar
# ==========================================

st.sidebar.title("Navigation")

section = st.sidebar.radio(
    "Choisir une section",
    [
        "Données",
        "Analyse exploratoire",
        "Transformation",
        "Résultats modèles",
        "Comparaison",
        "Prédiction cliente"
    ]
)


# ==========================================
# Section 1 : Données
# ==========================================

if section == "Données":

    st.header("1. Jeu de données")

    st.write("""
    Le jeu de données contient les informations de clients de la carte SuperCard.
    La variable cible est `y`, qui indique si le client paie régulièrement sa carte.
    """)

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.subheader("Dimensions du dataset")
    st.write("Nombre de lignes :", df.shape[0])
    st.write("Nombre de colonnes :", df.shape[1])

    st.subheader("Types des variables")

    st.dataframe(
        pd.DataFrame(df.dtypes, columns=["Type"]),
        use_container_width=True
    )

    st.subheader("Statistiques descriptives")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )


# ==========================================
# Section 2 : Analyse exploratoire
# ==========================================

if section == "Analyse exploratoire":

    st.header("2. Analyse exploratoire")

    col1, col2 = st.columns(2)

    with col1:

        fig1, ax1 = plt.subplots(figsize=(7, 4))

        sns.histplot(
            data=df,
            x="age",
            hue="y",
            bins=20,
            kde=True,
            ax=ax1
        )

        ax1.set_title("")
        ax1.set_xlabel("Âge du client")
        ax1.set_ylabel("Nombre de clients")

        afficher_graphique(
            fig1,
            "Distribution de l'âge selon le paiement"
        )

        st.markdown("""
        <div class="info-box">
        La majorité des clients se situe entre 25 et 55 ans.
        Les deux groupes présentent des distributions relativement proches.
        </div>
        """, unsafe_allow_html=True)

    with col2:

        fig2, ax2 = plt.subplots(figsize=(7, 4))

        sns.countplot(
            data=df,
            x="default",
            hue="y",
            ax=ax2
        )

        ax2.set_title("")
        ax2.set_xlabel("Historique de défaut")
        ax2.set_ylabel("Nombre de clients")

        afficher_graphique(
            fig2,
            "Paiement selon l'historique de défaut"
        )

        st.markdown("""
        <div class="info-box">
        La majorité des clients n’ont pas d’historique de défaut.
        Le défaut reste un indicateur de risque financier.
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Distribution de la balance")

    df_balance = df.copy()

    bins = range(-6000, 13000, 1000)
    labels = [f"({i},{i+1000}]" for i in bins[:-1]]

    df_balance["balance_classe"] = pd.cut(
        df_balance["balance"],
        bins=bins,
        labels=labels
    )

    fig3, ax3 = plt.subplots(figsize=(14, 5))

    sns.countplot(
        data=df_balance,
        x="balance_classe",
        hue="y",
        palette=["#ff6b6b", "#4dabf7"],
        ax=ax3
    )

    zero_index = labels.index("(-1000,0]")

    ax3.axvline(
        x=zero_index + 0.5,
        color="black",
        linestyle="--",
        linewidth=2
    )

    ax3.text(
        2,
        ax3.get_ylim()[1] * 0.9,
        "Zone négative",
        color="red",
        fontweight="bold"
    )

    ax3.text(
        8,
        ax3.get_ylim()[1] * 0.9,
        "Zone positive",
        color="blue",
        fontweight="bold"
    )

    ax3.set_title("")
    ax3.set_xlabel("Balance du client par classes")
    ax3.set_ylabel("Nombre de clients")

    plt.xticks(rotation=45)

    afficher_graphique(
        fig3,
        "Paiement de la carte selon les classes de balance"
    )

    st.markdown("""
    <div class="info-box">
    La ligne noire sépare les balances négatives et positives.
    Les balances positives semblent associées à une meilleure situation financière.
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# Section 3 : Transformation
# ==========================================

if section == "Transformation":

    st.header("3. Transformation des variables")

    st.write("""
    Les variables binaires `default`, `housing`, `loan` et `y` sont transformées en 0 et 1.
    La variable `education` est transformée en variables muettes.
    """)

    st.subheader("DataFrame transformé")

    st.dataframe(
        df_dummies.head(20),
        use_container_width=True
    )

    st.subheader("Séparation train / test")

    st.write("X_train :", X_train.shape)
    st.write("X_test :", X_test.shape)
    st.write("y_train :", y_train.shape)
    st.write("y_test :", y_test.shape)

    st.subheader("Vérification de y")

    st.write("Valeurs de y :", df_dummies["y"].unique())
    st.write("Type de y :", df_dummies["y"].dtype)

    st.subheader("Aperçu des données normalisées")

    X_train_scaled_df = pd.DataFrame(
        X_train_scaled,
        columns=X_train.columns
    )

    st.dataframe(
        X_train_scaled_df.head(20),
        use_container_width=True
    )

    summary = pd.DataFrame({
        "Moyenne": X_train_scaled_df.mean(),
        "Écart-type": X_train_scaled_df.std()
    }).round(3)

    st.subheader("Moyenne et écart-type après normalisation")

    st.dataframe(
        summary,
        use_container_width=True
    )


# ==========================================
# Section 4 : Résultats modèles
# ==========================================

if section == "Résultats modèles":

    st.header("4. Résultats des modèles")

    afficher_resultats(
        "Régression logistique",
        y_test,
        y_test_predict_log
    )

    afficher_resultats(
        "Régression logistique avec LASSO",
        y_test,
        y_test_predict_lasso
    )

    afficher_resultats(
        "Arbre de classification",
        y_test,
        y_test_predict_tree
    )

    afficher_resultats(
        "Réseau de neurones",
        y_test,
        y_test_predict_nn
    )

    st.subheader("Visualisation de l'arbre de classification")

    fig_tree, ax_tree = plt.subplots(figsize=(20, 10))

    tree.plot_tree(
        full_tree,
        feature_names=X_train.columns,
        class_names=["0", "1"],
        filled=True,
        max_depth=3,
        ax=ax_tree
    )

    st.pyplot(fig_tree)


# ==========================================
# Section 5 : Comparaison
# ==========================================

if section == "Comparaison":

    st.header("5. Comparaison des modèles")

    resultats = []

    for nom, pred in [
        ("Régression logistique", y_test_predict_log),
        ("LASSO", y_test_predict_lasso),
        ("Arbre", y_test_predict_tree),
        ("Réseau de neurones", y_test_predict_nn)
    ]:
        cm, accuracy, sensibilite, specificite = calculer_metriques(
            y_test,
            pred
        )

        resultats.append([
            nom,
            accuracy,
            sensibilite,
            specificite
        ])

    resultats_df = pd.DataFrame(
        resultats,
        columns=[
            "Modèle",
            "Accuracy",
            "Sensibilité",
            "Spécificité"
        ]
    )

    st.dataframe(
        resultats_df.style.format({
            "Accuracy": "{:.3f}",
            "Sensibilité": "{:.3f}",
            "Spécificité": "{:.3f}"
        }),
        use_container_width=True
    )

    fig_compare, ax_compare = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=resultats_df,
        x="Modèle",
        y="Accuracy",
        ax=ax_compare
    )

    ax_compare.set_title("Comparaison des modèles selon l'accuracy")
    ax_compare.set_xlabel("Modèle")
    ax_compare.set_ylabel("Accuracy")

    plt.xticks(rotation=25)

    st.pyplot(fig_compare)

    st.markdown("""
    <div class="info-box">
    Le choix du modèle final repose sur la performance globale,
    la sensibilité, la spécificité et la capacité de généralisation.
    Le réseau de neurones est retenu dans le rapport car il offre le meilleur compromis.
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# Section 6 : Prédiction cliente
# ==========================================

if section == "Prédiction cliente":

    st.header("6. Prédiction pour une nouvelle cliente")

    col1, col2, col3 = st.columns(3)

    with col1:

        id_client = st.number_input(
            "ID",
            value=32435
        )

        age = st.number_input(
            "Âge",
            value=39
        )

        education = st.selectbox(
            "Éducation",
            ["primary", "secondary", "tertiary"],
            index=1
        )

    with col2:

        default = st.selectbox(
            "Historique de défaut",
            ["no", "yes"]
        )

        balance = st.number_input(
            "Balance",
            value=1259
        )

    with col3:

        housing = st.selectbox(
            "Propriétaire du logement",
            ["no", "yes"]
        )

        loan = st.selectbox(
            "Prêt en cours",
            ["no", "yes"],
            index=1
        )

    def predict_client_nn(
        age,
        education,
        default,
        balance,
        housing,
        loan
    ):

        new_client = pd.DataFrame({
            "age": [age],
            "education": [education],
            "default": [default],
            "balance": [balance],
            "housing": [housing],
            "loan": [loan]
        })

        new_client["default"] = new_client["default"].map({
            "no": 0,
            "yes": 1
        })

        new_client["housing"] = new_client["housing"].map({
            "no": 0,
            "yes": 1
        })

        new_client["loan"] = new_client["loan"].map({
            "no": 0,
            "yes": 1
        })

        new_client = pd.get_dummies(
            new_client,
            columns=["education"],
            dtype="int64"
        )

        for col in X_train.columns:

            if col not in new_client.columns:

                new_client[col] = 0

        new_client = new_client[X_train.columns]

        new_client_scaled = scaler.transform(
            new_client
        )

        proba = model.predict_proba(
            new_client_scaled
        )[0][1]

        prediction = model.predict(
            new_client_scaled
        )[0]

        return prediction, proba

    if st.button("Prédire avec le réseau de neurones"):

        prediction, proba = predict_client_nn(
            age,
            education,
            default,
            balance,
            housing,
            loan
        )

        st.write("ID client :", id_client)

        st.write(
            "Probabilité de paiement régulier :",
            round(proba, 3)
        )

        st.write(
            "Classe prédite :",
            prediction
        )

        if prediction == 1:

            st.success(
                "Décision : ACCEPTER la carte ✅"
            )

        else:

            st.error(
                "Décision : REFUSER la carte ❌"
            )

        st.info("""
        La décision est basée sur le modèle de réseau de neurones.
        Le seuil utilisé est 0.5.
        """)