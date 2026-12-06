"""
TP Classification (étapes 1 à 9) : Master 2 Génie logiciel, Université Assane Seck de Ziguinchor.
Jeu de données : Breast Cancer Wisconsin (scikit-learn). Classe positive (1) = tumeur maligne.
"""
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="TP Classification", page_icon="🩺", layout="wide")


# ------------------------------------------------------------------ données
@st.cache_data
def charger():
    bc = load_breast_cancer(as_frame=True)
    X = bc.data
    y = 1 - bc.target                       # 1 = maligne (classe positive)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)
    return X, y, X_tr, X_te, y_tr, y_te


@st.cache_resource
def modeles_etape8(_X_tr, _y_tr):
    m = {
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "Logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Arbre (prof. 3)": DecisionTreeClassifier(max_depth=3, random_state=0),
        "Forêt": RandomForestClassifier(n_estimators=200, random_state=0),
    }
    for mod in m.values():
        mod.fit(_X_tr, _y_tr)
    return m


@st.cache_data
def rappels_cv(valeurs_k):
    X, y, X_tr, X_te, y_tr, y_te = charger()
    sortie = {}
    for k in valeurs_k:
        mod = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        sortie[k] = cross_val_score(mod, X_tr, y_tr, cv=5, scoring="recall").mean()
    return sortie


X, y, X_tr, X_te, y_tr, y_te = charger()

ETAPES = [
    "Étape 1 : Charger les données",
    "Étape 2 : Explorer les données",
    "Étape 3 : Séparer entraînement et test",
    "Étape 4 : Base de référence",
    "Étape 5 : Premier k-NN",
    "Étape 6 : Matrice de confusion",
    "Étape 7 : Choisir k",
    "Étape 8 : Comparer quatre modèles",
    "Étape 9 : Changer le seuil",
]

st.sidebar.title("🩺 TP Classification")
etape = st.sidebar.radio("Choisir une étape", ETAPES)
st.sidebar.caption("Classe positive (1) = tumeur **maligne**.\n\n"
                   "UASZ · Master 2 Génie logiciel")

st.title("TP : Algorithmes de classification")
st.caption("Breast Cancer Wisconsin : prédire si une tumeur est bénigne ou maligne.")
st.header(etape)


def reponses(texte):
    with st.expander("📝 Réponses aux questions", expanded=True):
        st.markdown(texte)


# ------------------------------------------------------------------ étape 1
if etape == ETAPES[0]:
    st.code("""from sklearn.datasets import load_breast_cancer
bc = load_breast_cancer(as_frame=True)
X = bc.data
y = 1 - bc.target          # 1 = maligne (classe positive)
print(X.shape)""", language="python")
    c1, c2 = st.columns(2)
    c1.metric("Lignes (tumeurs)", X.shape[0])
    c2.metric("Colonnes (variables)", X.shape[1])
    st.dataframe(X.head())
    reponses("""
1. Il y a **569 tumeurs** (lignes) et **30 variables** (colonnes).
2. C'est une **classification binaire** : la sortie y ne prend que 2 valeurs (0 = bénigne, 1 = maligne).
""")

# ------------------------------------------------------------------ étape 2
elif etape == ETAPES[1]:
    st.code("""print(y.value_counts())
print(y.value_counts(normalize=True))
print(X.isna().sum().sum())
X[["mean radius", "mean area", "mean smoothness"]].describe()""", language="python")
    eff = y.value_counts().sort_index()
    c1, c2, c3 = st.columns(3)
    c1.metric("Bénignes (0)", int(eff[0]), f"{eff[0] / len(y):.1%}", delta_color="off")
    c2.metric("Malignes (1)", int(eff[1]), f"{eff[1] / len(y):.1%}", delta_color="off")
    c3.metric("Valeurs manquantes", int(X.isna().sum().sum()))
    st.bar_chart(pd.Series({"Bénigne (0)": int(eff[0]), "Maligne (1)": int(eff[1])}))
    st.dataframe(X[["mean radius", "mean area", "mean smoothness"]].describe().round(3))
    reponses("""
1. **37,3 %** des tumeurs sont malignes (212 sur 569) et 62,7 % sont bénignes (357). Les classes ne sont **pas parfaitement équilibrées**, mais le déséquilibre reste modéré.
2. **Non**, il y a **0 valeur manquante**.
3. Le maximum de `mean area` est **2501** alors que celui de `mean smoothness` est **0,163**. Le k-NN additionne les écarts de toutes les variables : la variable à grande échelle (`area`) **écrase** les autres. Il faut donc **standardiser**.
""")

# ------------------------------------------------------------------ étape 3
elif etape == ETAPES[2]:
    st.code("""X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)""", language="python")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Entraînement", len(X_tr))
    c2.metric("Test", len(X_te))
    c3.metric("Malignes (entraînement)", int(y_tr.sum()), f"{y_tr.mean():.1%}", delta_color="off")
    c4.metric("Malignes (test)", int(y_te.sum()), f"{y_te.mean():.1%}", delta_color="off")
    st.write(f"`X_tr` : {X_tr.shape} · `X_te` : {X_te.shape} · `y_tr` : {y_tr.shape} · `y_te` : {y_te.shape}")
    reponses("""
`stratify=y` conserve **la même proportion de chaque classe** dans l'entraînement et dans le test (environ 37 % de malignes dans les deux). Sans cela, un découpage aléatoire pourrait déséquilibrer les deux parties, ce qui fausserait les métriques.
""")

# ------------------------------------------------------------------ étape 4
elif etape == ETAPES[3]:
    st.code("""ref = DummyClassifier(strategy="most_frequent")
ref.fit(X_tr, y_tr)
p_ref = ref.predict(X_te)""", language="python")
    ref = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    p_ref = ref.predict(X_te)
    c1, c2 = st.columns(2)
    c1.metric("Exactitude", f"{accuracy_score(y_te, p_ref):.3f}")
    c2.metric("Rappel", f"{recall_score(y_te, p_ref):.3f}")
    reponses("""
1. L'exactitude est de **62,6 %**, mais le modèle **n'est pas utile à un médecin** : il répond toujours « bénigne » et ne détecte **aucune** tumeur maligne.
2. Son rappel vaut **0** car il ne prédit jamais la classe positive : VP = 0, donc rappel = VP / (VP + FN) = 0. Cette base de référence est le **seuil à battre**.
""")

# ------------------------------------------------------------------ étape 5
elif etape == ETAPES[4]:
    st.code("""knn_brut = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(X_tr, y_tr)""",
            language="python")
    k = st.slider("Nombre de voisins k", 1, 25, 5, step=2)
    brut = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)
    std = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(X_tr, y_tr)
    pb, ps = brut.predict(X_te), std.predict(X_te)
    tab = pd.DataFrame({
        "Exactitude": [accuracy_score(y_te, pb), accuracy_score(y_te, ps)],
        "Rappel": [recall_score(y_te, pb), recall_score(y_te, ps)],
    }, index=["Sans standardisation", "Avec standardisation"]).round(3)
    st.dataframe(tab)
    st.caption(f"Résultats pour k = {k}. Pour k = 5 : rappel 0,828 sans et 0,906 avec standardisation.")
    reponses("""
1. La version **avec standardisation** a le meilleur rappel (**0,906 contre 0,828** pour k = 5) et la meilleure exactitude (0,965 contre 0,930). Sans standardisation, `mean area` domine la distance.
2. Standardiser tout `X` avant `train_test_split` calculerait µ et σ **avec les données de test** : c'est une **fuite de données** (data leakage). Avec un pipeline, µ et σ sont appris sur l'entraînement seulement, puis appliqués au test.
""")

# ------------------------------------------------------------------ étape 6
elif etape == ETAPES[5]:
    st.code("""print(confusion_matrix(y_te, p_knn))
print(classification_report(y_te, p_knn, target_names=["bénigne", "maligne"], digits=3))""",
            language="python")
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(X_tr, y_tr)
    p = knn.predict(X_te)
    vn, fp, fn, vp = confusion_matrix(y_te, p).ravel()
    st.markdown("**Matrice de confusion** (lignes = réalité, colonnes = prédiction)")
    st.dataframe(pd.DataFrame([[vn, fp], [fn, vp]], index=["Vraie bénigne", "Vraie maligne"],
                              columns=["Prédit bénigne", "Prédit maligne"]))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("VN", vn); c2.metric("FP", fp); c3.metric("FN (cancers ratés)", fn); c4.metric("VP", vp)
    rapport = pd.DataFrame(classification_report(
        y_te, p, target_names=["bénigne", "maligne"], digits=3, output_dict=True)).T.round(3)
    st.markdown("**Rapport de classification**")
    st.dataframe(rapport)
    reponses("""
1. **6 tumeurs malignes** ont été ratées (FN = 6 sur 64 malignes).
2. Précision = VP / (VP + FP) = 58 / (58 + 0) = **1,000**. Rappel = VP / (VP + FN) = 58 / 64 = **0,906**.
3. Pour un dépistage, la métrique la plus importante est le **rappel** : un faux négatif (cancer raté) est dramatique, alors qu'un faux positif entraîne seulement un examen complémentaire.
""")

# ------------------------------------------------------------------ étape 7
elif etape == ETAPES[6]:
    st.code("""for k in [1, 3, 5, 9, 15, 25]:
    modele = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    scores = cross_val_score(modele, X_tr, y_tr, cv=5, scoring="recall")
    print(k, scores.mean())""", language="python")
    res = rappels_cv((1, 3, 5, 9, 15, 25))
    df = pd.Series(res, name="Rappel moyen (CV 5 plis)").round(4).to_frame()
    df.index.name = "k"
    c1, c2 = st.columns([1, 2])
    c1.dataframe(df)
    c2.line_chart(df)
    reponses("""
1. Le meilleur rappel est obtenu pour **k = 9** (0,9253), à égalité pratique avec **k = 5** (0,9251). Pour k = 15 (0,892) et k = 25 (0,878), le rappel baisse nettement.
2. **k = 1** : le modèle est très sensible aux points aberrants (frontière en dents de scie) : **surapprentissage**. **k = 25** : le vote est trop lissé : **sous-apprentissage**. Il faut un compromis.
3. On choisit k **impair** en classification binaire pour **éviter les égalités** lors du vote.
""")

# ------------------------------------------------------------------ étape 8
elif etape == ETAPES[7]:
    st.code("""modeles = {
    "k-NN (k=5)":      make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "Logistique":      make_pipeline(StandardScaler(), LogisticRegression()),
    "Arbre (prof. 3)": DecisionTreeClassifier(max_depth=3, random_state=0),
    "Forêt":           RandomForestClassifier(n_estimators=200, random_state=0),
}""", language="python")
    modeles = modeles_etape8(X_tr, y_tr)
    lignes = []
    for nom, m in modeles.items():
        p = m.predict(X_te)
        lignes.append([nom, accuracy_score(y_te, p), precision_score(y_te, p),
                       recall_score(y_te, p), f1_score(y_te, p), int(confusion_matrix(y_te, p)[1, 0])])
    st.dataframe(pd.DataFrame(lignes, columns=["Modèle", "Exactitude", "Précision", "Rappel", "F1",
                                               "Cancers ratés"]).set_index("Modèle").round(3))
    reponses("""
1. La **régression logistique** rate le moins de cancers (**4**) et a aussi la meilleure exactitude (0,971) et le meilleur F1 (0,960). L'arbre court est le pire (14 cancers ratés).
2. Un arbre seul est **instable** et peut surapprendre. La forêt entraîne **200 arbres** sur des échantillons bootstrap différents, avec un sous-ensemble aléatoire de variables à chaque nœud, puis **vote** : les erreurs se compensent et la **variance chute** (rappel de 0,781 pour l'arbre à 0,906 pour la forêt). Sur ce jeu quasi linéairement séparable, la logistique, plus simple, fait au moins aussi bien : un modèle plus complexe n'est pas automatiquement meilleur.
""")

# ------------------------------------------------------------------ étape 9
else:
    st.code("""proba = logistique.predict_proba(X_te)[:, 1]
for seuil in [0.5, 0.3, 0.05]:
    p = (proba >= seuil).astype(int)
    print(confusion_matrix(y_te, p))""", language="python")
    logi = modeles_etape8(X_tr, y_tr)["Logistique"]
    proba = logi.predict_proba(X_te)[:, 1]
    seuil = st.slider("Seuil de décision (maligne si probabilité ≥ seuil)", 0.05, 0.95, 0.30, step=0.05)
    p = (proba >= seuil).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_te, p).ravel()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cancers ratés (FN)", fn)
    c2.metric("Fausses alertes (FP)", fp)
    c3.metric("Rappel", f"{recall_score(y_te, p):.3f}")
    c4.metric("Précision", f"{precision_score(y_te, p, zero_division=0):.3f}")
    st.markdown("**Résumé pour les seuils du TP**")
    lignes = []
    for s in [0.5, 0.3, 0.05]:
        ps = (proba >= s).astype(int)
        _vn, _fp, _fn, _vp = confusion_matrix(y_te, ps).ravel()
        lignes.append({"Seuil": s, "FN (cancers ratés)": _fn, "FP (fausses alertes)": _fp,
                       "Rappel": round(recall_score(y_te, ps), 3),
                       "Précision": round(precision_score(y_te, ps, zero_division=0), 3)})
    st.dataframe(pd.DataFrame(lignes).set_index("Seuil"))
    reponses("""
1. Seuil **0,5** : **4** cancers ratés. Seuil **0,3** : **2** cancers ratés, avec la **même** fausse alerte (FP = 1). Le rappel passe de 0,938 à 0,969 sans perdre en précision (0,984).
2. Avec un seuil de **0,05**, on ne rate **aucun** cancer (FN = 0, rappel = 1,000), mais on déclenche **14 fausses alertes** et la précision tombe à 0,821 : seuil bas = plus de rappel, moins de précision.
""")
