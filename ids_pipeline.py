# =====================================================================
# Projet de TP : IDS multi-classes (CIC-IDS2017 / CSE-CIC-IDS2018)
# Binôme : Lebsir Mohamed Ali, Laadj Zakaria - Université de Béjaïa
#
# Code complet du projet, SANS fonctions def, dans le style des TP.
# Les "# %%" délimitent des cellules (VS Code, Spyder, Jupyter) ; le fichier
# peut aussi s'exécuter d'un seul coup : python ids_projet_complet.py
#
# CORRECTIONS de cette version :
#  - backend Matplotlib "Agg" forcé TOUT EN HAUT (avant tout autre import) :
#    plus aucun objet Tk, donc plus d'erreurs "main thread is not in main loop"
#  - plt.show() remplacé par plt.close() (les figures sont sauvegardées dans figures/)
#  - les tableaux sont affichés avec print() (en script, une expression seule n'affiche rien)
#
# Installation :
#   pip install pandas numpy scikit-learn imbalanced-learn matplotlib scipy
# Placer les fichiers CSV dans le dossier "data" (à côté de ce fichier).
# =====================================================================

# %% [markdown]
# # Projet de TP : IDS multi-classes sur CIC-IDS2017 (jeu de données déséquilibré)
# **Module :** ML pour la sécurité des réseaux, Master 1 ASR, Université de Béjaïa 2026/2027
# **Binôme :** Lebsir Mohamed Ali, Laadj Zakaria
#
# Placez les fichiers CSV dans le dossier `data` (à côté de ce notebook).
# Le notebook accepte les fichiers **CIC-IDS2017** (noms de colonnes longs, ex. `Destination Port`) et
# **CSE-CIC-IDS2018** (noms abrégés, ex. `Dst Port`, avec une colonne `Timestamp`).

# %% [markdown]
# ## Partie 0 : Configuration et imports

# %%
# IMPORTANT : le backend doit être choisi AVANT tout import de matplotlib.pyplot
import os
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

import glob, time, gc, warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, average_precision_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, matthews_corrcoef, cohen_kappa_score, make_scorer)
from scipy.stats import ttest_rel
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as make_imb_pipeline

warnings.filterwarnings("ignore")
print("Backend Matplotlib :", matplotlib.get_backend())     # doit afficher : agg

# Paramètres
MODE_RAPIDE = False     # True = test rapide (quelques minutes) ; False = exécution complète
DOSSIER = "data/cic2018"
if MODE_RAPIDE:
    N_CAP, N_ARBRES, N_PLIS, SMOTE_CIBLE = 3000, 50, 3, 500
else:
    N_CAP, N_ARBRES, N_PLIS, SMOTE_CIBLE = 20000, 200, 5, 3000
os.makedirs("figures", exist_ok=True)

# %% [markdown]
# ## Partie 1 : Chargement et exploration (TP4, questions 1 à 5)
# Les noms de colonnes contiennent des espaces parasites ; l'encodage `latin1` est nécessaire à cause d'un
# tiret spécial dans les étiquettes des attaques Web.

# %%
fichiers = sorted(glob.glob(DOSSIER + "/*.csv"))
liste = []
for f in fichiers:
    d = pd.read_csv(f, low_memory=False, encoding="latin1")
    d.columns = d.columns.str.strip()
    liste.append(d)
    print(f, d.shape)
traffic = pd.concat(liste, ignore_index=True)
print("Nombre de fichiers :", len(fichiers))

# %%
print(traffic.shape)                 # Q3 : nombre de lignes et de colonnes
print(traffic.head())                # Q2

# %%
traffic.info()                       # Q4 : types des colonnes

# %%
traffic["Label"] = traffic["Label"].str.strip().str.replace("\x96", "-", regex=False)   # tiret spécial -> "-"
print(traffic["Label"].value_counts())            # Q5 : nombre d'observations par classe
traffic["Label"].value_counts().plot(kind="bar", logy=True, figsize=(9,4))
plt.title("Distribution des classes (échelle log)")
plt.tight_layout()
plt.savefig("figures/distribution_classes_brute.png", dpi=150)
plt.close("all")

# %% [markdown]
# **Réponse Q5 :** le dataset est-il équilibré ? Quel est le rapport entre la classe majoritaire et la classe la plus rare ?
#
# ..........................................................................

# %% [markdown]
# ## Partie 2 : Diagnostic et nettoyage (TP4, questions 6 à 13)

# %%
# Regroupement des 3 attaques Web (très rares) en une seule classe
traffic.loc[traffic["Label"].str.startswith("Web Attack"), "Label"] = "Web Attack"

# Compatibilité CSE-CIC-IDS2018 :
# - la colonne Timestamp n'est PAS une variable (et elle sépare les attaques par plage horaire : fuite de données)
# - certains fichiers répètent la ligne d'en-tête au milieu des données
# - "Benign" est écrit avec une casse différente de "BENIGN"
if "Timestamp" in traffic.columns:
    traffic = traffic.drop(columns="Timestamp")
traffic = traffic[traffic["Label"] != "Label"]
traffic.loc[traffic["Label"].str.upper() == "BENIGN", "Label"] = "BENIGN"
colonnes_X = [c for c in traffic.columns if c != "Label"]
traffic[colonnes_X] = traffic[colonnes_X].apply(pd.to_numeric, errors="coerce")   # texte -> NaN
print(traffic["Label"].value_counts())

# %%
# Noms de colonnes selon le jeu de données (CIC-IDS2017 ou CSE-CIC-IDS2018)
if "Destination Port" in traffic.columns:
    col_port, col_octets_s, col_fenetre = "Destination Port", "Flow Bytes/s", "Init_Win_bytes_forward"
else:
    col_port, col_octets_s, col_fenetre = "Dst Port", "Flow Byts/s", "Init Fwd Win Byts"

# Q6-Q7 : valeurs infinies et manquantes (divisions par zéro sur Flow Bytes/s et Flow Packets/s)
colonnes_num = traffic.select_dtypes(include=[np.number]).columns
print("Valeurs infinies :", np.isinf(traffic[colonnes_num]).sum().sum())
print("Valeurs manquantes :", traffic.isna().sum().sum())
print(traffic.isna().sum()[traffic.isna().sum() > 0])

# %%
# Q10 : valeurs incohérentes (on les compte avant de décider quoi en faire)
print("Durées négatives :", (traffic["Flow Duration"] < 0).sum())
print("Ports hors 0-65535 :", ((traffic[col_port] < 0) | (traffic[col_port] > 65535)).sum())
print("Fenêtre TCP initiale = -1 :", (traffic[col_fenetre] == -1).sum())

# %% [markdown]
# **Réponse Q10 :** La fenêtre TCP initiale `= -1` est un code (pas de fenêtre TCP initiale), pas une erreur de mesure :
# on ne le supprime pas sans l'avoir compris. Que décidez-vous pour les durées négatives ?
#
# ..........................................................................

# %%
# Traitement des valeurs infinies et manquantes : suppression des lignes concernées (très peu nombreuses)
n0 = len(traffic)
traffic = traffic.replace([np.inf, -np.inf], np.nan)
traffic = traffic.dropna()
print("Lignes supprimées (inf/NaN) :", n0 - len(traffic), "| lignes restantes :", len(traffic))

# float32 AVANT la recherche de doublons : on compare les flux tels qu'ils seront vus par les modèles
traffic[colonnes_X] = traffic[colonnes_X].astype("float32")

# %%
# Q8-Q9 : doublons (à supprimer AVANT le découpage, sinon un même flux peut être dans train et test)
print("Doublons :", traffic.duplicated().sum())
n1 = len(traffic)
traffic = traffic.drop_duplicates()
print("Lignes supprimées (doublons) :", n1 - len(traffic), "| lignes restantes :", len(traffic))
print(traffic["Label"].value_counts())

# %%
# Colonnes constantes (aucune information) et colonne en double
constantes = [c for c in traffic.columns if traffic[c].nunique() <= 1]
print("Colonnes constantes :", constantes)
traffic = traffic.drop(columns=constantes)

if "Fwd Header Length.1" in traffic.columns:        # identique à "Fwd Header Length"
    print("Colonnes identiques :", traffic["Fwd Header Length"].equals(traffic["Fwd Header Length.1"]))
    traffic = traffic.drop(columns="Fwd Header Length.1")

print(traffic.shape)

# %%
# Q12-Q13 : valeurs aberrantes. Dans un IDS, une valeur extrême est souvent une attaque : on NE les supprime PAS.
q1 = traffic[col_octets_s].quantile(0.25)
q3 = traffic[col_octets_s].quantile(0.75)
iqr = q3 - q1
hors = ((traffic[col_octets_s] < q1 - 1.5 * iqr) | (traffic[col_octets_s] > q3 + 1.5 * iqr))
print("Observations hors bornes (1,5 x IQR) :", hors.sum())
print(traffic.loc[hors, "Label"].value_counts().head(8))

# %% [markdown]
# **Réponse Q16 :** quelles classes sont les plus présentes parmi les valeurs « aberrantes » ? Pourquoi ne faut-il pas les supprimer ?
#
# ..........................................................................

# %% [markdown]
# ## Partie 3 : Découpage stratifié (TP4, questions 17, 21, 22)
# Le découpage vient **avant** la normalisation, la sélection de variables et le rééquilibrage.

# %%
effectifs = traffic["Label"].value_counts()
print(effectifs)
print("Classes avec moins de 100 exemples (scores instables) :", effectifs[effectifs < 100].index.tolist())

le = LabelEncoder()
y = le.fit_transform(traffic["Label"])
X = traffic.drop(columns="Label")
print(dict(zip(le.classes_, range(len(le.classes_)))))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# %%
# Q22 : les proportions de classes doivent être quasi identiques dans train et test (stratify=y)
comparaison = pd.DataFrame({"train": pd.Series(y_train).value_counts(normalize=True),
                            "test": pd.Series(y_test).value_counts(normalize=True)})
comparaison.index = le.classes_[comparaison.index]
print(comparaison.round(5))

# %% [markdown]
# ## Partie 4 : Sélection de variables (sur le jeu d'apprentissage uniquement)
# 1. Suppression d'une variable de chaque paire fortement corrélée (|r| > 0,95).
# 2. Classement par importance avec un Random Forest, conservation des 25 meilleures.
#
# On construit aussi un jeu d'entraînement **plafonné** à `N_CAP` flux par classe pour que les calculs restent
# rapides. Le jeu de test, lui, reste complet et garde la distribution réelle.

# %%
echantillon = X_train.sample(min(len(X_train), 200000), random_state=42)
corr = echantillon.corr().abs()
haut = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
a_supprimer = [c for c in haut.columns if (haut[c] > 0.95).any()]
print(len(a_supprimer), "variables retirées (corrélation > 0,95)")
X_train_f = X_train.drop(columns=a_supprimer)

# jeu d'entraînement plafonné : au plus N_CAP flux par classe
train = X_train_f.copy()
train["y"] = y_train
train_cap = train.sample(frac=1, random_state=42).groupby("y").head(N_CAP)
X_cap = train_cap.drop(columns="y")
y_cap = train_cap["y"].values
print("Jeu d'entraînement plafonné :", X_cap.shape)
print(pd.Series(y_cap).value_counts().rename(index=dict(enumerate(le.classes_))))

# %%
rf_sel = RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
rf_sel.fit(X_cap, y_cap)
importances = pd.Series(rf_sel.feature_importances_, index=X_cap.columns).sort_values(ascending=False)
variables = importances.head(25).index.tolist()
print(variables)

importances.head(20)[::-1].plot(kind="barh", figsize=(7, 6))
plt.title("Importance des variables (Random Forest)")
plt.tight_layout()
plt.savefig("figures/importance_variables.png", dpi=150)
plt.close("all")

X_cap = X_cap[variables]
X_test_f = X_test[variables]

# %% [markdown]
# **Réponse :** quelles variables dominent ? Si `Destination Port` est en tête, c'est un signal d'alerte sur un
# raccourci propre au jeu de données (voir la partie 7).
#
# ..........................................................................

# %% [markdown]
# ## Partie 5 : Comparaison des modèles par validation croisée stratifiée
# Quatre modèles sont comparés avec le **F1 macro** (qui donne le même poids à chaque classe). Comme au TP3,
# k-NN et la régression logistique sont précédés d'un `StandardScaler` : `make_pipeline` garantit que le scaler
# est ajusté sur l'apprentissage de chaque pli uniquement (TP4, question 24). Le SMOTE est lui aussi dans le
# pipeline pour n'être appliqué qu'aux données d'apprentissage de chaque pli.

# %%
# Nettoyage des figures et des objets avant les calculs parallèles
plt.close("all")
gc.collect()

# effectif visé par SMOTE : les classes rares sont complétées jusqu'à SMOTE_CIBLE exemples
cibles = {c: max(n, SMOTE_CIBLE) for c, n in pd.Series(y_cap).value_counts().items()}

modeles = {
    "k-NN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "Régression logistique": make_pipeline(StandardScaler(),
                                           LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest (poids)": RandomForestClassifier(n_estimators=N_ARBRES, class_weight="balanced_subsample",
                                                    n_jobs=-1, random_state=42),
    "Random Forest + SMOTE": make_imb_pipeline(SMOTE(sampling_strategy=cibles, k_neighbors=3, random_state=42),
                                               RandomForestClassifier(n_estimators=N_ARBRES, n_jobs=-1,
                                                                      random_state=42)),
}

# %%
cv = StratifiedKFold(n_splits=N_PLIS, shuffle=True, random_state=42)

# plusieurs métriques de comparaison calculées sur chaque pli
scoring = {"accuracy": "accuracy",
           "balanced_accuracy": "balanced_accuracy",
           "precision_macro": "precision_macro",
           "recall_macro": "recall_macro",
           "f1_macro": "f1_macro",
           "f1_weighted": "f1_weighted",
           "mcc": make_scorer(matthews_corrcoef),
           "kappa": make_scorer(cohen_kappa_score),
           "roc_auc": "roc_auc_ovr"}

resultats = []
scores_par_pli = {}          # on garde les scores de chaque pli pour le test statistique
for nom, modele in modeles.items():
    print("Validation croisée :", nom)
    r = cross_validate(modele, X_cap, y_cap, cv=cv, scoring=scoring)
    scores_par_pli[nom] = r["test_f1_macro"]
    resultats.append({"Modèle": nom,
                      "Accuracy": r["test_accuracy"].mean(),
                      "Accuracy équilibrée": r["test_balanced_accuracy"].mean(),
                      "Précision macro": r["test_precision_macro"].mean(),
                      "Rappel macro": r["test_recall_macro"].mean(),
                      "F1 macro (moy)": r["test_f1_macro"].mean(),
                      "F1 macro (écart-type)": r["test_f1_macro"].std(),
                      "F1 pondéré": r["test_f1_weighted"].mean(),
                      "MCC": r["test_mcc"].mean(),
                      "Kappa": r["test_kappa"].mean(),
                      "ROC-AUC": r["test_roc_auc"].mean(),
                      "Temps d'entraînement (s)": r["fit_time"].mean(),
                      "Temps de prédiction (s)": r["score_time"].mean()})
tableau = pd.DataFrame(resultats).sort_values("F1 macro (moy)", ascending=False, kind="stable").reset_index(drop=True)   # à égalité, le premier de la liste (le plus simple) gagne
print(tableau.round(4).to_string(index=False))
tableau.round(4).to_csv("figures/tableau_validation_croisee.csv", index=False)

# %% [markdown]
# **Réponse :** quel modèle obtient les meilleurs résultats ? Les écarts sont-ils significatifs (regardez
# l'écart-type entre plis) ? L'accuracy suffirait-elle ici (TP3, question 18) ?
#
# ..........................................................................

# %% [markdown]
# ### Comparaison statistique des modèles
# Un écart de score entre deux modèles est-il réel ou dû au hasard du découpage ? On compare les **scores de
# chaque pli** avec un test t apparié (`ttest_rel`) : le meilleur modèle contre chacun des autres. Une valeur
# p inférieure à 0,05 indique un écart significatif. Attention : avec seulement 5 plis, le test a peu de
# puissance ; il complète la lecture des écarts-types sans la remplacer.
#
# *Note sur le z-score :* ce n'est pas une métrique de performance. C'est la **standardisation**
# z = (x - moyenne) / écart-type, que fait `StandardScaler` (TP3 et TP4) pour mettre les variables à la même échelle.

# %%
meilleur_cv = tableau.loc[0, "Modèle"]
for nom in tableau["Modèle"]:
    if nom == meilleur_cv:
        continue
    a, b = scores_par_pli[meilleur_cv], scores_par_pli[nom]
    if np.allclose(a, b):
        print(meilleur_cv, "vs", nom, ": scores identiques sur tous les plis")
    else:
        res = ttest_rel(a, b)
        print(meilleur_cv, "vs", nom, ": différence moyenne =", round((a - b).mean(), 4),
              "| valeur p =", round(res.pvalue, 4))

# %% [markdown]
# ## Partie 6 : Évaluation orientée sécurité du meilleur modèle (une seule fois, sur le test intact)
# k-NN reste dans la comparaison (c'est le modèle du TP3), mais il est exclu du choix final : prédire ~750 000
# flux avec k-NN serait très long, et son temps d'inférence le rend peu adapté à un IDS en temps réel.

# %%
# Comparaison de tous les modèles (sauf k-NN, trop lent) sur le test intact : plusieurs métriques
benin = list(le.classes_).index("BENIGN")
lignes = []
for nom, modele in modeles.items():
    if nom == "k-NN":
        continue
    m = clone(modele).fit(X_cap, y_cap)
    yp = m.predict(X_test_f)
    tn_, fp_, fn_, tp_ = confusion_matrix(y_test != benin, yp != benin).ravel()
    lignes.append({"Modèle": nom,
                   "Accuracy": accuracy_score(y_test, yp),
                   "Accuracy équilibrée": balanced_accuracy_score(y_test, yp),
                   "Précision macro": precision_score(y_test, yp, average="macro", zero_division=0),
                   "Rappel macro": recall_score(y_test, yp, average="macro", zero_division=0),
                   "F1 macro": f1_score(y_test, yp, average="macro"),
                   "MCC": matthews_corrcoef(y_test, yp),
                   "Kappa": cohen_kappa_score(y_test, yp),
                   "Taux de faux positifs": fp_ / (fp_ + tn_),
                   "Taux de faux négatifs": fn_ / (fn_ + tp_)})
print("Comparaison sur le jeu de test intact :")
print(pd.DataFrame(lignes).round(4).to_string(index=False))

candidats = tableau[tableau["Modèle"] != "k-NN"].reset_index(drop=True)
meilleur = candidats.loc[0, "Modèle"]
print("Meilleur modèle retenu :", meilleur)
modele_final = modeles[meilleur]
modele_final.fit(X_cap, y_cap)

y_pred = modele_final.predict(X_test_f)
print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4, zero_division=0))

# %%
# PR-AUC (une classe contre les autres)
proba = modele_final.predict_proba(X_test_f)
pr_auc = {}
for i, nom in enumerate(le.classes_):
    pr_auc[nom] = average_precision_score(y_test == i, proba[:, i])
pr_auc = pd.Series(pr_auc)
print(pr_auc.round(4))
print("PR-AUC macro :", round(pr_auc.mean(), 4))

# %%
# Taux de faux positifs : trafic bénin classé comme attaque
benin = list(le.classes_).index("BENIGN")
tn, fp, fn, tp = confusion_matrix(y_test != benin, y_pred != benin).ravel()
print("Taux de faux positifs :", round(fp / (fp + tn), 6), "(", fp, "fausses alertes )")
print("Taux de détection des attaques :", round(tp / (tp + fn), 6), "(", fn, "attaques manquées )")

# Temps d'inférence moyen par flux
debut = time.time()
modele_final.predict(X_test_f.iloc[:20000])
print("Temps d'inférence :", round((time.time() - debut) / 20000 * 1e6, 2), "microsecondes par flux")

# %%
# ---------------------------------------------------------------
# Comptes détaillés : matrice de confusion en nombres de flux, puis VP, FP, FN, VN
# ---------------------------------------------------------------
# 1) Matrice de confusion multi-classes (lignes = classe réelle, colonnes = classe prédite)
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
print("Matrice de confusion (lignes = réel, colonnes = prédit) :")
print(cm_df)

# 2) VP, FP, FN, VN pour chaque classe (une classe contre toutes les autres)
VP = np.diag(cm)                 # vrais positifs : flux de la classe correctement reconnus
FP = cm.sum(axis=0) - VP         # faux positifs : flux d'une autre classe prédits à tort dans cette classe
FN = cm.sum(axis=1) - VP         # faux négatifs : flux de cette classe prédits dans une autre classe
VN = cm.sum() - (VP + FP + FN)   # vrais négatifs : tous les autres flux correctement écartés

resume = pd.DataFrame({"VP": VP, "FP": FP, "FN": FN, "VN": VN}, index=le.classes_)
resume["Précision"] = VP / np.maximum(VP + FP, 1)    # VP / (VP + FP)
resume["Rappel"] = VP / np.maximum(VP + FN, 1)       # VP / (VP + FN)
resume["Taux FP"] = FP / np.maximum(FP + VN, 1)      # FP / (FP + VN)
print("\nComptes par classe :")
print(resume.round(4))

# 3) Vue globale "attaque contre bénin" (positif = attaque)
vn, fp, fn, vp = confusion_matrix(y_test != benin, y_pred != benin).ravel()
print("\nVue globale attaque / bénin :")
print("Vrais positifs  (attaques détectées)        :", vp)
print("Faux positifs   (fausses alertes)           :", fp)
print("Faux négatifs   (attaques manquées)         :", fn)
print("Vrais négatifs  (trafic bénin bien reconnu) :", vn)
print("Taux de faux positifs :", round(fp / (fp + vn), 6))
print("Taux de détection     :", round(vp / (vp + fn), 6))

# %%
fig, ax = plt.subplots(figsize=(10, 8))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=le.classes_, normalize="true",
                                        xticks_rotation=60, values_format=".2f", ax=ax, colorbar=False)
plt.title("Matrice de confusion normalisée (jeu de test)")
plt.tight_layout()
plt.savefig("figures/matrice_confusion.png", dpi=150)
plt.close("all")

# %% [markdown]
# ## Partie 7 : Analyse critique : un score proche de 100 % doit être expliqué et vérifié

# %%
# 1) Doublons entre apprentissage et test (fuite de données)
h_train = set(pd.util.hash_pandas_object(X_train, index=False))
h_test = pd.util.hash_pandas_object(X_test, index=False)
print("Flux du test identiques à un flux du train :", h_test.isin(h_train).sum())

# %%
# 2) Le score tient-il sans la variable "raccourci" port de destination ?
variables_sans_port = [v for v in variables if v != col_port]
if len(variables_sans_port) < len(variables):
    m2 = clone(modele_final).fit(X_cap[variables_sans_port], y_cap)
    f1_sans_port = f1_score(y_test, m2.predict(X_test[variables_sans_port]), average="macro")
    print("F1 macro sans le port de destination :", round(f1_sans_port, 4))
else:
    print("Le port de destination n'est pas dans les variables retenues.")
print("F1 macro du modèle final :", round(f1_score(y_test, y_pred, average="macro"), 4))

# %%
# 3) Un modèle trivial (arbre de profondeur 3) fait-il presque aussi bien ?
arbre = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_cap, y_cap)
print("F1 macro arbre de profondeur 3 :", round(f1_score(y_test, arbre.predict(X_test_f), average="macro"), 4))

plt.close("all")
gc.collect()
print("\nTerminé. Figures enregistrées dans le dossier 'figures'.")

# %% [markdown]
# **Analyse critique à rédiger dans le rapport :**
#
# 1. **Doublons train/test** : résultat ci-dessus. Que concluez-vous ?
# 2. **Raccourcis** : le score chute-t-il sans `Destination Port` ? Un arbre de profondeur 3 fait-il presque aussi bien ?
# 3. **Faux négatifs / faux positifs** : quelles classes sont confondues dans la matrice ? Quel est le coût opérationnel ?
# 4. **Biais du dataset** : trafic simulé, une attaque par plage horaire, classes ultra-rares (Heartbleed, Infiltration).
# 5. **Généralisation** : que se passerait-il sur le trafic d'un autre réseau ? (limite d'un modèle supervisé face aux
#    attaques inconnues)
#
# **Déploiement (à rédiger) :** capture du trafic (port miroir), extraction des flux (CICFlowMeter), même prétraitement
# qu'à l'entraînement, service de prédiction, alertes vers un SIEM, réglage du seuil pour limiter les faux positifs,
# réentraînement périodique.