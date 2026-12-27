"""Show how repeated patients inflate the scores of heart disease models."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CATEGORIES = ["cp", "restecg", "slope", "thal"]
models = {
    "Logistic regression": LogisticRegression(max_iter=1000), "Naive Bayes": GaussianNB(),
    "Support vector machine": SVC(), "Nearest neighbour": KNeighborsClassifier(1),
    "Decision tree": DecisionTreeClassifier(random_state=42),
    "Random forest": RandomForestClassifier(200, random_state=42, n_jobs=-1),
}
full = pd.read_csv("heart.csv")
unique = full.drop_duplicates()


def scores(df):
    x, y = df.drop(columns="target"), df["target"]
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    result = {}
    for name, model in models.items():
        prepare = make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES), remainder=StandardScaler())
        result[name] = 100 * cross_val_score(make_pipeline(prepare, model), x, y, cv=folds).mean()
    return result


if __name__ == "__main__":
    print(f"{len(full)} rows, {len(unique)} different patients")
    table = pd.DataFrame({"With repeats": scores(full), "Each patient once": scores(unique)})
    table = table.sort_values("With repeats")
    print(table.round(1).to_string())

    fig, ax = plt.subplots(figsize=(8, 4.2))
    rows = np.arange(len(table))
    ax.hlines(rows, table["Each patient once"], table["With repeats"], color="#cbd5e1", linewidth=3)
    ax.scatter(table["With repeats"], rows, color="#dc6b2f", s=70, label="With repeated patients", zorder=3)
    ax.scatter(table["Each patient once"], rows, color="#0e7490", s=70, label="Each patient counted once", zorder=3)
    ax.set(yticks=rows, yticklabels=table.index, xlabel="Accuracy in cross-validation (%)", xlim=(65, 102))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("inflated-scores.png", dpi=150)
