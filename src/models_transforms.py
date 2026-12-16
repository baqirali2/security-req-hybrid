"""Six classical models on TF-IDF features."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import Config


def build_models(seed: int) -> dict:
    return {
        "XGBoost": XGBClassifier(n_estimators=200, eval_metric="logloss", random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "NaiveBayes": MultinomialNB(),
        "SVM": SVC(probability=True, random_state=seed),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=seed),
    }


def run_classical(train, val, test, cfg: Config):
    """Fit on train only. Returns validation and test probabilities of SR."""
    tfidf = TfidfVectorizer(max_features=cfg.tfidf_features)
    x_train = tfidf.fit_transform(train["text"])
    x_val, x_test = tfidf.transform(val["text"]), tfidf.transform(test["text"])

    val_probs, test_probs = {}, {}
    for name, model in build_models(cfg.seed).items():
        model.fit(x_train, train["y"])
        val_probs[name] = model.predict_proba(x_val)[:, 1]
        test_probs[name] = model.predict_proba(x_test)[:, 1]
        print(f"[classical] {name} done")
    return val_probs, test_probs
