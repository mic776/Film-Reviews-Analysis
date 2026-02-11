import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib

def main() -> None:
    df = pd.read_csv("dataset.csv")
    if "review" not in df.columns or "sentiment" not in df.columns:
        raise ValueError("dataset.csv must have columns: review, sentiment")

    X = df["review"].astype(str)
    y = df["sentiment"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=2,
                    stop_words="english",
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    model.fit(X_train, y_train)
    joblib.dump(model, "model.pkl")

    preds = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    all_preds = model.predict(X)
    print("Sample predictions:")
    sample = df.copy()
    sample["predicted"] = all_preds
    print(sample[["review", "sentiment", "predicted"]].head(5).to_string(index=False))

    vectorizer = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = clf.coef_[0]

    top_pos_idx = coefs.argsort()[-10:][::-1]
    top_neg_idx = coefs.argsort()[:10]

    print("Top positive words:")
    print(", ".join(feature_names[i] for i in top_pos_idx))
    print("Top negative words:")
    print(", ".join(feature_names[i] for i in top_neg_idx))


if __name__ == "__main__":
    main()
