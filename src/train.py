"""Train a RandomForest on the Wine dataset and save model + reference data."""

import os
import joblib
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    wine = load_wine()
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df["target"] = wine.target

    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    print(f"Test accuracy: {acc:.4f}")
    print(classification_report(y_test, model.predict(X_test), target_names=wine.target_names))

    joblib.dump(model, os.path.join(ARTIFACTS_DIR, "model.pkl"))

    # reference data = training set (what the model was built on)
    ref = X_train.copy()
    ref["target"] = y_train.values
    ref["prediction"] = model.predict(X_train)
    ref.to_csv(os.path.join(ARTIFACTS_DIR, "reference.csv"), index=False)

    # test split = held-out clean production baseline
    test_df = X_test.copy()
    test_df["target"] = y_test.values
    test_df["prediction"] = model.predict(X_test)
    test_df.to_csv(os.path.join(ARTIFACTS_DIR, "test_baseline.csv"), index=False)

    print(f"Saved model + reference ({len(ref)} rows) + test baseline ({len(test_df)} rows) to {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    main()
