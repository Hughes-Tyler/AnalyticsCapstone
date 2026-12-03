"""Deployment wrapper for the Week 11 final model (Week 10 base model + S4 group adjustment).

Section 11.4 defined `GroupAdjustedModel` inside the notebook. Pickle stores a class by
reference, not by value, so a model pickled from the notebook would be recorded as
`__main__.GroupAdjustedModel` and would fail to load anywhere except a session that had
already re-run that cell. Keeping the class here gives it a stable import path
(`analytics_capstone.modeling.deploy.GroupAdjustedModel`) so the saved bundle loads in a
fresh Python process, which is what deployment actually needs.
"""

import pickle

import numpy as np

# status_map from Section 4.4, with the display names used from Section 10 onward
CLASS_NAMES = {0: "Operating", 1: "Acquired", 2: "Closed", 3: "IPO"}

# The two classes Section 11.4 adjusts (keys are the encoded status values)
ADJUSTED = {2: "Closed", 1: "Acquired"}


class GroupAdjustedModel:
    """Wraps a fitted classifier and rescales class probabilities by USA / non-US / Unknown group.

    The group is read from the country_USA and country_Unknown columns the model already
    receives, so score_model() works on it unchanged. Identical to Section 11.4's Strategy 4.
    """

    def __init__(self, base_model, factors):
        self.base_model, self.factors, self.classes_ = base_model, factors, base_model.classes_

    def predict_proba(self, X):
        groups = np.select([X["country_USA"] == 1, X["country_Unknown"] == 1], ["USA", "Unknown"], "Non-US")
        p = self.base_model.predict_proba(X).copy()
        for g, fac in self.factors.items():
            for k, a in fac.items():
                p[groups == g, k] *= a
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_bundle(path):
    """Load the deployment bundle and warn if the serving environment has drifted.

    A pickle is only valid against the library versions that wrote it, so the bundle
    carries its own version record and this check reports any mismatch at load time
    rather than letting it surface as a wrong prediction later.
    """
    with open(path, "rb") as f:
        bundle = pickle.load(f)

    import sklearn

    saved = bundle["environment"]
    current = {"python": _python_version(), "scikit-learn": sklearn.__version__,
               "numpy": np.__version__}
    mismatches = {k: (saved[k], v) for k, v in current.items() if saved.get(k) != v}
    if mismatches:
        for k, (was, now) in mismatches.items():
            print(f"WARNING: {k} is {now}, bundle was saved with {was}")
    return bundle


def predict_outcomes(bundle, X, as_labels=True):
    """Score a feature frame with the bundled model.

    X must carry the bundle's feature_cols, in the Section 5.4 feature space
    (binary country / category / flag columns plus the PCA components).
    """
    missing = [c for c in bundle["feature_cols"] if c not in X.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} required feature columns: {missing[:10]}")

    names = bundle.get("class_names", CLASS_NAMES)
    X = X[bundle["feature_cols"]]
    pred = bundle["model"].predict(X)
    return np.array([names[k] for k in pred]) if as_labels else pred


def build_features(bundle, df_engineered):
    """Apply the saved scaler and PCA to engineered rows, returning the model's feature space.

    df_engineered holds the columns as they exist after Section 5.1: the continuous numeric
    columns in bundle['numeric_cols'] plus the binary country / category / flag columns.
    """
    import pandas as pd

    numeric_cols, pc_cols = bundle["numeric_cols"], bundle["pc_cols"]
    scaled = bundle["scaler"].transform(df_engineered[numeric_cols])
    pcs = pd.DataFrame(bundle["pca"].transform(scaled)[:, : len(pc_cols)],
                       columns=pc_cols, index=df_engineered.index)
    kept = [c for c in df_engineered.columns if c not in numeric_cols and c != "status"]
    return pd.concat([df_engineered[kept], pcs], axis=1)[bundle["feature_cols"]]


def _python_version():
    import platform

    return platform.python_version()
