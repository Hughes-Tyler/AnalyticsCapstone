"""Rebuild the modeling dataset and feature space from the raw CSV.

Sections 4.1 through 5.4 built the modeling dataset step by step across dozens of notebook
cells. That is the right shape for explaining the work, but it means the dataset only exists
inside a notebook that has been run from the top. Deployment needs the same transformations
callable as one function, from a cold start, so this module collects them.

Every step here mirrors a numbered notebook section, and the section is named in a comment.
Nothing is re-derived or re-tuned: the constants (the 1990-2016 window, the -1825 day floor,
the $100 funding floor, the 10-round cap, the top 10 countries, the top 30 categories) are
the ones the notebook settled on.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

SEED = 42

# Section 4.4
STATUS_MAP = {"operating": 0, "acquired": 1, "closed": 2, "ipo": 3}
CLASS_NAMES = {0: "Operating", 1: "Acquired", 2: "Closed", 3: "IPO"}
TOP10_COUNTRIES = ["USA", "GBR", "CAN", "IND", "FRA", "CHN", "ISR", "DEU", "ESP", "AUS"]

# Section 4.1
CONFLICTING_NAMES = ["3DIVAZ", "POLYGLOTS, Inc.", "PeopleEasy.com"]

# Section 4.2
COLS_TO_DROP = [
    "permalink", "name", "homepage_url", "funding_total_usd",
    "founded_at", "first_funding_at", "last_funding_at",
    "founded_at_dt", "first_funding_at_dt", "last_funding_at_dt",
    "state_code", "region", "city",
]

# Section 4.3
SKEWED_COLS = ["funding_total_usd_clean", "funding_span_days", "days_to_first_funding"]


def build_modeling_frame(raw_csv, verbose=True):
    """Raw Crunchbase CSV -> the Section 5.1 engineered frame, index preserved.

    The index is the raw file's row number throughout, which is what keeps the Section 5.2
    train/validation/test split reproducible across sessions.
    """
    df = pd.read_csv(raw_csv)
    n_raw = len(df)

    # --- Section 3: derived columns -------------------------------------------------
    df["funding_total_usd_clean"] = pd.to_numeric(
        df["funding_total_usd"].replace("-", np.nan), errors="coerce"
    )
    for col in ["founded_at", "first_funding_at", "last_funding_at"]:
        df[col + "_dt"] = pd.to_datetime(df[col], errors="coerce")
    df["days_to_first_funding"] = (df["first_funding_at_dt"] - df["founded_at_dt"]).dt.days
    df["funding_span_days"] = (df["last_funding_at_dt"] - df["first_funding_at_dt"]).dt.days
    df["founded_year"] = df["founded_at_dt"].dt.year

    # Keep companies founded 1990-2016; earlier rows are legacy organisations
    df = df.loc[df["founded_year"].between(1990, 2016)].copy()

    # --- Section 4.1: impossible dates, duplicates ----------------------------------
    # One company records a last funding date of 2105; it is a typo for 2015
    df.loc[df["last_funding_at_dt"] == pd.Timestamp("2105-05-01"), "last_funding_at_dt"] = pd.Timestamp("2015-05-01")
    df["funding_span_days"] = (df["last_funding_at_dt"] - df["first_funding_at_dt"]).dt.days

    df = df[df["first_funding_at_dt"].notna()].copy()
    df = df[df["days_to_first_funding"] >= -1825].copy()

    # Funding before founding is plausible within five years; flag it and floor at zero
    df["funded_before_founding"] = (df["days_to_first_funding"] < 0).astype(int)
    df.loc[df["days_to_first_funding"] < 0, "days_to_first_funding"] = 0

    # Three companies appear twice with conflicting statuses, so both rows go
    df = df[~df["name"].isin(CONFLICTING_NAMES)].copy()
    df = df.drop_duplicates(subset=["name", "founded_at", "funding_total_usd"], keep="first").copy()

    # --- Section 4.2: missing data and column pruning -------------------------------
    df.loc[df["funding_total_usd_clean"] < 100, "funding_total_usd_clean"] = np.nan
    df["funding_missing"] = df["funding_total_usd_clean"].isna().astype(int)
    df["funding_total_usd_clean"] = df["funding_total_usd_clean"].fillna(
        df["funding_total_usd_clean"].median()
    )
    df["country_code"] = df["country_code"].fillna("Unknown")
    df["category_list"] = df["category_list"].fillna("Unknown")
    df = df.drop(columns=COLS_TO_DROP)

    # --- Section 4.3: skew and caps --------------------------------------------------
    df["log_funding_total_usd"] = np.log1p(df["funding_total_usd_clean"])
    df["log_funding_span_days"] = np.log1p(df["funding_span_days"])
    df["log_days_to_first_funding"] = np.log1p(df["days_to_first_funding"])
    df = df.drop(columns=SKEWED_COLS)
    df["funding_rounds"] = df["funding_rounds"].clip(upper=10)

    # --- Section 4.4: categorical encoding -------------------------------------------
    df["country_group"] = np.where(
        df["country_code"].isin(TOP10_COUNTRIES), df["country_code"],
        np.where(df["country_code"] == "Unknown", "Unknown", "Other"),
    )
    country_dummies = pd.get_dummies(df["country_group"], prefix="country", dtype=int)

    tags = df["category_list"].str.split("|")
    top30 = tags.explode().loc[lambda s: s != "Unknown"].value_counts().head(30).index.tolist()
    kept_tags = tags.apply(lambda l: [t for t in l if t in top30 or t == "Unknown"])
    mlb = MultiLabelBinarizer(classes=top30 + ["Unknown"])
    cat = pd.DataFrame(
        mlb.fit_transform(kept_tags),
        columns=["cat_" + c.replace(" ", "_") for c in mlb.classes_],
        index=df.index,
    )
    cat["cat_other"] = tags.apply(lambda l: int(any(t not in top30 and t != "Unknown" for t in l)))

    if df["status"].isin(STATUS_MAP).all():
        df["status"] = df["status"].map(STATUS_MAP)

    df = pd.concat(
        [df.drop(columns=["country_code", "category_list", "country_group"]), country_dummies, cat],
        axis=1,
    )

    # --- Section 5.1: engineered features --------------------------------------------
    df["log_avg_funding_per_round"] = df["log_funding_total_usd"] - np.log1p(df["funding_rounds"])
    df["log_rounds_per_year"] = np.log1p(df["funding_rounds"]) - np.log1p(
        np.expm1(df["log_funding_span_days"]) / 365.25 + 1
    )

    if verbose:
        print(f"Raw rows: {n_raw:,} -> modeling rows: {len(df):,} ({df.shape[1]} columns)")
        print(f"Missing values: {df.isna().sum().sum()}")
    return df


def make_splits(df, seed=SEED):
    """Section 5.2's stratified 60/20/20 split. Deterministic given the same rows and seed."""
    train_idx, temp_idx = train_test_split(
        df.index, test_size=0.4, stratify=df["status"], random_state=seed
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, stratify=df.loc[temp_idx, "status"], random_state=seed
    )
    return train_idx, val_idx, test_idx


def fit_feature_space(df, train_idx, variance_target=0.95):
    """Section 5.3-5.4: fit the scaler and PCA on training rows only, assemble the feature frame.

    Returns the fitted objects alongside the data, because deployment needs the transformers
    themselves, not just their output.
    """
    numeric_cols = [c for c in df.columns if df[c].nunique() > 2 and c != "status"]

    scaler = StandardScaler().fit(df.loc[train_idx, numeric_cols])
    pca = PCA().fit(scaler.transform(df.loc[train_idx, numeric_cols]))

    n_components_95 = int(np.argmax(np.cumsum(pca.explained_variance_ratio_) >= variance_target) + 1)
    pc_cols = [f"PC{i}" for i in range(1, n_components_95 + 1)]

    all_pcs = pca.transform(scaler.transform(df[numeric_cols]))
    df_pca = pd.DataFrame(all_pcs[:, :n_components_95], columns=pc_cols, index=df.index)

    kept_cols = [c for c in df.columns if c not in numeric_cols and c != "status"]
    df_final = pd.concat([df[kept_cols], df_pca, df["status"]], axis=1)
    feature_cols = [c for c in df_final.columns if c != "status"]

    return {
        "df_final": df_final,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "pc_cols": pc_cols,
        "scaler": scaler,
        "pca": pca,
        "n_components_95": n_components_95,
    }


def rebuild_from_raw(raw_csv, seed=SEED, verbose=True):
    """One call: raw CSV -> feature frame, fitted transformers and the three split indices."""
    df = build_modeling_frame(raw_csv, verbose=verbose)
    train_idx, val_idx, test_idx = make_splits(df, seed=seed)
    space = fit_feature_space(df, train_idx)
    space.update({"df": df, "train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx})
    if verbose:
        print(f"Split: train {len(train_idx):,} / validation {len(val_idx):,} / test {len(test_idx):,}")
        print(f"Feature space: {len(space['feature_cols'])} columns "
              f"({space['n_components_95']} components + "
              f"{len(space['feature_cols']) - space['n_components_95']} binary)")
    return space
