"""
model_training.py
-----------------
Beginner-friendly machine learning pipeline for Rural Infrastructure Analysis
(Simdega District, Jharkhand — Reference Year 2009).

Primary Supervised Task:
  Predict whether an inhabited village has a Primary Health Sub-Centre (`Has_PH_Sub_Centre`: 1 or 0)
  using ONLY non-leaky demographic, geographic, and land-use features (no health or amenity targets used as inputs).

Complementary Unsupervised Task:
  K-Means clustering (k=3) on scaled amenity/infrastructure indicators to group villages
  into Low, Moderate, and Higher Infrastructure Access tiers.

All preprocessing (median imputation, standard scaling, one-hot encoding) is inside a
scikit-learn Pipeline/ColumnTransformer fitted only on training data to prevent data leakage.
"""

from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    silhouette_score,
)


def get_project_root() -> Path:
    """Return the root directory of Rural_Infrastructure_Analysis."""
    return Path(__file__).resolve().parent.parent


def engineer_features_for_modeling(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to inhabited villages and add justified, non-leaky demographic and land-use features.
    """
    data = df[df["Is_Inhabited"] == 1].copy()

    # Demographic ratios
    data["Population_Density_per_ha"] = data["Total_Population"] / data["Geographical_Area_ha"]
    data["Avg_Household_Size"] = data["Total_Population"] / data["Total_Households"]
    data["ST_Share_Pct"] = (data["ST_Population"] / data["Total_Population"]) * 100.0
    data["SC_Share_Pct"] = (data["SC_Population"] / data["Total_Population"]) * 100.0
    data["Female_to_Male_Ratio"] = (data["Female_Population"] / data["Male_Population"]) * 1000.0

    # Land-use ratios
    data["Forest_Share_Pct"] = (data["Forest_Area_ha"] / data["Geographical_Area_ha"]) * 100.0
    data["Net_Sown_Share_Pct"] = (data["Net_Area_Sown_ha"] / data["Geographical_Area_ha"]) * 100.0
    data["Irrigation_Rate_Pct"] = np.where(
        data["Net_Area_Sown_ha"] > 0,
        (data["Irrigated_Area_ha"] / data["Net_Area_Sown_ha"]) * 100.0,
        0.0,
    )
    return data


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric and categorical inputs."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def run_supervised_pipeline(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Train and evaluate baseline and ML classifiers for Has_PH_Sub_Centre."""
    numeric_features = [
        "Total_Population",
        "Total_Households",
        "Geographical_Area_ha",
        "Population_Density_per_ha",
        "Avg_Household_Size",
        "ST_Share_Pct",
        "SC_Share_Pct",
        "Female_to_Male_Ratio",
        "Dist_District_HQ_km",
        "Dist_Sub_District_HQ_km",
        "Dist_Nearest_Town_km",
        "Forest_Share_Pct",
        "Net_Sown_Share_Pct",
        "Irrigation_Rate_Pct",
    ]
    categorical_features = ["Sub_District_Name"]
    target_col = "Has_PH_Sub_Centre"

    X = data[numeric_features + categorical_features]
    y = data[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Dummy Baseline (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree (max_depth=4)": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest (200 trees)": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    details = {
        "n_total": len(data),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "positive_rate_pct": float(y.mean() * 100.0),
        "confusion_matrices": {},
        "top_features_rf": None,
    }

    for model_name, estimator in models.items():
        preprocessor = build_preprocessor(numeric_features, categorical_features)
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

        # 5-fold cross-validation on training set only
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1", "roc_auc"],
            n_jobs=1,
        )

        # Fit on full training set and evaluate on held-out test set
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        rows.append(
            {
                "Model": model_name,
                "CV_Accuracy_Mean": round(float(cv_scores["test_accuracy"].mean()), 4),
                "CV_F1_Mean": round(float(cv_scores["test_f1"].mean()), 4),
                "CV_ROC_AUC_Mean": round(float(cv_scores["test_roc_auc"].mean()), 4),
                "Test_Accuracy": round(float(acc), 4),
                "Test_Precision": round(float(prec), 4),
                "Test_Recall": round(float(rec), 4),
                "Test_F1": round(float(f1), 4),
                "Test_ROC_AUC": round(float(auc), 4),
            }
        )
        details["confusion_matrices"][model_name] = confusion_matrix(y_test, y_pred).tolist()

        if model_name == "Random Forest (200 trees)":
            feat_names = pipe.named_steps["preprocessor"].get_feature_names_out()
            importances = pipe.named_steps["model"].feature_importances_
            fi_df = pd.DataFrame({"Feature": feat_names, "Importance": importances}).sort_values(
                "Importance", ascending=False
            )
            details["top_features_rf"] = fi_df.head(10)

    metrics_df = pd.DataFrame(rows)
    return metrics_df, details


def run_clustering_analysis(data: pd.DataFrame) -> dict:
    """Segment the 449 inhabited villages into 3 infrastructure access tiers using K-Means."""
    cluster_cols = [
        "Govt_Primary_School",
        "Govt_Middle_School",
        "Govt_Secondary_School",
        "Has_PH_Sub_Centre",
        "Hand_Pump",
        "Mobile_Phone_Coverage",
        "Public_Bus_Service",
        "All_Weather_Road",
        "PDS_Shop",
        "Power_Domestic",
    ]
    X_cluster = data[cluster_cols].astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
    labels = kmeans.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)

    clustered = data.copy()
    clustered["Cluster_Raw"] = labels
    clustered["Core_Amenity_Count"] = X_cluster.sum(axis=1)

    # Order clusters from Lowest to Highest average Core_Amenity_Count
    order = (
        clustered.groupby("Cluster_Raw")["Core_Amenity_Count"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    tier_map = {
        order[0]: "Tier 1: Low Infrastructure Access",
        order[1]: "Tier 2: Moderate Infrastructure Access",
        order[2]: "Tier 3: Higher Infrastructure Access",
    }
    clustered["Infrastructure_Tier"] = clustered["Cluster_Raw"].map(tier_map)

    summary = (
        clustered.groupby("Infrastructure_Tier")
        .agg(
            Village_Count=("Village_Code", "count"),
            Avg_Population=("Total_Population", "mean"),
            Avg_Core_Amenities=("Core_Amenity_Count", "mean"),
            Pct_Power_Domestic=("Power_Domestic", lambda s: s.mean() * 100),
            Pct_PH_Sub_Centre=("Has_PH_Sub_Centre", lambda s: s.mean() * 100),
            Pct_Mobile=("Mobile_Phone_Coverage", lambda s: s.mean() * 100),
        )
        .round(2)
    )
    return {"silhouette_score": round(float(sil), 4), "summary": summary}


def save_model_outputs(
    metrics_df: pd.DataFrame, details: dict, cluster_info: dict, results_dir: Path | None = None
) -> None:
    """Save evaluation_metrics.csv and model_results.txt to 05_Model_Results/."""
    if results_dir is None:
        results_dir = get_project_root() / "05_Model_Results"
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / "evaluation_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    best_row = metrics_df.sort_values("Test_ROC_AUC", ascending=False).iloc[0]

    lines = [
        "RURAL INFRASTRUCTURE ANALYSIS — MODEL RESULTS SUMMARY",
        "======================================================",
        "Dataset: Simdega District, Jharkhand (DCHB Village Amenities, Reference Year: 2009)",
        f"Inhabited Villages Analyzed: {details['n_total']}",
        f"Train / Test Split: {details['n_train']} training (80%) / {details['n_test']} testing (20%), stratified",
        "",
        "1. SUPERVISED CLASSIFICATION TASK",
        "---------------------------------",
        "Target Variable: Has_PH_Sub_Centre (1 = Primary Health Sub-Centre available in village, 0 = Not available)",
        f"Positive Class Rate: {details['positive_rate_pct']:.2f}% (131 of 449 inhabited villages)",
        "Predictors: Demographic, geographic distance, land-use ratios, and Sub-District (zero target leakage)",
        "",
        "Model Comparison (Test Set & 5-Fold Stratified CV on Train Set):",
        metrics_df.to_string(index=False),
        "",
        f"Best Model by Test ROC-AUC: {best_row['Model']} "
        f"(Test ROC-AUC = {best_row['Test_ROC_AUC']:.4f}, Test Accuracy = {best_row['Test_Accuracy']:.4f}, Test F1 = {best_row['Test_F1']:.4f})",
        "",
        "Confusion Matrices on Held-Out Test Set ([[TN, FP], [FN, TP]]):",
    ]
    for mname, cm in details["confusion_matrices"].items():
        lines.append(f"  - {mname}: {cm}")

    if details["top_features_rf"] is not None:
        lines.append("")
        lines.append("Top 10 Features (Random Forest Feature Importance):")
        for _, r in details["top_features_rf"].iterrows():
            lines.append(f"  - {r['Feature']}: {r['Importance']:.4f}")

    lines.extend(
        [
            "",
            "2. UNSUPERVISED CLUSTERING COMPLEMENT (K-MEANS, k = 3)",
            "------------------------------------------------------",
            f"Silhouette Score (10 core infrastructure indicators): {cluster_info['silhouette_score']:.4f}",
            cluster_info["summary"].to_string(),
            "",
            "Note: Results reflect historical 2009 Census reference conditions and should not be interpreted as present-day infrastructure status.",
        ]
    )

    results_txt_path = results_dir / "model_results.txt"
    results_txt_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    root = get_project_root()
    cleaned_df = pd.read_csv(root / "01_Dataset" / "cleaned_dataset.csv")
    model_df = engineer_features_for_modeling(cleaned_df)
    metrics_df, details = run_supervised_pipeline(model_df)
    cluster_info = run_clustering_analysis(model_df)
    save_model_outputs(metrics_df, details, cluster_info)
    print(metrics_df.to_string(index=False))
    print("\nSaved evaluation_metrics.csv and model_results.txt to 05_Model_Results/.")
