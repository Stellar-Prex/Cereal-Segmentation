"""K-Means Clustering for Cereal Nutritional Segmentation.

Implements the complete end-to-end pipeline:
1. Data loading, inspection, and StandardScaler preprocessing
2. Optimal K selection via Elbow Method (WCSS/Inertia) and Silhouette Score
3. K-Means clustering with K=6
4. Cluster profiling and segment naming
5. 2D PCA visualization and nutritional profile heatmaps
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Calories",
    "Protein (g)",
    "Fat",
    "Sugars",
    "Vitamins and Minerals",
]

SEGMENT_NAMES = {
    "high_vitamins": "Vitamin-Fortified Cereals",
    "low_cal_zero_sugar": "Ultra-Light & Sugar-Free",
    "high_sugar": "Sweet & Sugary Cereals",
    "high_fat_cal": "Rich, Nutty & High-Calorie",
    "high_protein": "High-Protein & Wholesome",
    "balanced_everyday": "Balanced Everyday Classics",
}


def load_and_preprocess(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    """Load cereal dataset and standardize nutritional features."""
    df = pd.read_csv(csv_path)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])
    return df, X_scaled, scaler


def evaluate_optimal_k(
    X_scaled: np.ndarray,
    k_range: range,
    output_path: Path,
) -> pd.DataFrame:
    """Compute inertia and silhouette scores for K in k_range and plot them."""
    records = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels) if k > 1 else np.nan
        records.append({"K": k, "Inertia": km.inertia_, "Silhouette": sil})

    metrics_df = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Elbow Method
    axes[0].plot(metrics_df["K"], metrics_df["Inertia"], marker="o", linewidth=2, color="#2563eb")
    axes[0].axvline(6, color="#dc2626", linestyle="--", alpha=0.7, label="Chosen K = 6")
    axes[0].set_title("Elbow Method (WCSS / Inertia vs. K)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    axes[0].set_xticks(list(k_range))
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Silhouette Score
    sil_df = metrics_df.dropna(subset=["Silhouette"])
    axes[1].plot(sil_df["K"], sil_df["Silhouette"], marker="s", linewidth=2, color="#059669")
    axes[1].axvline(6, color="#dc2626", linestyle="--", alpha=0.7, label="Chosen K = 6 (0.3395)")
    axes[1].set_title("Silhouette Score vs. K", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Mean Silhouette Score")
    axes[1].set_xticks(list(sil_df["K"]))
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return metrics_df


def assign_segment_names(profile_means: pd.DataFrame) -> dict[int, str]:
    """Assign descriptive human-readable names to clusters based on centroid means."""
    names: dict[int, str] = {}
    remaining = set(profile_means.index)

    # 1. Vitamin-fortified (Vitamins and Minerals >= 80)
    vit_cluster = profile_means.loc[list(remaining), "Vitamins and Minerals"].idxmax()
    names[vit_cluster] = SEGMENT_NAMES["high_vitamins"]
    remaining.remove(vit_cluster)

    # 2. Ultra-light & sugar-free (lowest Calories)
    light_cluster = profile_means.loc[list(remaining), "Calories"].idxmin()
    names[light_cluster] = SEGMENT_NAMES["low_cal_zero_sugar"]
    remaining.remove(light_cluster)

    # 3. Sweet & sugary (highest Sugars)
    sugar_cluster = profile_means.loc[list(remaining), "Sugars"].idxmax()
    names[sugar_cluster] = SEGMENT_NAMES["high_sugar"]
    remaining.remove(sugar_cluster)

    # 4. Rich, nutty & high-calorie (highest Fat among remaining)
    fat_cluster = profile_means.loc[list(remaining), "Fat"].idxmax()
    names[fat_cluster] = SEGMENT_NAMES["high_fat_cal"]
    remaining.remove(fat_cluster)

    # 5. High-protein & wholesome (highest Protein among remaining)
    prot_cluster = profile_means.loc[list(remaining), "Protein (g)"].idxmax()
    names[prot_cluster] = SEGMENT_NAMES["high_protein"]
    remaining.remove(prot_cluster)

    # 6. Remaining cluster: balanced everyday classics
    for c in remaining:
        names[c] = SEGMENT_NAMES["balanced_everyday"]

    return names


def visualize_clusters(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    kmeans: KMeans,
    output_dir: Path,
) -> np.ndarray:
    """Generate PCA 2D scatter plot and cluster profile heatmap."""
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    var_exp = pca.explained_variance_ratio_ * 100

    df_plot = df.copy()
    df_plot["PC1"] = X_pca[:, 0]
    df_plot["PC2"] = X_pca[:, 1]

    # 1. PCA 2D Cluster Visualization
    fig, ax = plt.subplots(figsize=(11, 7))
    palette = sns.color_palette("Set2", n_colors=kmeans.n_clusters)
    sns.scatterplot(
        data=df_plot,
        x="PC1",
        y="PC2",
        hue="Segment",
        palette=palette,
        s=90,
        alpha=0.88,
        edgecolor="black",
        linewidth=0.6,
        ax=ax,
    )

    ax.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        marker="X",
        s=240,
        c="black",
        edgecolor="white",
        linewidth=1.5,
        label="Cluster Centroids",
        zorder=5,
    )

    ax.set_title(
        f"Cereal Segments in 2D PCA Space (Total Variance Explained: {var_exp.sum():.1f}%)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel(f"Principal Component 1 ({var_exp[0]:.1f}% variance)")
    ax.set_ylabel(f"Principal Component 2 ({var_exp[1]:.1f}% variance)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Cereal Segment", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(output_dir / "pca_clusters.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Cluster Nutritional Profile Heatmap (standardized z-scores with raw mean annotations)
    segment_means = df.groupby("Segment")[FEATURES].mean()
    overall_means = df[FEATURES].mean()
    overall_stds = df[FEATURES].std(ddof=0)
    z_scores = (segment_means - overall_means) / overall_stds

    annot_labels = segment_means.round(1).astype(str)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(
        z_scores,
        annot=annot_labels,
        fmt="",
        cmap="RdYlGn_r",
        center=0,
        linewidths=0.8,
        cbar_kws={"label": "Z-Score (Relative to Dataset Mean)"},
        ax=ax,
    )
    ax.set_title(
        "Cluster Nutritional Profiles (Cell Values = Cluster Mean, Color = Z-Score)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Nutritional Feature")
    ax.set_ylabel("Cereal Segment")
    plt.tight_layout()
    plt.savefig(output_dir / "cluster_profiles_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return var_exp


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / "cereal_data.csv"
    plots_dir = base_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    # 1. Data Preprocessing
    df, X_scaled, _ = load_and_preprocess(csv_path)
    print(f"Loaded {len(df)} cereals with {len(FEATURES)} nutritional features.")
    neg_sugars = df[df["Sugars"] < 0]["Cereal Name"].tolist()
    if neg_sugars:
        print(f"Note: Raw dataset contains sentinel Sugars < 0 for: {neg_sugars}")

    # 2. Determining Optimal K
    metrics_df = evaluate_optimal_k(X_scaled, range(1, 11), plots_dir / "optimal_k.png")
    print("\n--- Optimal K Evaluation (K=1..10) ---")
    print(metrics_df.to_string(index=False))

    # 3. K-Means Implementation (K=6)
    optimal_k = 6
    kmeans = KMeans(n_clusters=optimal_k, n_init=20, random_state=42)
    df["Cluster"] = kmeans.fit_predict(X_scaled)
    final_sil = silhouette_score(X_scaled, df["Cluster"])
    print(f"\nFitted K-Means with K={optimal_k}: Inertia={kmeans.inertia_:.2f}, Silhouette={final_sil:.4f}")

    # 4. Cluster Profiling
    profile_means = df.groupby("Cluster")[FEATURES].mean().round(2)
    cluster_counts = df["Cluster"].value_counts().sort_index()
    segment_map = assign_segment_names(profile_means)
    df["Segment"] = df["Cluster"].map(segment_map)

    profile_summary = profile_means.copy()
    profile_summary.insert(0, "Count", cluster_counts)
    profile_summary.insert(0, "Segment", [segment_map[c] for c in profile_summary.index])
    print("\n--- Cluster Nutritional Profiles ---")
    print(profile_summary.to_string())

    print("\n--- Cereals per Segment ---")
    for cluster_id in sorted(segment_map):
        names = df[df["Cluster"] == cluster_id]["Cereal Name"].tolist()
        print(f"\n[{cluster_id}] {segment_map[cluster_id]} ({len(names)} cereals):")
        print("  " + ", ".join(names))

    # Save segmented dataset
    output_csv = base_dir / "cereal_segmented.csv"
    df.to_csv(output_csv, index=False)
    print(f"\nSaved segmented dataset to: {output_csv}")

    # 5. Visualization
    var_exp = visualize_clusters(df, X_scaled, kmeans, plots_dir)
    print(f"PCA explained variance: PC1={var_exp[0]:.2f}%, PC2={var_exp[1]:.2f}% (Total={var_exp.sum():.2f}%)")
    print(f"Saved plots to: {plots_dir}")


if __name__ == "__main__":
    main()
