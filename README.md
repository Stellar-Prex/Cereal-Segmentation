<h1 align="center">Team Analytics Avengers</h1>

# Cereal Segmentation using K-Means Clustering

Unsupervised machine learning project applying K-Means Clustering to segment 74 cereals based on their nutritional profiles (`Calories`, `Protein (g)`, `Fat`, `Sugars`, and `Vitamins and Minerals`).

## Project Structure
- `cereal_data.csv` — Raw nutritional dataset (74 cereals)
- `cereal_clustering.py` — End-to-end preprocessing, optimal `K` evaluation, K-Means clustering, profiling, and visualization script
- `cereal_segmented.csv` — Output dataset with assigned `Cluster` and `Segment` labels
- `plots/` — Generated Elbow/Silhouette, 2D PCA, and nutritional profile heatmap visualizations

## Setup & Usage
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib seaborn
python cereal_clustering.py
```

## Results (`K = 6`)
Using `StandardScaler` + K-Means (`n_init=20`), `K=6` achieves an inertia of `110.94` and a Silhouette Score of `0.3395`, producing six distinct nutritional segments:
1. **Balanced Everyday Classics** (22 cereals)
2. **Sweet & Sugary Cereals** (22 cereals)
3. **Rich, Nutty & High-Calorie** (12 cereals)
4. **High-Protein & Wholesome** (8 cereals)
5. **Vitamin-Fortified Cereals** (6 cereals)
6. **Ultra-Light & Sugar-Free** (4 cereals)
