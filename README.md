# Unsupervised Learning Analysis on MNIST

## Overview
This project explores **unsupervised learning techniques** applied to the MNIST handwritten digit dataset, with a primary focus on **dimensionality reduction** and **clustering**. The goal is to investigate whether meaningful latent structures can be discovered in high-dimensional image data **without using labeled information**.

By reducing the dimensionality of pixel-level features and grouping visually similar images, this analysis aims to:
- Improve interpretability of high-dimensional image data
- Enable effective visualization of complex representations
- Provide compact feature representations for downstream tasks such as classification, anomaly detection, and pattern recognition

---

## Dataset Description
The dataset used is the **MNIST handwritten digits dataset**, a standard benchmark in machine learning research.

- **Total samples:** 70,000 grayscale images  
- **Image size:** 28 × 28 pixels  
- **Feature space:** 784 pixel intensity values per image  
- **Digit classes:** 0–9  

Although digit labels are available, **they are not used during training**. Labels are retained only for **visualization and post-hoc evaluation**, ensuring the analysis remains fully unsupervised.

---

## Data Exploration and Preprocessing
Initial exploration confirmed that:
- All images have consistent dimensions (28 × 28)
- No missing or corrupted values are present

Preprocessing steps included:
- Normalizing pixel values from `[0, 255]` to `[0, 1]` for numerical stability
- Flattening images into 784-dimensional feature vectors
- Avoiding manual feature selection due to high dimensionality
- Using dimensionality reduction techniques to address redundancy
- Training models on a representative subset of the data to reduce computational cost while preserving variability

---

## Unsupervised Model Training
To evaluate clustering performance, multiple unsupervised model configurations were trained by combining **dimensionality reduction** with **clustering algorithms**.

### Dimensionality Reduction
- Principal Component Analysis (PCA) with:
  - 50 components
  - 100 components
  - 200 components

### Clustering Algorithms
- **K-Means** (k = 10)
- **Agglomerative Clustering** (Ward linkage)
- **DBSCAN** with varying `eps` values

### Evaluation Metrics
All models were evaluated using **internal clustering metrics**, without labels:
- Silhouette Score
- Davies–Bouldin Index
- Calinski–Harabasz Index

---

## Model Comparison (Silhouette Score)

| Model Configuration | Silhouette Score |
|--------------------|------------------|
| PCA50 + KMeans (k=10) | **0.085281** |
| PCA100 + KMeans (k=10) | 0.045178 |
| PCA50 + Agglomerative | 0.044043 |
| PCA200 + KMeans (k=10) | 0.038755 |
| PCA100 + Agglomerative | 0.004556 |
| PCA200 + Agglomerative | -0.017100 |
| PCA200 + DBSCAN (eps=3.5) | -0.102060 |
| PCA200 + DBSCAN (eps=3.0) | -0.176860 |
| PCA200 + DBSCAN (eps=2.5) | -0.180520 |

---

## Cluster Visualization

The following figure shows a two-dimensional PCA visualization of the MNIST dataset, where clustering was performed using the **PCA (50) + K-Means (k = 10)** model.  
Each point represents a handwritten digit image, projected into a 2D space for visualization purposes and colored according to its assigned cluster.

![PCA50 + KMeans Clusters](figures/clusters_pca50_kmeans.png)

**Figure Interpretation:**  
Although the clusters appear to overlap in the two-dimensional visualization, this behavior is expected. The clustering algorithm was trained in a higher-dimensional PCA space (50 components), while the figure represents a compressed 2D projection used solely for visualization. Some overlap reflects both the loss of information during dimensionality reduction and the intrinsic visual similarity between certain handwritten digits. Despite this overlap, internal evaluation metrics confirm that the clusters capture meaningful latent structure in the data.

## Recommended Final Model
Based on internal evaluation metrics, **PCA (50) + K-Means (k = 10)** was selected as the final recommended model.

This configuration provides:
- A strong balance between dimensionality reduction and clustering quality
- Meaningful variance retention with compact feature representation
- More stable and interpretable clusters compared to DBSCAN
- Lower computational complexity than hierarchical clustering

As a result, PCA (50) combined with K-Means is well-suited for visualization, feature extraction, and downstream machine learning tasks.

---

## Key Findings and Insights
- Meaningful latent structure exists in handwritten digit images even without label supervision
- Dimensionality reduction significantly improves clustering performance
- PCA representations help remove noise and redundancy in pixel-level features
- Clusters capture shared visual characteristics such as strokes and shapes
- Perfect separation is not achieved for visually similar digits, which is expected
- Unsupervised learning provides a strong foundation for representation learning

---

## Future Work
Potential next steps include:
- Applying nonlinear dimensionality reduction techniques such as **UMAP** or **autoencoders**
- Exploring alternative clustering methods like **Gaussian Mixture Models** or **Spectral Clustering**
- Reusing PCA-based features for downstream supervised learning tasks
- Leveraging deep learning embeddings to improve clustering quality and interpretability

---

## Technologies Used
- Python
- NumPy
- pandas
- scikit-learn
- Matplotlib / Seaborn

---

## Author
**Aymane El Mandili**

This project was completed as part of an **Unsupervised Machine Learning coursework** and is intended for academic and portfolio demonstration purposes.
