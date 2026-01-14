import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

class Helper:
    def show_image(x_i, title):
        plt.imshow(x_i, cmap='gray')
        plt.title(title)
        plt.axis('off')
        plt.show()

    def evaluate_clustering(X_features, labels):
        unique = set(labels)
        if len(unique- {-1}) < 2:
            return {"silhouette": np.nan, "davies_boudlin": np.nan, "calinski_harabasz": np.nan}
        
        mask = labels != -1
        X_use = X_features[mask]
        lab_use = labels[mask]

        return {
            "silhouette": silhouette_score(X_use, lab_use),
            "davies_bouldin": davies_bouldin_score(X_use, lab_use),
            "calinski_harabasz": calinski_harabasz_score(X_use, lab_use)
        }