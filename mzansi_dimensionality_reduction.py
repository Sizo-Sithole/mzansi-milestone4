# mzansi_dimensionality_reduction.py
# =============================================================================
# Mzansi Unsupervised Learning Pipeline - Phase 4
# Dimensionality Reduction & Manifold Visualisation
# -----------------------------------------------------------------------------
# The MzansiDimensionReducer class compresses high-dimensional feature spaces
# and maps complex geometries for stakeholder visualisation. It:
#   1. Applies PCA and finds the number of components crossing a 95% cumulative
#      explained-variance threshold (via np.cumsum).
#   2. Mathematically verifies eigenvector orthogonality (V^T V approximates
#      the identity matrix, checked with np.allclose against np.eye).
#   3. Projects data to a 2D UMAP manifold preserving local and global
#      structure (UMAP, unlike t-SNE, exposes a transform() method for
#      production inference).
#   4. Emits per-component variance ratios for a Scree plot.
#
# Run:  python mzansi_dimensionality_reduction.py
# =============================================================================

import numpy as np
from sklearn.decomposition import PCA
import umap


class MzansiDimensionReducer:
    """Dimensionality reduction and manifold projection for visualisation.

    Attributes:
        X (ndarray): Scaled feature matrix.
    """

    def __init__(self, X_scaled):
        self.X = X_scaled

    def extract_principal_components(self, variance_threshold=0.95):
        """Fit PCA and find components needed for a variance threshold.

        Args:
            variance_threshold (float): Cumulative variance target (e.g. 0.95).

        Returns:
            tuple: (fitted_pca_model, optimal_n_components).
        """
        # Fit PCA without specifying n_components to obtain all components.
        pca = PCA()
        pca.fit(self.X)

        # Cumulative explained variance ratio.
        cumulative = np.cumsum(pca.explained_variance_ratio_)

        # Exact number of components needed to cross the threshold. argmax on a
        # boolean array returns the first True index; +1 converts to a count.
        optimal_n = int(np.argmax(cumulative >= variance_threshold) + 1)
        return pca, optimal_n

    def verify_orthogonality(self, pca_model):
        """Verify that PCA eigenvectors are mutually orthogonal.

        Computes V^T V for the component matrix V and checks whether the
        result approximates the identity matrix.

        Args:
            pca_model (PCA): A fitted PCA model.

        Returns:
            bool: True if the components are orthonormal.
        """
        # components_ has shape (n_components, n_features); rows are the
        # orthonormal eigenvectors. V @ V^T yields the identity for
        # orthonormal rows.
        V = pca_model.components_
        product = V @ V.T
        identity = np.eye(product.shape[0])
        return bool(np.allclose(product, identity))

    def project_to_manifold(self, n_components=2, n_neighbors=15):
        """Project data to a low-dimensional UMAP manifold.

        Args:
            n_components (int): Output dimensionality (2 for dashboards).
            n_neighbors (int): Local neighbourhood size balancing local vs
                global structure.

        Returns:
            ndarray: The (n_samples, n_components) embedding.
        """
        reducer = umap.UMAP(n_components=n_components,
                            n_neighbors=n_neighbors, random_state=42)
        embedding = reducer.fit_transform(self.X)
        return embedding

    def generate_scree_data(self, pca_model):
        """Return per-component explained variance ratios for a Scree plot.

        Args:
            pca_model (PCA): A fitted PCA model.

        Returns:
            ndarray: The explained_variance_ratio_ array.
        """
        return pca_model.explained_variance_ratio_


def main():
    """End-to-end Phase 4 demonstration and validation."""
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv('mzansi_customers.csv')
    numeric_features = [
        'age', 'income_zar', 'stokvel_contribution_zar', 'mobile_money_txns',
        'avg_txn_value_zar', 'credit_proxy_score', 'account_balance_zar',
        'product_holdings'
    ]
    df[numeric_features] = df[numeric_features].fillna(
        df[numeric_features].median())
    X_scaled = StandardScaler().fit_transform(df[numeric_features])

    reducer = MzansiDimensionReducer(X_scaled)

    pca_model, n_comp = reducer.extract_principal_components(0.95)
    print(f"Components needed for 95% variance: {n_comp}")

    orthogonal = reducer.verify_orthogonality(pca_model)
    print(f"Eigenvectors mutually orthogonal: {orthogonal}")

    scree = reducer.generate_scree_data(pca_model)
    print("Explained variance ratios:",
          [round(float(v), 4) for v in scree])

    # UMAP on a subsample keeps the demonstration fast.
    embedding = reducer_sample = MzansiDimensionReducer(
        X_scaled[:1000]).project_to_manifold(n_components=2)
    print(f"UMAP embedding shape: {embedding.shape}")

    # --- Validation assertions ----------------------------------------------
    assert 1 <= n_comp <= X_scaled.shape[1], "n_components out of range."
    assert orthogonal is True, "Orthogonality check failed."
    assert embedding.shape == (1000, 2), "Unexpected UMAP embedding shape."
    print("All Phase 4 validation checks passed.")


if __name__ == "__main__":
    main()
