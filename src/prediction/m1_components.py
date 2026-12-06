import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class ClipToTrainRange(BaseEstimator, TransformerMixin):
    """Same class as Milestone 1 notebook cell 6.2 (needed to load the saved preprocessor)."""
    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(getattr(X, 'columns', [f'x{i}' for i in range(np.shape(X)[1])]), dtype=object)
        X = np.asarray(X, dtype=float)
        self.min_, self.max_ = np.nanmin(X, axis=0), np.nanmax(X, axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.min_, self.max_)
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_, dtype=object)
