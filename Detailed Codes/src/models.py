"""Model and preprocessing pipeline construction."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from . import config


def make_preprocessor(numeric_features: list[str], categorical_features: list[str] | None = None) -> ColumnTransformer:
    categorical_features = categorical_features or config.CATEGORICAL_FEATURES
    num_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler(with_mean=False)),
    ])
    cat_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=50)),
    ])
    return ColumnTransformer([
        ('num', num_pipe, numeric_features),
        ('cat', cat_pipe, categorical_features),
    ], sparse_threshold=0.3)


def make_sgd_pipeline(numeric_features: list[str], max_iter: int = 500, tol: float = 1e-3, seed: int = config.RANDOM_SEED) -> Pipeline:
    """Create a class-balanced logistic SGD pipeline."""
    return Pipeline([
        ('prep', make_preprocessor(numeric_features)),
        ('clf', SGDClassifier(
            loss='log_loss', max_iter=max_iter, tol=tol,
            class_weight='balanced', random_state=seed,
        )),
    ])


def get_prob(model, X):
    """Return positive-class probability or score."""
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
