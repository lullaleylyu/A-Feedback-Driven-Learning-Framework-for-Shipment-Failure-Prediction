"""Model and preprocessing pipeline construction."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from . import config


def make_linear_preprocessor(numeric_features: list[str], categorical_features: list[str] | None = None) -> ColumnTransformer:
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


def make_tree_preprocessor(numeric_features: list[str], categorical_features: list[str] | None = None) -> ColumnTransformer:
    categorical_features = categorical_features or config.CATEGORICAL_FEATURES
    num_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
    ])
    cat_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
    ])
    return ColumnTransformer([
        ('num', num_pipe, numeric_features),
        ('cat', cat_pipe, categorical_features),
    ], sparse_threshold=0.0)


def make_sgd_pipeline(numeric_features: list[str], max_iter: int = 500, tol: float = 1e-3, seed: int = config.RANDOM_SEED) -> Pipeline:
    """Create a class-balanced logistic SGD pipeline."""
    return Pipeline([
        ('prep', make_linear_preprocessor(numeric_features)),
        ('clf', SGDClassifier(
            loss='log_loss', max_iter=max_iter, tol=tol,
            class_weight='balanced', random_state=seed,
        )),
    ])


def make_hgb_pipeline(numeric_features: list[str], seed: int = config.RANDOM_SEED) -> Pipeline:
    """Create nonlinear gradient-boosting pipeline for interaction-rich signals."""
    return Pipeline([
        ('prep', make_tree_preprocessor(numeric_features)),
        ('clf', HistGradientBoostingClassifier(
            max_iter=220,
            learning_rate=0.055,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=0.02,
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=15,
            random_state=seed,
        )),
    ])


def get_prob(model, X):
    """Return positive-class probability or score."""
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
