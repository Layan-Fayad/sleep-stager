"""The models we compare: what they look at, and the classifier on top."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def linear():
    # Balanced weights stop the model from ignoring rare stages such as N1.
    return make_pipeline(
        StandardScaler(),
        RidgeClassifierCV(alphas=np.logspace(-2, 5, 8), class_weight="balanced"),
    )


def forest():
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample",
        n_jobs=-1, random_state=0,
    )


# name -> (features, classifier). The forest is there so that band power gets a
# fair chance: five features are not much for a linear model.
MODELS = {
    "Band power, linear": ("bandpower", linear),
    "Band power, random forest": ("bandpower", forest),
    "Band power + amplitude, random forest": ("bandpower+amplitude", forest),
    "Random convolutions, linear": ("randomconv", linear),
}
