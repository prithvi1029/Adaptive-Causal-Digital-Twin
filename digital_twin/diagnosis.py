"""

Fault diagnosis and statistical health analysis module for the Adaptive Causal Digital Twin.

Implements autoregressive residual analysis for bearing health monitoring and supervised machine failure classification using
Random Forest and XGBoost.


Provides model evaluation metrics and SHAP-based feature importance for explaining classification predictions.


Trained models and experimental results are saved for subsequent analysis and dashboard integration.

"""

import numpy as np
import pandas as pd

import joblib


from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score
)

from statsmodels.tsa.ar_model import AutoReg

from .config import MODELS, RESULTS


# ==========================================================
###### MACHINE FAILURE CLASSIFICATION FEATURES
# ==========================================================

##### Operating measurements used as classification model inputs.
###### Preserve feature order for training and API inference.


FEATURES = [

    'Air temperature K',

    'Process temperature K',

    'Rotational speed rpm',

    'Torque Nm',

    'Tool wear min'

]


# ==========================================================
###### AUTOREGRESSIVE HEALTH MONITORING
# ==========================================================

def train_ar(health):
    """

    Train an autoregressive model for bearing health monitoring.


    Uses the first 50 health observations as an assumed reference
    period and estimates subsequent observations using five
    previous measurements.


    Args:
        health (numpy.ndarray): Chronologically ordered bearing
                                health observations.


    Returns:
        None. The trained model and residual analysis are saved
        to local files.


    Raises:
        ValueError: If insufficient health observations are provided.



    Outputs:
        results/ims_ar_features.csv
        models/ar_model.pkl


    Notes:
        Residuals represent differences between measured and predicted
        health observations. Large residuals may indicate deviations
        from the assumed reference behavior.

    """

    ##### Ensure sufficient observations are available for training
    ###### and subsequent residual analysis.

    if len(health) <= 50:

        raise ValueError('Insufficient IMS observations')

    ###### Fit an autoregressive model using the first 50 observations.

    model = AutoReg(

        health[:50],

        lags=5

    ).fit()

    ##### Calculate one-step predictions using the five most recent
    ##### actual health observations.

    pred = np.array([

        model.params[0]

        + model.params[1:] @ health[i - 5:i][::-1]


        for i in range(50, len(health))

    ])

   ##### # Calculate prediction errors.

    residual = health[50:] - pred

    ###### Store actual readings, predictions and residual features.

    pd.DataFrame(

        dict(
            actual=health[50:],
            prediction=pred,
            ar_residual=residual,
            absolute_residual=np.abs(residual)
        )
    ).to_csv(
        RESULTS / 'ims_ar_features.csv',
        index=False

    )

   #### # Save the trained autoregressive model.


    joblib.dump(
        model,
        MODELS / 'ar_model.pkl'
    )


# ==========================================================
###### MACHINE FAILURE CLASSIFICATION
# ==========================================================

def train_classifiers(data):

    """
    Train and evaluate machine failure classification models.

    Uses Random Forest and XGBoost classifiers to estimate machine
    failure from temperature, rotational speed, torque and tool wear.


    Args:
        data (pandas.DataFrame): Predictive maintenance dataset
                                 containing the required input
                                 features and machine failure labels.


    Returns:
        None. Trained models, classification metrics and SHAP
        feature importance are saved to local files.


    Outputs:
        models/classifiers.pkl
        results/classification_results.csv
        results/shap_importance.csv


    Notes:
        Uses a stratified 70:30 training-testing split with a fixed
        random seed. Class weighting addresses imbalanced failure
        and non-failure observations.
    """

    from xgboost import XGBClassifier

    # ======================================================
    ##### DATA PREPROCESSING
    # ======================================================

    ##### Create a copy to avoid modifying the original DataFrame.
    data = data.copy()

    #### Remove characters that are incompatible with XGBoost
    ##### feature names and strip unnecessary whitespace.

    data.columns = (
        data.columns
        .str.replace(
            r'[\[\]<>]',
            '',
            regex=True
        )
        .str.strip()

    )

    ##### Remove observations with missing inputs or target labels.
    data = data.dropna(
        subset=FEATURES + ['Machine failure']
    )

    # ======================================================
    ##### TRAINING AND TESTING DATASETS
    # ======================================================

    ##### Preserve the proportion of failure and non-failure labels
    ##### in both training and testing datasets.

    xtr, xte, ytr, yte = train_test_split(
        data[FEATURES],
        data['Machine failure'],
        test_size=.3,
        stratify=data['Machine failure'],
        random_state=42
    )

    # ======================================================
    ##### CLASSIFICATION MODEL CONFIGURATION
    # ======================================================

    models = {

        ##### Random Forest with balanced class weights.
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ),

        ##### XGBoost with weighting for imbalanced failure labels.
        'XGBoost': XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=.1,

            scale_pos_weight=(
                (ytr == 0).sum()
                / (ytr == 1).sum()
            ),

            random_state=42,
            n_jobs=2,
            eval_metric='logloss'
        )
    }

    ##### Store model evaluation results.
    rows = []

    # ======================================================
    ###### MODEL TRAINING AND EVALUATION
    # ======================================================

    for name, model in models.items():

        ###### Train the classifier using training observations.
        model.fit(xtr, ytr)

        ##### Predict machine failure labels for the test dataset.
        p = model.predict(xte)

        ##### Calculate classification performance metrics.

        rows.append(
            dict(
                Model=name,

                Accuracy=accuracy_score(
                    yte,
                    p
                ),

                F1=f1_score(
                    yte,
                    p,
                    zero_division=0
                ),

                Recall=recall_score(
                    yte,
                    p,
                    zero_division=0
                ),

                Precision=precision_score(
                    yte,
                    p,
                    zero_division=0
                )
            )
        )

    # ======================================================
    ##### SAVE TRAINED MODELS
    # ======================================================

    ###### Store both classifiers in a single serialized dictionary.

    joblib.dump(
        models,
        MODELS / 'classifiers.pkl'

    )

    ###### Export classification performance for model comparison.

    pd.DataFrame(rows).to_csv(
        RESULTS / 'classification_results.csv',
        index=False
    )

    # ======================================================
    ####### EXPLAINABLE AI USING SHAP
    # ======================================================

    import shap

    ######## Calculate SHAP explanations for up to 500 test observations.
    explanation = shap.TreeExplainer(
        models['XGBoost']
    )(xte.iloc[:500])

    ###### Calculate global feature importance using mean absolute
    ###### SHAP values across the selected observations.


    pd.DataFrame(
        dict(
            feature=FEATURES,


            mean_abs_shap=(
                np.abs(explanation.values).mean(axis=0)
            )
        )
    ).to_csv(
        RESULTS / 'shap_importance.csv',
        index=False
    )