"""
Core functional tests for the Adaptive Causal Digital Twin.

Project: Adaptive Causal Digital Twin
Course: AAI/CPE/EE 551 - Engineering Programming: Python

This module contains automated Pytest test cases that validate the
fundamental functionality of the digital twin implementation.

Testing components
------------------
1. Vibration signal window generation.
2. Sequential sensor observation processing.
3. Statistical and frequency-related feature extraction.
4. Fixed Hidden Markov Model health estimation.
5. Adaptive Hidden Markov Model health estimation.
6. Hidden Semi-Markov Model health estimation.
7. Maintenance intervention outcome calculation.

Execution
---------
Run only the core functional tests:

    python -m pytest tests/test_core.py -v

Run the complete project test suite:

    python -m pytest -v

The tests use deterministic synthetic inputs to evaluate program logic
and numerical consistency. They do not establish real-world predictive
accuracy or empirical maintenance effectiveness.
"""


import numpy as np
import pytest

from digital_twin.signals import (
    generate_windows,
    extract_features
)

from digital_twin.health import (
    FixedHMM,
    AdaptiveHMM,
    HSMM
)

from digital_twin.twin import SensorStream

from digital_twin.optimization import MaintenanceOptimizer


# ==========================================================
##### Signal window generation and sensor iteration
# ==========================================================



def test_windows():
    """
    Validate signal segmentation and sequential sensor processing.

    A signal containing 4096 samples is segmented using the
    configured default window size and stride.

    The test also verifies that SensorStream returns observations
    in their original first-in, first-out order.

    Expected results
    ----------------
    - Exactly three signal windows are generated.
    - Sensor observations are returned in their original order.
    """

    ##### Generate a deterministic numerical signal.
    signal = np.arange(4096)

    ###### Convert the window generator into a list for validation.
    windows = list(
        generate_windows(signal)
    )

    ##### Verify the expected number of overlapping windows.
    assert len(windows) == 3

    ##### Create an example sensor observation sequence.
    observations = [1, 2, 3]

    sensor_stream = SensorStream(observations)

    ##### Verify that the sensor stream preserves observation order.
    assert list(sensor_stream) == [1, 2, 3]


# ==========================================================
###### Signal feature extraction
# ==========================================================



def test_features():

    """
    Validate the dimensions and numerical consistency of features.

    A deterministic sinusoidal signal is passed through the
    existing vibration feature extraction implementation.

    Expected results
    ----------------
    - Three feature observations are generated.
    - Each observation contains eleven features.
    - All extracted feature values are finite.
    """

    #### Generate a reproducible sinusoidal vibration signal.
    
    signal = np.sin(
        np.arange(4096) * 0.1
    )

    #### Execute the project's feature extraction function.
    features = extract_features(signal)

    ###3# Validate the expected number of rows and columns.
    assert features.shape == (3, 11)

   ### # Reject unexpected NaN and infinite feature values.
    assert np.isfinite(
        features.to_numpy()
    ).all()


# ==========================================================
##### Stochastic health model validation
# ==========================================================

@pytest.mark.parametrize(
    "kind",
    [
        FixedHMM,
        AdaptiveHMM,
        HSMM
    ]
)
def test_health(kind):
    
    """
    Validate probability normalization in stochastic health models.

    The same functional test is executed for FixedHMM, AdaptiveHMM
    and HSMM using Pytest parameterization.

    Each model receives a sequence of synthetic observations.
    Its updated health-state belief and future-state forecasts
    are then checked for probability normalization.

    Parameters
    ----------
    kind : type
        Stochastic health model class being tested.

    Expected results
    ----------------
    - Updated health-state probabilities sum to one.
    - Each forecast probability distribution sums to one.

    Notes
    -----
    Probability normalization is a numerical consistency check.
    It does not independently establish forecasting accuracy.
    """

    # ------------------------------------------------------
    #### Construct the initial state transition matrix
    # ------------------------------------------------------

    transition_matrix = np.full(
        (3, 3),
        0.1
    )

    #### Assign a higher probability to remaining in the same
    #### equipment health state.
    np.fill_diagonal(
        transition_matrix,
        0.8
    )

    # ------------------------------------------------------
    #### Define synthetic observation model parameters
    # ------------------------------------------------------

    emission_means = np.array([
        -1,
         0,
         1
    ])

    emission_std = np.ones(3)

    # Initialize the three health states with equal probability.
    initial_probabilities = np.ones(3) / 3

    model_arguments = (
        transition_matrix,
        emission_means,
        emission_std,
        initial_probabilities
    )

    # ------------------------------------------------------
    ###### Configure HSMM duration probabilities when required
    # ------------------------------------------------------

    if kind is HSMM:

        model_kwargs = {
            "durations": np.ones((3, 10)) / 10
        }

    else:

        model_kwargs = {}

    #### Instantiate the selected stochastic health model.
    model = kind(
        *model_arguments,
        **model_kwargs
    )

    # ------------------------------------------------------
    #### Process sequential health observations
    # ------------------------------------------------------

    observations = [-1, 0, 1]

    for observation in observations:
        model.update(observation)

    # ------------------------------------------------------
    ##### Validate current equipment-state probabilities
    # ------------------------------------------------------

    assert np.isclose(
        model.belief.sum(),
        1
    )

    # ------------------------------------------------------
    #### Validate forecast probability distributions
    # ------------------------------------------------------

    forecasts = model.forecast()

    forecast_probability_sums = forecasts.sum(axis=1)

    assert np.allclose(
        forecast_probability_sums,
        1
    )


# ==========================================================
##### Maintenance intervention validation
# ==========================================================

def test_maintenance():
    """
    Validate the simulated effect of a repair intervention.

    The maintenance optimizer is initialized with an equipment
    health belief concentrated entirely in the highest degradation
    state.

    Two maintenance alternatives are evaluated:

    1. No maintenance intervention.
    2. Maximum repair intensity without load reduction or
       lubrication improvement.

    Expected result
    ---------------
    The repair scenario should have a lower expected failure
    probability than the no-maintenance scenario.

    Notes
    -----
    This test validates the behavior of the illustrative
    maintenance outcome equations. It does not establish the
    effectiveness of an actual physical repair.
    """

    #### Assume that the equipment is in the highest degradation
    #### state with probability equal to one.
    maintenance_belief = [0, 0, 1]

    model = MaintenanceOptimizer(
        maintenance_belief
    )

    # ------------------------------------------------------
    ##### Define alternative maintenance decisions
    # ------------------------------------------------------

    maintenance_decisions = [
        [0, 0, 0],  #### No maintenance
        [1, 0, 0]   #### Maximum repair intensity
    ]

    #### Evaluate all expected maintenance outcomes.
    outcomes = model.outcomes(
        maintenance_decisions
    )

    #### Column 3 contains expected failure probability.
    baseline_failure_risk = outcomes[0, 3]

    repaired_failure_risk = outcomes[1, 3]

    #### Confirm that repair reduces simulated failure risk.
    assert repaired_failure_risk < baseline_failure_risk