"""
FastAPI backend for the Adaptive Causal Digital Twin
.


Provides REST API endpoints for equipment monitoring, vibration feature

extraction, fault diagnosis, remaining useful life prediction,

health-state forecasting and maintenance optimization.

The digital twin supports recorded sensor replay and synthetic
demonstration data.
"""

from threading import RLock

import joblib
import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import MODELS, RESULTS
from .optimization import MaintenanceOptimizer
from .signals import extract_features


# ==========================================================
#### API INPUT MODELS
# ==========================================================

class SensorInput(BaseModel):

    """Represent a finite, nonnegative vibration RMS observation."""


    rms: float = Field(ge=0, allow_inf_nan=False)


class SignalInput(BaseModel):

    """Represent a sequence of raw vibration samples."""


    samples: list[float]


class MachineInput(BaseModel):

    """Represent machine operating features used for fault diagnosis."""


    air_temperature: float
    process_temperature: float
    rotational_speed: float
    torque: float
    tool_wear: float


class RULInput(BaseModel):

    """Represent a sequence of bearing features for RUL prediction."""

    sequence: list[list[float]]


# ==========================================================
##### DIGITAL TWIN SERVICE
# ==========================================================

class TwinService:
    """

    Manage the digital twin instance and coordinate API operations.


    Maintains the current equipment representation, replay position
    and synchronization of shared state within one process.
    """

    def __init__(self):

        """Initialize the service, synchronization lock and replay cursor."""

        self.lock = RLock()
        self.twin = None
        self.cursor = 0

    def get(self):
        """

        Return the current digital twin.

        Load the initial saved twin when no instance is available.

        Raises:
            HTTPException: If the initial model artifact is unavailable.
        """

        if self.twin is None:

            path = MODELS / 'initial_twin.pkl'

            if not path.exists():
                raise HTTPException(
                    503,

                    'Run python pipeline.py --demo or train first'

                )

    ####        # Load the locally generated digital twin artifact.
            self.twin = joblib.load(path)


        return self.twin

    def status(self):
        """ Return the current equipment health and monitoring status."""

        with self.lock:
            return self.get().status()

    def update(self, rms):
        """

        Update the digital twin using an incoming RMS observation.


        Args:
            rms: Root mean square vibration measurement.


        Returns:
            Updated digital twin monitoring information.
        """

        with self.lock:
            return self.get().update(rms)

    def step(self):
        """

        Process the next observation from the recorded replay dataset.

        Returns:

            A dictionary containing equipment status and a flag

            indicating whether the replay has finished.
        """

        with self.lock:

            self.get()

        ####    # Retrieve recorded RMS measurements.
            values = pd.read_csv(RESULTS / 'replay.csv').rms

            ##### Stop processing when all observations are consumed.
            if self.cursor >= len(values):
                return {'finished': True, **self.status()}

            status = self.update(values.iloc[self.cursor])

            self.cursor += 1

            return {'finished': False, **status}

    def reset(self):

        """Restore the initial digital twin and reset the replay position."""

        with self.lock:

            self.twin = None
            self.cursor = 0

            return self.status()

    def forecast(self):

        """Return predicted future equipment health-state probabilities."""

        with self.lock:
            return self.get().forecast()

    def optimize(self):
        """

        Generate maintenance strategies using the current health belief.


        Returns:
            A dictionary containing the recommended maintenance
            strategy and Pareto-optimal alternatives.

        Notes:
            Optimization uses synthetic maintenance assumptions and
            does not represent validated industrial recommendations.

        """

        with self.lock:

           #### # Take a snapshot of the adaptive HMM health belief.
            belief = self.get().models['Adaptive HMM'].belief.copy()

        #### Run optimization outside the lock to avoid blocking monitoring.
        df, best = MaintenanceOptimizer(belief).optimize()

        return {

            'basis': 'Synthetic scenario, not validated industrial advice',
            'recommendation': best,

            'pareto': df.to_dict('records')
        }


# ==========================================================
#### FASTAPI APPLICATION
# ==========================================================

#### Create the shared service and application instances.
service = TwinService()

app = FastAPI(title='Causal Digital Twin')


# ==========================================================
##### EQUIPMENT MONITORING ENDPOINTS
# ==========================================================

@app.get('/api/status')
def status():
    """Return the current equipment status."""

    return service.status()


@app.post('/api/sensor/update')

def update(data: SensorInput):

    """Update equipment health using a validated RMS observation."""

    return service.update(data.rms)



@app.post('/api/replay/step')

def step():

    """Process the next recorded sensor observation."""

    return service.step()


@app.post('/api/replay/reset')

def reset():

    """Reset the recorded-data replay to its initial state."""

    return service.reset()


@app.get('/api/health/forecast')

def forecast():

    """Return predicted future equipment health-state probabilities."""

    return service.forecast()


# ==========================================================
##### MAINTENANCE OPTIMIZATION
# ==========================================================

@app.post('/api/maintenance/optimize')

def optimize():
    """
    Calculate maintenance recommendations from the current health belief.

    Raises:
        HTTPException: If the optimization input is invalid.
    """

    try:

        return service.optimize()

    except ValueError as exc:

        raise HTTPException(422, str(exc)) from exc


# ==========================================================
##### SIGNAL PROCESSING
# ==========================================================

@app.post('/api/signal/features')

def features(data: SignalInput):
    """

    Extract vibration features from the supplied signal.

    Args:
        data: Input containing raw vibration samples.

    Returns:
        A list of dictionaries containing extracted features.

    Raises:
        HTTPException: If the vibration input is invalid.
    """

    try:


        return extract_features(data.samples).to_dict('records')

    except ValueError as exc:

        raise HTTPException(422, str(exc)) from exc


# ==========================================================
###### FAULT DIAGNOSIS
# ==========================================================

@app.post('/api/diagnosis/predict')

def predict(data: MachineInput):
    """
    Estimate machine failure probabilities using trained classifiers.

    Args:
        data: Machine operating measurements corresponding to the
              classifier's training features.

    Returns:
        A dictionary mapping classifier names to failure probabilities.

    Raises:
        HTTPException: If trained classifier artifacts are unavailable.
    """


    from .diagnosis import FEATURES



    path = MODELS / 'classifiers.pkl'


    if not path.exists():


        raise HTTPException(
            503,

            'Train real dataset models first'
        )

    ###### Preserve the feature order used during model training.
    x = pd.DataFrame(
        [[
            data.air_temperature,
            data.process_temperature,
            data.rotational_speed,
            data.torque,
            data.tool_wear
        ]],
        columns=FEATURES
    )

    ##### Return the predicted probability of the failure class.
    return {
        k: float(m.predict_proba(x)[0, 1])
        for k, m in joblib.load(path).items()
    }


# ==========================================================
#### REMAINING USEFUL LIFE PREDICTION
# ==========================================================

@app.post('/api/prognosis/rul')
def rul(data: RULInput):
    """
    Estimate remaining useful life using trained LSTM and GRU models.

    Args:
        data: A sequence containing 20 observations and five bearing
              features per observation.

    Returns:
        A dictionary containing nonnegative LSTM and GRU
        RUL predictions in seconds.

    Raises:
        HTTPException: If the RUL configuration is unavailable or
                       the input fails shape or finite-value checks.
    """

    import torch

    from .prognosis import RULModel

    path = MODELS / 'rul_config.pkl'

    if not path.exists():

        raise HTTPException(
            503,
            'Train FEMTO models first'
        )

    x = np.asarray(data.sequence, dtype=float)

    ####### Check the expected sequence dimensions and numerical validity.
    if x.shape != (20, 5) or not np.isfinite(x).all():

        raise HTTPException(
            422,
            'Expected finite 20 x 5 FEMTO features'
        )

    ##### Apply the same feature scaling used during training.
    cfg = joblib.load(path)

    x = cfg['scaler'].transform(
        pd.DataFrame(x, columns=cfg['features'])
    )

    out = {}

    ##### Evaluate both recurrent neural network architectures.
    for kind in ['LSTM', 'GRU']:

        model = RULModel(kind)

        model.load_state_dict(
            torch.load(
                MODELS / f'{kind.lower()}.pt',
                map_location='cpu',
                weights_only=True
            )
        )

        model.eval()

###        # Disable gradient calculations during inference.
        with torch.no_grad():

            prediction = model(
                torch.tensor(
                    x[None],
                    dtype=torch.float32
                )
            )

   ####         # Restore the original target scale and prevent negative RUL.
            out[kind] = max(
                0,
                float(prediction.item() * cfg['scale'])
            )

    return out


# ==========================================================
######## EXPERIMENTAL RESULTS
# ==========================================================

@app.get('/api/results/{name}')
def results(name: str):
    """
    Return a selected experimental result stored in a CSV file.

    Args:
        name: Name of an approved experimental result.

    Returns:
        A list of dictionaries containing the requested result records.

    Raises:
        HTTPException: If the result name is unknown or unavailable.
    """

   ### # Restrict requests to known experimental result files.
    allowed = {
        'classification_results',
        'shap_importance',
        'rul_results',
        'causal_effect_results',
        'causal_root_cause_results',
        'counterfactual_results',
        'stochastic_comparison',
        'recommendation'
    }

    if name not in allowed:

        raise HTTPException(404, 'Unknown result')

    path = RESULTS / f'{name}.csv'

    if not path.exists():

        raise HTTPException(404, 'Run training first')

    ##### Convert missing values to None for JSON serialization.
    return (

        pd.read_csv(path)
        .replace({np.nan: None})
        .to_dict('records')

    )