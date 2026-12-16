"""

Digital twin representation and equipment monitoring module.


Implements a virtual representation of industrial equipment
using stochastic health estimation models.


Integrates equipment information, sensor observations, Bayesian
health-state estimation, severity assessment, uncertainty
measurement and future health forecasting.


Provides a replayable sensor stream and supports equipment
monitoring through fixed HMM, adaptive HMM and HSMM models.

"""


from dataclasses import dataclass

from collections import deque

from copy import deepcopy


import numpy as np


# ==========================================================
##### EQUIPMENT REPRESENTATION
# ==========================================================

@dataclass


class Equipment:
    """

    Represent the identity and data source of virtual equipment.


    Attributes:
        equipment_id (str): Unique equipment identifier.
        source (str): Description of the sensor data source.

    The equipment metadata is associated with a DigitalTwin
    instance through object composition.
    """

    equipment_id: str = 'IMS_Virtual_Equipment_01'

    source: str = 'Recorded NASA IMS replay'


# ==========================================================
##### SENSOR OBSERVATION STREAM
# ==========================================================


class SensorStream:
    """
    Provide sequential access to sensor observations.

    Implements Python's iterator protocol using a double-ended
    queue to process observations in first-in, first-out order.

    Observations are consumed as the iterator advances.
    """


    def __init__(self, observations):
        """
        Initialize the sensor observation stream.

        Args:
            observations: Iterable collection of sensor measurements.
        """

       ### # Store observations in a FIFO queue.
        self.queue = deque(observations)

    def __iter__(self):

        """
        Return the sensor stream iterator.

        Returns:
            SensorStream: Current iterator instance.
        """

        return self

    def __next__(self):

        """
        Retrieve and remove the next available sensor observation.

        Returns:
            The next sensor measurement in chronological order.


        Raises:
            StopIteration: If no observations remain in the queue.

        """

        ##### Stop iteration when all observations are consumed.


        if not self.queue:

            raise StopIteration

        #### Remove and return the oldest queued observation.
        return self.queue.popleft()


# ==========================================================
##### INDUSTRIAL DIGITAL TWIN
# ==========================================================

class DigitalTwin:

    """
    Represent and monitor the probabilistic health of equipment.

    Combines equipment metadata, observation preprocessing and
    three stochastic health models into a single virtual
    equipment representation.

    Maintains the latest sensor reading, processed observation
    count and historical monitoring results.

    Supports health-state estimation, severity monitoring,
    uncertainty assessment, forecasting and cloning.
    """


    def __init__(
        self,
        equipment,
        scaler,
        fixed,
        adaptive,
        hsmm
    ):
        """
        Initialize the digital twin and its monitoring components.

        Args:
            equipment (Equipment): Virtual equipment metadata.
            scaler: Fitted vibration observation standardizer.
            fixed: Fixed Hidden Markov Model.
            adaptive: Adaptive Hidden Markov Model.
            hsmm: Hidden Semi-Markov Model.
        """

        # ==================================================
    ####    # EQUIPMENT AND OBSERVATION PREPROCESSING
        # ==================================================

        self.equipment = equipment

        self.scaler = scaler

        # ==================================================
        ##### STOCHASTIC HEALTH MODELS
        # ==================================================

       ### # Store the health models using a dictionary.
        ##### Each model exposes a common update and forecast interface.

        self.models = {


            'Fixed HMM': fixed,


            'Adaptive HMM': adaptive,


            'HSMM': hsmm

        }

        # ==================================================
       #### # MONITORING STATE INITIALIZATION
        # ==================================================

        ##### Most recent vibration RMS measurement.
        self.latest_rms = None

        #### Number of observations processed by this twin.
        self.count = 0

        ##### Historical health monitoring records.
        self.history = []

    # ======================================================
    ##### DIGITAL TWIN HEALTH UPDATE
    # ======================================================



    def update(self, rms):

        """

        Update the digital twin using a new RMS vibration measurement.

        Validates and standardizes the incoming observation,
        updates all stochastic health models and records the
        resulting equipment status.

        Args:
            rms (float): Root mean square vibration measurement.

        Returns:
            dict: Updated equipment monitoring status.

        Raises:
            ValueError: If the vibration measurement is negative,
                        non-finite or cannot be converted to a float.
            TypeError: If the input does not support float conversion.
        """

        # ==================================================
       #### # SENSOR MEASUREMENT VALIDATION
        # ==================================================

        rms = float(rms)

        if not np.isfinite(rms) or rms < 0:

            raise ValueError(
                'RMS must be finite and nonnegative'
            )

        #### ==================================================
       ###### # OBSERVATION STANDARDIZATION
        #### ==================================================

        #### Apply the same scaling parameters used during
        ##### stochastic health model training.

        z = self.scaler.transform(
            [[rms]]

        )[0, 0]

        ##### Update the latest sensor measurement.

        self.latest_rms = rms

        ##### Increment the processed observation counter.

        self.count += 1

        # ==================================================
        ##### STOCHASTIC HEALTH MODEL UPDATES
        # ==================================================

        ##### Update each model using its common update interface
        ##### and collect the predictive log-likelihood scores.


        scores = {

            name: model.update(z)

            for name, model in self.models.items()
        }

        ##### Retrieve updated equipment health information.
        status = self.status()

        # ==================================================
        ##### HISTORICAL MONITORING RECORD
        # ==================================================

        #### Combine equipment status and model predictive scores.


        self.history.append({

            **status,

            **{

                name + ' log score': score

                for name, score in scores.items()
            }
        })

        return status

    # ======================================================
    ##### EQUIPMENT HEALTH STATUS
    # ======================================================

    def status(self):

        """
        Calculate the current equipment health and alert status.

        Uses the adaptive HMM belief distribution to determine
        the most probable health state, expected vibration
        severity and state uncertainty.

        The HSMM provides the expected remaining state duration.

        Returns:
            dict: Equipment identity, vibration measurement,
                  health-state probabilities, severity, uncertainty,
                  alert level and monitoring information.

        Notes:
            Severity thresholds are illustrative vibration-state
            indicators rather than validated failure-risk thresholds.
        """

        # ==================================================
        ###### HEALTH-STATE PROBABILITY DISTRIBUTION
        # ==================================================

        ##### Use the adaptive HMM as the primary monitoring model.
        p = self.models['Adaptive HMM'].belief

        ##### Calculate expected vibration severity using weights
        ###### assigned to low, medium and high vibration states.
        severity = float(
            p @ [0, .5, 1]
        )

        ###### Define the ordered vibration regimes.


        states = [
            'Low',
            'Medium',
            'High'
        ]

        # ==================================================
        ######## EQUIPMENT STATUS REPRESENTATION
        # ==================================================

        return dict(

            equipment_id=self.equipment.equipment_id,

            source=self.equipment.source,

            rms=self.latest_rms,

            ##### Select the state with the highest probability.
            state=states[np.argmax(p)],

            ####### Convert NumPy probabilities into a Python list.
            probabilities=p.tolist(),

            severity=severity,

            ##### Calculate Shannon entropy to quantify uncertainty.


            uncertainty=float(

                -np.sum(

                    p * np.log(
                        np.maximum(p, 1e-300)
                    )
                )
            ),

           #### # Assign monitoring alerts using severity thresholds.

            alert=(

                'Critical' if severity >= .8

                else 'Warning' if severity >= .5

                else 'Normal'
            ),

            observations=self.count,

            ###### Retrieve the HSMM expected remaining state duration.

            expected_state_duration=(

                self.models['HSMM'].remaining_duration
            )
        )

    # ======================================================
    ####### HUMAN-READABLE DIGITAL TWIN REPRESENTATION
    # ======================================================

    def __str__(self):

        """
        Generate a readable summary of equipment monitoring status.

        Implements Python's string representation special method.

        Returns:
            str: Equipment identity, data source, health state,
                 alert level, severity, latest vibration reading
                 and processed observation count.
        """

        ###### Retrieve the current monitoring state.


        s = self.status()

        ##### Display a placeholder when no measurement is available.


        rms = (

            'n/a' if s['rms'] is None

            else f"{s['rms']:.4f}"
        )

        ###### Construct the human-readable equipment summary.


        return (

            f"{s['equipment_id']} | "

            f"{s['source']} | "

            f"{s['state']} | "

            f"{s['alert']} | "

            f"severity: {s['severity']:.2f} | "

            f"RMS: {rms} | "

            f"observations: {s['observations']}"
        )

    # ======================================================
    ###### FUTURE EQUIPMENT HEALTH FORECASTING
    # ======================================================


    def forecast(self, horizon=30):
        """
        Forecast future equipment health-state probabilities.

        Generates separate health-state forecasts from the
        fixed HMM, adaptive HMM and HSMM.

        Args:
            horizon (int): Number of future observation steps.

        Returns:
            dict: Model names mapped to their forecast
                  health-state probability sequences.

        Notes:
            Forecasts propagate the current probabilistic models
            without incorporating future sensor observations.
        """

        return {

            name: model.forecast(horizon).tolist()

            for name, model in self.models.items()
        }

    # ======================================================
    ###### DIGITAL TWIN CLONING
    # ======================================================

    def clone(self):
        """
        Create an independent deep copy of the digital twin.

        Copies equipment information, stochastic models and
        monitoring history to support independent simulation
        and scenario analysis.

        Returns:
            DigitalTwin: Deep copy of the current equipment twin.
        """

        return deepcopy(self)