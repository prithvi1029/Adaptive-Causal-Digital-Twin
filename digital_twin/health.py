"""

Stochastic health estimation module for the Adaptive Causal Digital Twin.


Implements probabilistic equipment health monitoring using:


    - Fixed Hidden Markov Model (HMM).

    - Adaptive Hidden Markov Model.

    - Hidden Semi-Markov Model (HSMM).
    - Gaussian Mixture Model initialization.
    - Bayesian health-state estimation.
    - Future health-state probability forecasting.


The three hidden states represent low, medium and high vibration
regimes, ordered according to their estimated emission means.

"""

from abc import ABC, abstractmethod

import numpy as np


from scipy.stats import norm

from scipy.special import logsumexp


from sklearn.preprocessing import StandardScaler

from sklearn.mixture import GaussianMixture


# ==========================================================
##### NUMERICALLY STABLE PROBABILITY NORMALIZATION
# ==========================================================


def normalize_log(logp):
    """

    Normalize probabilities represented in logarithmic form.

    Uses the log-sum-exp operation to improve numerical stability
    when working with small probability values.

    Args:
        logp (numpy.ndarray): Unnormalized log probabilities.

    Returns:
        tuple:
            Normalized probabilities.
            Log normalization constant.
    """


    score = logsumexp(logp)


    return np.exp(logp - score), float(score)


# ==========================================================
##### ABSTRACT HEALTH MODEL
# ==========================================================



class HealthModel(ABC):
    """
    Abstract base class for stochastic equipment health models.

    Defines the common interface for updating health beliefs
    and forecasting future health-state probabilities.

    Concrete subclasses implement their respective probabilistic
    health estimation methods.

    """

    @abstractmethod

    def update(self, z):
        """
        Update the health-state belief using a new observation.

        Args:
            z: Standardized vibration observation.
        """

        ...


    @abstractmethod

    def forecast(self, horizon=30):
        """
        Forecast future health-state probabilities.

        Args:
            horizon (int): Number of future observation steps.
        """

        ...


# ==========================================================
##### FIXED HIDDEN MARKOV MODEL
# ==========================================================


class FixedHMM(HealthModel):
    """

    Hidden Markov Model with fixed transition probabilities.

    Uses Gaussian observation likelihoods and Bayesian filtering
    to estimate hidden equipment health states.

    The transition matrix remains unchanged during monitoring.

        """

    def __init__(self, transition, means, std, belief):
        """

            Initialize the fixed Hidden Markov Model.

        Args:
            transition: State transition probability matrix.
            means: Gaussian emission means for each state.
            std: Gaussian emission standard deviations.
            belief: Initial health-state probability distribution.

        """


        self.transition = np.array(

            transition,

            dtype=float

        )

        self.means = np.array(means)

       #### # Apply a numerical lower bound to standard deviations.

        self.std = np.maximum(std, 1e-10)


        self.belief = np.array(

            belief,

            dtype=float

        )

    def update(self, z):
        """

         Update health-state probabilities using Bayesian filtering.


        Performs a state-transition prediction followed by an

        observation likelihood update and probability normalization.

        Args:
            z: Standardized vibration observation.


        Returns:
            float: Predictive log-likelihood score.
        """

        ##### Predict the hidden state and incorporate the Gaussian
        ##### likelihood of the current vibration measurement.


        self.belief, score = normalize_log(


            np.log(

                np.maximum(

                    self.belief @ self.transition,

                    1e-300

                )

            )

            + norm.logpdf(
                z,
                self.means,
                self.std
            )
        )

        return score


    def forecast(self, horizon=30):

        """
        Forecast future health-state probabilities.

        Repeatedly applies the fixed transition matrix without
        incorporating future sensor measurements.


        Args:

            horizon (int): Number of forecast steps.

        Returns:
            numpy.ndarray: Forecast health-state probabilities.


            """

        ###### Copy the belief to preserve the current model state.

        p = self.belief.copy()


        rows = []


        for _ in range(horizon):

        ####    # Propagate the state probability distribution.

            p = p @ self.transition

            rows.append(p.copy())



        return np.array(rows)


# ==========================================================
###### ADAPTIVE HIDDEN MARKOV MODEL
# ==========================================================

class AdaptiveHMM(FixedHMM):
    """

    Hidden Markov Model with online transition adaptation.



    Extends the fixed HMM by updating the transition probability

    matrix as new sensor observations become available.



     A forgetting factor reduces the influence of older transition
    observations.
    """



    def __init__(self, *args, forgetting=.995, prior=100):
        """
        Initialize the adaptive Hidden Markov Model.

        Args:
            *args: Initialization parameters inherited from FixedHMM.
            forgetting (float): Weight retained from previous
                                transition counts.
            prior (float): Strength of the initial transition matrix.
        """

    ###    # Initialize inherited HMM attributes.
        super().__init__(*args)


        self.forgetting = forgetting

       #### # Convert the initial transition probabilities into
      ####  # weighted transition counts with numerical smoothing.

        self.counts = prior * self.transition + 1e-6

    def update(self, z):

        """
        Update health beliefs and adapt transition probabilities.

        Calculates the joint probability of previous and current
        hidden states, then uses expected transitions to update
        the model's transition matrix.

        Args:
            z: Standardized vibration observation.

        Returns:
            float: Predictive log-likelihood score.
        """

        ##### Calculate joint log probabilities for transitions
        ##### between previous and current hidden states.


        log_joint = (


            np.log(

                np.maximum(

                    self.belief[:, None],

                    1e-300

                )

            )


            + np.log(

                np.maximum(

                    self.transition,

                    1e-300

                )

            )


            + norm.logpdf(

                z,

                self.means,

                self.std

            )[None, :]

        )

       #### # Normalize the expected joint transition probabilities.

        joint, score = normalize_log(log_joint)

        ##### Calculate the posterior probability of each current state.


        self.belief = joint.sum(axis=0)

        ##### Apply exponential forgetting to previous transition counts.

        self.counts = (


            self.forgetting * self.counts

            + joint
        )

        ##### Normalize each row into transition probabilities.


        self.transition = (

            self.counts

            / self.counts.sum(
                axis=1,
                keepdims=True
            )
        )

        return score


# ==========================================================
##### HIDDEN SEMI-MARKOV MODEL
# ==========================================================

class HSMM(FixedHMM):
    """

    Duration-aware Hidden Semi-Markov Model.



    Extends the fixed HMM by explicitly representing the remaining

    duration of each hidden equipment health state.


    Maintains a joint probability distribution over the hidden

    state and its remaining duration.
    """


    def __init__(self, *args, durations):
        """

        Initialize the duration-aware stochastic health model.

        Args:
            *args: Initialization parameters inherited from FixedHMM.
            durations: Probability distribution of state durations
                       for each hidden health state.
        """

    ####    # Initialize the inherited HMM components.
        super().__init__(*args)

        self.durations = np.asarray(durations)

        ###### Construct the joint probability of state and duration.

        self.joint = (

            self.belief[:, None]

            * self.durations
        )

        ##### Remove self-transitions because state persistence is
        ##### represented explicitly by the duration distribution.


        np.fill_diagonal(
            self.transition,
            0

        )

        ##### Apply smoothing to off-diagonal transition probabilities.

        self.transition += (

            1e-8

            * (1 - np.eye(len(self.belief)))
        )

        ##### Normalize the embedded transition matrix.

        self.transition /= self.transition.sum(
            axis=1,
            keepdims=True
        )

    def advance(self, p):

        """
        Advance the joint state-duration distribution by one step.

        Existing states continue according to their remaining
        duration. States whose durations expire transition to
        another state with a newly assigned duration.

        Args:
            p (numpy.ndarray): Current joint probability distribution.

        Returns:
            numpy.ndarray: Predicted state-duration distribution.
        """

        q = np.zeros_like(p)

        ##### Reduce the remaining duration of continuing states.

        q[:, :-1] = p[:, 1:]

        #### Transfer probability from expired states into new states
        #### and assign their duration distributions.

        q += (


            (p[:, 0] @ self.transition)[:, None]



            * self.durations

        )


        return q


    def update(self, z):


        """
        Update the duration-aware health-state distribution.

        Advances the state-duration model and incorporates the
        likelihood of the latest vibration observation.


        Args:
            z: Standardized vibration observation.

        Returns:
            float: Predictive log-likelihood score.
        """

#####        # Update the joint state-duration distribution.

        self.joint, score = normalize_log(

            np.log(
                np.maximum(
                    self.advance(self.joint),
                    1e-300
                )
            )

            + norm.logpdf(
                z,
                self.means,
                self.std
            )[:, None]
        )

      ####  # Marginalize over duration to obtain health-state beliefs.
        self.belief = self.joint.sum(axis=1)

        return score

    def forecast(self, horizon=30):

        """
        Forecast future duration-aware health-state probabilities.

        Propagates the current joint state-duration distribution
        without incorporating future sensor measurements.

        Args:
            horizon (int): Number of future observation steps.

        Returns:
            numpy.ndarray: Forecast health-state probabilities.
        """

        #### Preserve the current model state during forecasting.

        p = self.joint.copy()

        rows = []


        for _ in range(horizon):



            p = self.advance(p)

#####            # Sum over possible durations for each hidden state.

            rows.append(

                p.sum(axis=1)

            )

        return np.array(rows)

    @property
    def remaining_duration(self):

        """
        Calculate the expected remaining duration of the current state.

        Returns:
            float: Expected remaining duration measured in
                   observation steps.
        """

        return float(


            np.sum(

                self.joint

                * np.arange(
                    1,
                    self.joint.shape[1] + 1
                )
            )
        )


# ==========================================================
###### STOCHASTIC HEALTH MODEL TRAINING
# ==========================================================



def fit_health(health):
    """
    Train stochastic health models using chronological bearing data.

    Standardizes vibration health observations, initializes a
    Gaussian Mixture Model and trains a Gaussian Hidden Markov
    Model to identify three vibration regimes.

    Constructs fixed, adaptive and duration-aware health models
    initialized at the end of the training period.

    Args:
        health (numpy.ndarray): Chronologically ordered bearing
                                vibration health observations.

    Returns:
        tuple:
            scaler: Fitted observation standardization model.
            fixed: Fixed Hidden Markov Model.
            adaptive: Adaptive Hidden Markov Model.
            hsmm: Hidden Semi-Markov Model.
            n: Number of training observations.
            gmm: Fitted Gaussian Mixture Model.
            hmm: Fitted Gaussian Hidden Markov Model.

    Notes:
        Uses the first 70 percent of observations for training.
        Hidden states are ordered by their Gaussian emission means.
        HSMM duration distributions are estimated from inferred
        training-state runs.
    """

    from hmmlearn.hmm import GaussianHMM

    # ======================================================
#####    # HEALTH OBSERVATION PREPROCESSING
    # ======================================================
#
 ###   # Convert observations into a two-dimensional column array.
    health = np.asarray(health).reshape(-1, 1)

    #### Use a chronological 70 percent training partition.
    n = int(.7 * len(health))

    #### Fit scaling parameters using training observations only.
    scaler = StandardScaler().fit(
        health[:n]
    )

    # Standardize the complete observation sequence.
    z = scaler.transform(health).ravel()

    # ======================================================
    ##### GAUSSIAN MIXTURE MODEL INITIALIZATION
    # ======================================================

    ##### Identify three Gaussian vibration regimes.

    gmm = GaussianMixture(



        n_components=3,

        covariance_type='diag',

        reg_covar=1e-5,

        random_state=42


    ).fit(z[:n, None])

    # ======================================================
 ####   # GAUSSIAN HIDDEN MARKOV MODEL TRAINING
#    # ======================================================


    hmm = GaussianHMM(



        n_components=3,

        covariance_type='diag',

        n_iter=200,

        min_covar=1e-4,

        random_state=42,

        init_params='st'


    )


    # Initialize Gaussian emissions from the fitted mixture model.

    hmm.means_ = gmm.means_.copy()


    hmm.covars_ = gmm.covariances_.copy()

####    # Estimate HMM parameters using training observations.

    hmm.fit(z[:n, None])

    # ======================================================
    #### ORDER HEALTH STATES BY VIBRATION INTENSITY
    # ======================================================

    #### Arrange hidden states from low to high emission means.


    order = np.argsort(
        hmm.means_.ravel()
    )

    ##### Reorder transition and emission parameters consistently.


    a = hmm.transmat_[np.ix_(order, order)]

    means = hmm.means_.ravel()[order]


    std = np.sqrt(
        hmm.covars_.ravel()[order]
    )


    start = hmm.startprob_[order]

    # ======================================================
    ##### FIXED HMM BAYESIAN FILTERING
    # ======================================================



    fixed = FixedHMM(

        a,

        means,

        std,

        start
    )

   ## # Incorporate the first observation without advancing
    ##### the initial state transition.


    fixed.belief, _ = normalize_log(


        np.log(
            np.maximum(
                start,
                1e-300
            )

        )


        + norm.logpdf(
            z[0],

            means,
            std
        )
    )

    #### Record the most probable initial hidden state.

    states = [
        np.argmax(fixed.belief)
    ]

   ##### # Process the remaining training observations sequentially.


    for obs in z[1:n]:

        fixed.update(obs)

        states.append(
            np.argmax(fixed.belief)
        )

    # ======================================================
    ##### ESTIMATE STATE DURATION DISTRIBUTIONS
    # ======================================================

    runs = []

    s = states[0]

    d = 0

    #### Identify consecutive runs of the inferred hidden states.


    for state in states:

        if state != s:

            runs.append((s, d))

            s = state

            d = 0

        d += 1

    ##### Include the final observed state run.

    runs.append((s, d))

    ##### Represent durations from one to 100 observation steps.
    duration = np.zeros((3, 100))

    ##### Estimate a duration probability distribution for each state.

    for s in range(3):

    ####    # Exclude potentially incomplete boundary runs.

        ds = [
            d for st, d in runs[1:-1]
            if st == s
        ]

        if ds:

           ### # Apply smoothing to empirical duration counts.
            counts = np.full(
                100,
                .01
            )

            for d in ds:

              ###  # Assign durations above 100 to the final bin.
                counts[min(d, 100) - 1] += 1

        else:

            #### Use a geometric duration distribution when no
            ##### complete state runs are available.

            p = np.clip(

                1 - a[s, s],

                1e-4,

                1

            )


            counts = (


                p

                * (1 - p) ** np.arange(100)

            )

            #### Allocate the remaining probability to the final bin.

            counts[-1] += (1 - p) ** 100

        #### Normalize duration probabilities for each hidden state.

        duration[s] = counts / counts.sum()

    # ======================================================
    ##### INITIALIZE ADAPTIVE AND DURATION-AWARE MODELS
    # ======================================================

    ######## Start adaptive monitoring from the final training belief.
    adaptive = AdaptiveHMM(

        a,
        means,
        std,
        fixed.belief.copy()
    )

    # ####Initialize the duration-aware model.


    hsmm = HSMM(

        a,
        means,
        std,
        start,
        durations=duration
    )

    #### Incorporate the first training observation into the HSMM.

    hsmm.joint, _ = normalize_log(



        np.log(
            np.maximum(
                hsmm.joint,
                1e-300
            )
        )


        + norm.logpdf(

            z[0],

            means,

            std
        )[:, None]
    )

    ##### Calculate the initial marginal health-state probabilities.

    hsmm.belief = hsmm.joint.sum(axis=1)

    ##### Advance the HSMM to the end of the training period.

    for obs in z[1:n]:

        hsmm.update(obs)

    # ======================================================
    ####### RETURN TRAINED HEALTH MODELS
    # ======================================================

    return scaler, fixed, adaptive, hsmm, n, gmm, hmm