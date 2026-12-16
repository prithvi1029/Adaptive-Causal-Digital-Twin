
"""

Vibration signal processing module for the Adaptive Causal Digital Twin.


Provides functionality for validating, cleaning, filtering and

segmenting raw bearing vibration measurements.


Extracts statistical and frequency-domain features used for
equipment health monitoring, fault diagnosis and degradation analysis.

The module uses NumPy, Pandas and SciPy for numerical processing,
missing-value interpolation and signal analysis.
"""


import numpy as np
import pandas as pd


from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis, skew

from .config import FS, CUTOFF, WINDOW, STRIDE


# ==========================================================
#### VIBRATION SIGNAL CLEANING
# ==========================================================

def clean_signal(signal, max_missing=.2):
    """

     Validate and clean raw vibration signal observations.


    Converts the input into a one-dimensional floating-point array,

    identifies invalid measurements and interpolates missing values.


    Args:
        signal: Raw vibration signal containing numerical samples.
        max_missing (float): Maximum permitted fraction of missing
                             or infinite observations.


    Returns:
        numpy.ndarray: Cleaned one-dimensional vibration signal.


    Raises:
        ValueError: If the signal contains nonnumeric values,
                    has invalid dimensions, is empty, contains
                    excessive missing values or is constant.


    Notes:
        Missing observations are filled using interpolation,
        backward filling and forward filling.
    """

    # ======================================================
    ##### NUMERICAL INPUT CONVERSION
    # ======================================================

    try:

        #### Convert numerical input into a floating-point array.
        ##### Remove unnecessary dimensions of length one.


        x = np.squeeze(
            np.asarray(
                signal,
                dtype=float
            )
        )

    except (TypeError, ValueError) as exc:

        raise ValueError(
            'Signal must contain only numbers'
        ) from exc

    # ======================================================
    #### SIGNAL DIMENSION VALIDATION
    # ======================================================

    #### Reject scalar inputs.


    if x.ndim == 0:

        raise ValueError(
            'Signal must be a list or array of samples'

        )

    #### Ensure the measurements represent one vibration channel.


    if x.ndim != 1:

        raise ValueError(
            'Signal must be one channel (1-D)'

        )

    #### Reject empty signals.


    if not len(x):


        raise ValueError(

            'Signal is empty'

        )

    # ======================================================
    #### MISSING VALUE VALIDATION
    # ======================================================

    ### Identify NaN and infinite observations.

    missing = ~np.isfinite(x)

    ##### Ensure at least one finite observation is available.

    if missing.all():


        raise ValueError(

            'Signal has no finite samples'

        )

    ##### Reject signals exceeding the allowed missing-value fraction.

    if missing.mean() > max_missing:

        raise ValueError(

            f'Signal has {missing.mean():.0%} missing or '
            f'infinite samples, limit is {max_missing:.0%}'
        )

    # ======================================================
    ###### MISSING VALUE INTERPOLATION
    # ======================================================

    #### Replace invalid observations with NaN before interpolation.

    x = (

        pd.Series(
            np.where(missing, np.nan, x)
        )

        .interpolate()

        .bfill()

        .ffill()

        .to_numpy()
    )

    # ======================================================
    ###### CONSTANT SIGNAL VALIDATION
    # ======================================================

   #### # A zero peak-to-peak amplitude indicates a constant signal,
   #### # which may represent an unsuitable or inactive sensor reading.


    if np.ptp(x) == 0:

        raise ValueError(
            'Signal is constant; check the sensor'
        )

    return x


# ==========================================================
###### LOW-PASS BUTTERWORTH FILTERING
# ==========================================================

def filter_signal(signal, fs=FS, cutoff=CUTOFF):

    """
    Apply a fourth-order low-pass Butterworth vibration filter.

    Removes or attenuates high-frequency components above the
    configured cutoff frequency.

    Uses forward-backward filtering to avoid phase displacement.

    Args:
        signal: Raw or previously cleaned vibration observations.
        fs (float): Sampling frequency in Hertz.
        cutoff (float): Low-pass cutoff frequency in Hertz.

    Returns:
        numpy.ndarray: Filtered vibration signal.

    Raises:
        ValueError: If the sampling frequency or cutoff frequency
                    is invalid, or the input signal is unsuitable.

    Notes:
        The cutoff frequency must be below the Nyquist frequency,
        which is half of the sampling frequency.
    """

    #### Validate sampling and cutoff frequencies.

    if not fs > 0 or not 0 < cutoff < fs / 2:

        raise ValueError(
            'Need fs > 0 and 0 < cutoff < fs/2'
        )

    ##### Construct a fourth-order Butterworth filter using
    #### second-order sections for numerical stability.


    sos = butter(

        4,

        cutoff,

        fs=fs,

        btype='low',

        output='sos'
    )

    # Clean the input and apply zero-phase filtering.
    return sosfiltfilt(

        sos,

        clean_signal(signal)
    )


# ==========================================================
##### VIBRATION SIGNAL WINDOW GENERATION
# ==========================================================

def generate_windows(signal, size=WINDOW, stride=STRIDE):

    """
    Generate complete overlapping or non-overlapping signal windows.

    Uses a generator to produce vibration segments one at a time
    instead of storing every segment in memory.

    Args:
        signal: One-dimensional vibration signal.
        size (int): Number of samples in each window.
        stride (int): Number of samples between window positions.

    Yields:
        numpy.ndarray: Complete vibration signal segment when
                       the input is a NumPy array.


    Raises:
        ValueError: If window size or stride is not a positive integer.


    Notes:
        The default window size is 2048 samples and the default
        stride is 1024 samples, producing 50 percent overlap.
        Incomplete final windows are excluded.
    """

    # Validate that both window parameters are positive integers.
    # Explicitly reject Boolean values.
    if any(

        isinstance(v, bool)

        or not isinstance(
            v,
            (int, np.integer)
        )

        or v <= 0

        for v in (size, stride)
    ):

        raise ValueError(
            'Positive integer size and stride required'
        )

    # Generate complete windows using the configured stride.
    for i in range(

        0,

        len(signal) - size + 1,

        stride
    ):

        yield signal[i:i + size]


# ==========================================================
###### VIBRATION FEATURE EXTRACTION
# ==========================================================



def extract_features(signal, fs=FS):
    """

    Extract statistical and frequency-domain vibration features.

    Cleans and filters the input signal, divides it into
    overlapping windows and calculates 11 features for every
    complete vibration segment.

    Args:
        signal: Raw vibration observations.
        fs (float): Sampling frequency in Hertz.

    Returns:
        pandas.DataFrame: Extracted vibration features,
                          with one row per signal window.

    Raises:
        ValueError: If the signal is invalid or contains
                    insufficient observations for window generation.

    Extracted features:
        Mean.
        Standard deviation.
        Variance.
        Root mean square.
        Pearson kurtosis.
        Skewness.
        Absolute peak.
        Peak-to-peak amplitude.
        Crest factor.
        Spectral energy proxy.
        Dominant frequency.
    """

    # ======================================================
    ###### SIGNAL PREPROCESSING
    # ======================================================

    ###### Validate and clean the raw signal.
    signal = clean_signal(signal)

    ##### Ensure enough observations exist for at least one window.


    if len(signal) < WINDOW:

        raise ValueError(

            f'Signal too short: need at least {WINDOW} '
            f'samples, got {len(signal)}'
        )

    ##### Store calculated vibration feature dictionaries.
    rows = []

    # ======================================================
   ##### # WINDOW-BASED FEATURE CALCULATION
    # ======================================================

    ##### Filter the signal and process each complete segment.

    for x in generate_windows(
        filter_signal(signal, fs)
    ):

        # ==================================================
    ####    # TIME-DOMAIN FEATURES
        # ==================================================

      ###  # Calculate the root mean square vibration magnitude.

        rms = np.sqrt(
            np.mean(x * x)

        )

       #### # Find the maximum absolute vibration amplitude.
        peak = np.max(
            np.abs(x)
        )

       #### # Calculate signal variability.
        std = np.std(x)

        # ==================================================
        #### FREQUENCY-DOMAIN ANALYSIS
        # ==================================================

        #### Remove the mean before applying the real-valued FFT.

        fft = np.abs(

            np.fft.rfft(
                x - x.mean()
            )
        )

       #### # Calculate the corresponding frequency values in Hertz.

        freq = np.fft.rfftfreq(

            len(x),

            1 / fs
        )

        # ==================================================
        ##### STORE EXTRACTED FEATURES
        # ==================================================

        rows.append(

            dict(

                mean=x.mean(),

                std=std,

                variance=x.var(),

                rms=rms,

                # Pearson kurtosis emphasizes impulsive behavior.
                kurtosis=(

                    kurtosis(x, fisher=False)

                    if std else 0
                ),
#
 ####               # Measure the asymmetry of the signal distribution.
                skewness=(

                    skew(x)

                    if std else 0
                ),

                peak=peak,

                peak_to_peak=np.ptp(x),

     ####           # Prevent division by zero in the crest factor.
                crest_factor=peak / max(rms, 1e-10),

         ####       # Retain variance as a centered signal energy proxy
             ####   # for compatibility with the existing feature set.
                spectral_energy=x.var(),

####                # Identify the frequency with maximum FFT magnitude.
                dominant_frequency=freq[
                    np.argmax(fft)
                ]
            )
        )

   #### # Reject cases where no complete windows were generated.
    if not rows:

        raise ValueError(
            'Signal too short'
        )

    ##### Convert extracted feature dictionaries into a DataFrame.
    return pd.DataFrame(rows)