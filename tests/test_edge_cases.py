"""
Edge-case and input validation tests for the Adaptive Causal Digital Twin.

Project: Adaptive Causal Digital Twin
Course: AAI/CPE/EE 551 - Engineering Programming: Python

This module validates the application's behavior when processing
invalid inputs, incomplete datasets, corrupted files, unsuccessful
download requests and invalid API requests.

Testing categories
------------------
1. Vibration signal validation.
2. Missing and infinite measurement handling.
3. Signal filtering parameter validation.
4. Signal window boundary conditions.
5. MATLAB dataset loading and validation.
6. CSV dataset loading and column validation.
7. Dataset download failure and retry handling.
8. Digital twin state management.
9. Invalid RMS observation handling.
10. REST API request validation.

The tests use synthetic input arrays, temporary directories,
mocked network requests and Pytest fixtures.

Execution
---------
Run the edge-case tests:

    python -m pytest tests/test_edge_cases.py -v

Run the complete project test suite:

    python -m pytest -v
"""

import numpy as np
import pytest
import requests

from scipy.io import savemat

from sklearn.preprocessing import StandardScaler

from fastapi.testclient import TestClient

import digital_twin.data as data
import digital_twin.api as api

from digital_twin.data import (
    DatasetError,
    load_table,
    load_vibration,
    download_datasets
)

from digital_twin.signals import (
    clean_signal,
    filter_signal,
    generate_windows,
    extract_features
)

from digital_twin.health import (
    FixedHMM,
    AdaptiveHMM,
    HSMM
)

from digital_twin.twin import (
    DigitalTwin,
    Equipment,
    SensorStream
)


# ==========================================================
#### Reproducible synthetic test data
# ==========================================================

RNG = np.random.default_rng(42)

#### Generate a deterministic, nonconstant vibration signal.
GOOD = RNG.normal(size=4096)


# ==========================================================
#### Digital twin test fixture
# ==========================================================



@pytest.fixture
def twin():
    """
    Construct a synthetic digital twin for functional testing.

    The fixture initializes FixedHMM, AdaptiveHMM and HSMM
    models using assumed transition matrices, emission
    distributions and health-state durations.

    Returns
    -------
    DigitalTwin
        An initialized digital twin with no processed
        sensor observations.

    Notes
    -----
    Pytest creates a separate fixture instance for each test
    requesting it, helping isolate equipment state between tests.
    """

    # ------------------------------------------------------
###    # Stochastic model parameters
    # ------------------------------------------------------

    transition_matrix = np.array([
        [0.96, 0.04, 0.00],
        [0.01, 0.95, 0.04],
        [0.01, 0.02, 0.97]
    ])

    
    
    emission_means = np.array([
        -1.0,
         0.0,
         1.0
    ])

    
    
    emission_std = np.full(3, 0.4)

    
    
    initial_probabilities = np.array([
        1.0,
        0.0,
        0.0
    ])

    #### Construct a duration distribution for each HSMM state.
    
    
    durations = np.tile(
        0.08 * 0.92 ** np.arange(100),
        (3, 1)
    )

    ###3# Normalize duration probabilities.
    durations /= durations.sum(
        axis=1,
        keepdims=True
    )

    # Fit the observation standardizer using synthetic values.
    scaler = StandardScaler().fit(
        np.array([0.1, 0.2, 0.3])[:, None]
    )

    # ------------------------------------------------------
    # Initialize equipment and health models
    # ------------------------------------------------------

    equipment = Equipment(
        "TEST_01",
        "Unit test"
    )

    fixed_model = FixedHMM(
        transition_matrix,
        emission_means,
        emission_std,
        initial_probabilities
    )

    adaptive_model = AdaptiveHMM(
        transition_matrix,
        emission_means,
        emission_std,
        initial_probabilities
    )

    semi_markov_model = HSMM(
        transition_matrix,
        emission_means,
        emission_std,
        initial_probabilities,
        durations=durations
    )

    return DigitalTwin(
        equipment,
        scaler,
        fixed_model,
        adaptive_model,
        semi_markov_model
    )


# ==========================================================
# SIGNAL PROCESSING EDGE CASES
# ==========================================================


@pytest.mark.parametrize(
    "signal,message",
    [
        ([], "empty"),

        (["a", "b"], "only numbers"),

        (None, "list or array"),

        (5.0, "list or array"),

        (
            np.c_[GOOD, GOOD],
            "one channel"
        ),

        (
            np.full(4096, np.nan),
            "no finite"
        ),

        (
            np.where(
                np.arange(4096) % 3 == 0,
                np.nan,
                GOOD
            ),
            "missing or infinite"
        ),

        (
            np.full(4096, np.inf),
            "no finite"
        ),

        (
            np.zeros(4096),
            "constant"
        ),

        (
            GOOD[:100],
            "too short"
        ),

        (
            GOOD[:2047],
            "too short"
        )
    ]
)
def test_invalid_signals(signal, message):
    """
    Verify that invalid vibration signals are rejected.

    Parameters
    ----------
    signal : object
        Invalid signal supplied to the feature extraction function.

    message : str
        Expected substring of the raised exception message.

    Expected result
    ---------------
    Feature extraction raises ValueError for every invalid signal.
    """

    with pytest.raises(
        ValueError,
        match=message
    ):
        extract_features(signal)


# ==========================================================
# Missing-value interpolation
# ==========================================================

def test_short_gaps_are_filled():
    """
    Verify that small measurement gaps are handled correctly.

    Introduces NaN and infinite values into an otherwise valid
    vibration signal.

    Expected results
    ----------------
    - Cleaned observations are finite.
    - Original signal length is preserved.
    - Feature extraction produces three rows and eleven columns.
    - All extracted feature values are finite.
    """

    signal = GOOD.copy()

    # Introduce missing and infinite measurements.
    signal[[0, 10, 20, -1]] = np.nan

    signal[5] = np.inf
    signal[6] = -np.inf

    cleaned_signal = clean_signal(signal)

    assert np.isfinite(cleaned_signal).all()

    assert len(cleaned_signal) == len(signal)

    features = extract_features(signal)

    assert features.shape == (3, 11)

    assert np.isfinite(
        features.to_numpy()
    ).all()


# ==========================================================
# Supported signal input representations
# ==========================================================

def test_column_vector_and_list_match_1d():
    """
    Verify consistent feature extraction across input formats.

    Compares the features generated from a one-dimensional
    NumPy array with those generated from a column vector
    and a Python list.

    Expected result
    ---------------
    All supported input formats produce identical feature tables.
    """

    expected_features = extract_features(GOOD)

    column_vector_features = extract_features(
        GOOD[:, None]
    )

    list_features = extract_features(
        GOOD.tolist()
    )

    assert column_vector_features.equals(
        expected_features
    )

    assert list_features.equals(
        expected_features
    )


# ==========================================================
# Configurable missing-value threshold
# ==========================================================

def test_missing_limit_can_be_changed():
    """
    Verify that the maximum missing-value fraction is configurable.

    Constructs a signal containing 25 percent missing values.

    Expected results
    ----------------
    - The default missing-value threshold rejects the signal.
    - Increasing the threshold to 30 percent allows cleaning.
    - The cleaned signal contains only finite values.
    """

    signal = np.where(
        np.arange(100) % 4 == 0,
        np.nan,
        np.arange(100.0)
    )

    with pytest.raises(ValueError):
        clean_signal(signal)

    cleaned_signal = clean_signal(
        signal,
        max_missing=0.3
    )

    assert np.isfinite(cleaned_signal).all()


# ==========================================================
# Signal filter parameter validation
# ==========================================================

@pytest.mark.parametrize(
    "fs,cutoff",
    [
        (0, 5000),
        (-12000, 5000),
        (12000, 0),
        (12000, -1),
        (12000, 6000),
        (12000, 9000),
        (np.nan, 5000)
    ]
)
def test_invalid_filter_settings(fs, cutoff):
    """
    Verify rejection of invalid signal filtering parameters.

    Parameters
    ----------
    fs : float
        Sampling frequency supplied to the filter.

    cutoff : float
        Low-pass cutoff frequency supplied to the filter.

    Expected result
    ---------------
    Invalid sampling frequencies or cutoff frequencies raise
    ValueError with an informative cutoff-related message.
    """

    with pytest.raises(
        ValueError,
        match="cutoff"
    ):
        filter_signal(
            GOOD,
            fs,
            cutoff
        )


# ==========================================================
# Window parameter validation
# ==========================================================

@pytest.mark.parametrize(
    "size,stride",
    [
        (0, 1),
        (-1, 1),
        (8, 0),
        (8, -2),
        (2.5, 1),
        (8, 1.5),
        (True, 1),
        ("8", 1)
    ]
)
def test_invalid_windows(size, stride):
    """
    Verify that invalid window sizes and strides are rejected.

    Parameters
    ----------
    size : object
        Candidate signal window size.

    stride : object
        Candidate signal window stride.

    Expected result
    ---------------
    Nonpositive or unsupported parameter values raise ValueError.

    Notes
    -----
    The generator is converted to a list to trigger execution
    of its validation logic.
    """

    with pytest.raises(
        ValueError,
        match="Positive integer"
    ):
        list(
            generate_windows(
                GOOD,
                size,
                stride
            )
        )


# ==========================================================
# Signal window boundary conditions
# ==========================================================

def test_window_edges():
    """
    Validate signal window generation at boundary conditions.

    Expected results
    ----------------
    - A signal equal to the window size generates one window.
    - A shorter signal generates no complete windows.
    - NumPy integer window parameters are accepted.
    """

    exact_window = list(
        generate_windows(
            np.arange(8),
            8,
            4
        )
    )

    assert len(exact_window) == 1

    short_signal_windows = list(
        generate_windows(
            np.arange(7),
            8,
            4
        )
    )

    assert short_signal_windows == []

    numpy_integer_windows = list(
        generate_windows(
            np.arange(10),
            np.int64(4),
            np.int64(3)
        )
    )

    assert len(numpy_integer_windows) == 3


# ==========================================================
# DATASET LOADING EDGE CASES
# ==========================================================


def test_load_vibration_errors(tmp_path):
    """
    Verify handling of missing and malformed MATLAB datasets.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory supplied by Pytest.

    Expected results
    ----------------
    Appropriate exceptions are raised for:

    - Missing MATLAB files.
    - Corrupted MATLAB files.
    - Empty MATLAB files.
    - Files without drive-end measurements.
    - Empty drive-end vibration measurements.
    """

    # ------------------------------------------------------
    # Missing MATLAB file
    # ------------------------------------------------------

    with pytest.raises(
        FileNotFoundError,
        match="not found"
    ):
        load_vibration(
            tmp_path / "missing.mat"
        )

    # ------------------------------------------------------
    # Corrupted MATLAB file
    # ------------------------------------------------------

    corrupted_file = tmp_path / "bad.mat"

    corrupted_file.write_bytes(
        b"not a mat file" * 20
    )

    with pytest.raises(
        DatasetError,
        match="not a readable MATLAB file"
    ):
        load_vibration(corrupted_file)

    # ------------------------------------------------------
    # Empty MATLAB file
    # ------------------------------------------------------

    truncated_file = tmp_path / "cut.mat"

    truncated_file.write_bytes(b"")

    with pytest.raises(DatasetError):
        load_vibration(truncated_file)

    # ------------------------------------------------------
    # MATLAB file without drive-end vibration
    # ------------------------------------------------------

    fan_end_file = tmp_path / "fan_end.mat"

    savemat(
        fan_end_file,
        {
            "X105_FE_time": GOOD[:, None]
        }
    )

    with pytest.raises(
        ValueError,
        match="Drive-end signal missing"
    ):
        load_vibration(fan_end_file)

    # ------------------------------------------------------
    # Empty drive-end vibration signal
    # ------------------------------------------------------

    empty_signal_file = tmp_path / "empty.mat"

    savemat(
        empty_signal_file,
        {
            "X105_DE_time": np.zeros((0, 1))
        }
    )

    with pytest.raises(
        ValueError,
        match="empty"
    ):
        load_vibration(empty_signal_file)


# ==========================================================
# Drive-end vibration loading
# ==========================================================

def test_load_vibration_reads_drive_end(tmp_path):
    """
    Verify selection and flattening of drive-end measurements.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory supplied by Pytest.

    Expected results
    ----------------
    - The drive-end signal is selected instead of the fan-end signal.
    - The returned signal is one-dimensional.
    - The returned values have floating-point data type.
    - The original drive-end values are preserved.
    """

    vibration_file = tmp_path / "105.mat"

    savemat(
        vibration_file,
        {
            "X105_DE_time": GOOD[:, None],

            "X105_FE_time": np.zeros(
                (4096, 1)
            )
        }
    )

    loaded_signal = load_vibration(
        vibration_file
    )

    assert loaded_signal.shape == (4096,)

    assert loaded_signal.dtype == float

    assert np.allclose(
        loaded_signal,
        GOOD
    )


# ==========================================================
# CSV dataset loading and validation
# ==========================================================

def test_load_table(tmp_path, monkeypatch):
    """
    Validate CSV loading and required-column checks.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for creating test datasets.

    monkeypatch : pytest.MonkeyPatch
        Fixture used to temporarily replace the dataset directory.

    Expected results
    ----------------
    The loader rejects missing files, empty files, header-only
    datasets and missing required columns.

    Valid datasets are loaded successfully even when column names
    differ in capitalization or surrounding whitespace.
    """

    # Redirect dataset loading to the temporary directory.
    monkeypatch.setattr(
        data,
        "DATA",
        tmp_path
    )

    # Check missing dataset handling.
    with pytest.raises(FileNotFoundError):
        load_table(
            "ims/test1_features.csv"
        )

    # Check an empty CSV file.
    (tmp_path / "empty.csv").write_text("")

    with pytest.raises(
        DatasetError,
        match="not a valid CSV"
    ):
        load_table("empty.csv")

    # Check a CSV containing column headings but no records.
    (tmp_path / "header.csv").write_text(
        "rms,bearing\n"
    )

    with pytest.raises(
        DatasetError,
        match="no rows"
    ):
        load_table("header.csv")

    # Create a valid CSV with mixed capitalization and spacing.
    (tmp_path / "ok.csv").write_text(
        " RMS ,Bearing\n"
        "0.1,1\n"
        "0.2,1\n"
    )

    valid_table = load_table(
        "ok.csv",
        ["rms", "bearing"]
    )

    assert valid_table.shape == (2, 2)

    # Check required-column validation.
    with pytest.raises(
        DatasetError,
        match="missing columns: snapshot"
    ):
        load_table(
            "ok.csv",
            ["rms", "snapshot"]
        )


# ==========================================================
# Mock HTTP response representation
# ==========================================================

class Response:
    """
    Represent a minimal HTTP response for download testing.

    Attributes
    ----------
    status_code : int
        Simulated HTTP response status code.

    content : bytes
        Simulated HTTP response body.

    Notes
    -----
    This class replaces network response objects during tests,
    allowing download behavior to be validated without accessing
    external servers.
    """

    def __init__(self, code, content=b""):
        """
        Initialize a simulated HTTP response.

        Parameters
        ----------
        code : int
            HTTP status code.

        content : bytes, optional
            Response body returned by the simulated request.
        """

        self.status_code = code

        self.content = content

    def raise_for_status(self):
        """
        Raise an HTTP exception for unsuccessful responses.

        Raises
        ------
        requests.HTTPError
            If the simulated HTTP status code is 400 or higher.
        """

        if self.status_code >= 400:

            raise requests.HTTPError(
                f"{self.status_code} error",
                response=self
            )


# ==========================================================
# Download retries and failure collection
# ==========================================================

def test_download_failures_are_collected(
    tmp_path,
    monkeypatch
):
    """
    Verify dataset retry behavior and aggregated failure reporting.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary destination for downloaded datasets.

    monkeypatch : pytest.MonkeyPatch
        Fixture used to replace network requests, waiting periods
        and dataset source configuration.

    Simulated scenarios
    -------------------
    a.csv:
        Persistent network connection failure.

    b.csv:
        HTTP 404 response.

    c.csv:
        Temporary HTTP 500 response followed by success.

    d.csv:
        Empty downloaded content.

    e.csv:
        Existing dataset that should not be downloaded again.

    Expected results
    ----------------
    Failed datasets are reported together, appropriate requests
    are retried, HTTP 404 is not retried, successful files are
    preserved and existing files are reused.
    """

    calls = []

    # ------------------------------------------------------
    # Simulate different network request outcomes
    # ------------------------------------------------------

    def get(url, timeout):
        """
        Simulate an HTTP GET request for a configured dataset.

        Parameters
        ----------
        url : str
            Requested dataset URL.

        timeout : float
            Request timeout accepted for interface compatibility.

        Returns
        -------
        Response
            Simulated HTTP response.

        Raises
        ------
        requests.ConnectionError
            For the persistent network failure scenario.

        AssertionError
            If an unexpected dataset is downloaded.
        """

        calls.append(url)

        # Persistent network connectivity failure.
        if url.endswith("a.csv"):
            raise requests.ConnectionError("offline")

        # Permanent HTTP client error.
        if url.endswith("b.csv"):
            return Response(404)

        # Temporary server failure followed by success.
        if url.endswith("c.csv"):

            return (
                Response(500)
                if calls.count(url) == 1
                else Response(
                    200,
                    b"rms,bearing\n0.1,1\n"
                )
            )

        # Successful HTTP response with invalid empty content.
        if url.endswith("d.csv"):
            return Response(200, b"")

        # Existing files must not trigger network requests.
        raise AssertionError(
            "existing file downloaded again"
        )

    # ------------------------------------------------------
    # Replace external dependencies with test substitutes
    # ------------------------------------------------------

    monkeypatch.setattr(
        data,
        "DATA",
        tmp_path
    )

    monkeypatch.setattr(
        data.requests,
        "get",
        get
    )

    # Disable delays to keep automated testing fast.
    monkeypatch.setattr(
        data.time,
        "sleep",
        lambda seconds: None
    )

    monkeypatch.setattr(
        data,
        "SOURCES",
        {
            f"x/{name}.csv":
            f"https://example.org/{name}.csv"
            for name in "abcde"
        }
    )

    # Create an existing dataset that should be reused.
    (tmp_path / "x").mkdir()

    (tmp_path / "x/e.csv").write_text(
        "rms\n1\n"
    )

    # ------------------------------------------------------
    # Execute and verify download failure reporting
    # ------------------------------------------------------

    with pytest.raises(DatasetError) as error:
        download_datasets()

    error_message = str(error.value)

    # Verify that all unsuccessful datasets are reported.
    assert all(
        f"x/{name}.csv" in error_message
        for name in "abd"
    )

    # The recovered download should not appear as a failure.
    assert "x/c.csv" not in error_message

    # Verify that recovery instructions are included.
    assert "--skip-download" in error_message

    # ------------------------------------------------------
    # Verify the expected number of download attempts
    # ------------------------------------------------------

    assert calls.count(
        "https://example.org/a.csv"
    ) == 3

    assert calls.count(
        "https://example.org/b.csv"
    ) == 1

    assert calls.count(
        "https://example.org/c.csv"
    ) == 2

    # Only the successfully downloaded and existing files
    # should remain in the destination directory.
    saved_files = sorted(
        path.name
        for path in (tmp_path / "x").iterdir()
    )

    assert saved_files == [
        "c.csv",
        "e.csv"
    ]


# ==========================================================
# DIGITAL TWIN STATE VALIDATION
# ==========================================================


def test_str_before_and_after_updates(twin):
    """
    Verify the digital twin string representation.

    Parameters
    ----------
    twin : DigitalTwin
        Initialized digital twin supplied by the test fixture.

    Expected results
    ----------------
    - Initial status correctly displays zero observations.
    - Updated status contains the estimated health state.
    - Alert and RMS values match the current status.
    - Observation count reflects all processed measurements.
    """

    initial_text = (
        "TEST_01 | Unit test | Low | Normal | "
        "severity: 0.00 | RMS: n/a | observations: 0"
    )

    assert str(twin) == initial_text

    # Replay sixty gradually increasing vibration observations.
    for rms in np.linspace(0.1, 0.35, 60):
        twin.update(rms)

    current_status = twin.status()

    current_text = str(twin)

    assert current_text.startswith(
        "TEST_01 | Unit test | "
    )

    assert (
        f"| {current_status['state']} | "
        f"{current_status['alert']} |"
    ) in current_text

    assert (
        f"RMS: {current_status['rms']:.4f}"
    ) in current_text

    assert current_text.endswith(
        "observations: 60"
    )


# ==========================================================
# Invalid RMS observation handling
# ==========================================================

@pytest.mark.parametrize(
    "rms",
    [
        -0.1,
        np.nan,
        np.inf,
        -np.inf,
        "abc",
        None
    ]
)
def test_invalid_rms_is_rejected(twin, rms):
    """
    Verify rejection of invalid sensor observations.

    Parameters
    ----------
    twin : DigitalTwin
        Initialized equipment digital twin.

    rms : object
        Invalid vibration observation.

    Expected results
    ----------------
    - ValueError or TypeError is raised.
    - The observation count remains zero.
    - Monitoring history remains unchanged.
    - String representation reflects zero observations.
    """

    with pytest.raises(
        (ValueError, TypeError)
    ):
        twin.update(rms)

    # Verify that invalid readings do not modify equipment state.
    assert twin.count == 0

    assert twin.history == []

    assert "observations: 0" in str(twin)


# ==========================================================
# Zero vibration and empty sensor stream
# ==========================================================

def test_zero_rms_and_empty_stream(twin):
    """
    Validate boundary sensor conditions.

    Expected results
    ----------------
    - Zero RMS is accepted as a valid observation.
    - An empty sensor stream produces no observations.
    """

    status = twin.update(0)

    assert status["observations"] == 1

    empty_stream = SensorStream([])

    assert list(empty_stream) == []


# ==========================================================
# REST API VALIDATION
# ==========================================================


def test_api_rejects_bad_inputs(
    tmp_path,
    monkeypatch,
    twin
):
    """
    Verify REST API handling of invalid requests.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary model directory.

    monkeypatch : pytest.MonkeyPatch
        Fixture used to isolate the API's model directory
        and digital twin service state.

    twin : DigitalTwin
        Initialized equipment digital twin used for API tests.

    Expected results
    ----------------
    - HTTP 503 when the equipment model is unavailable.
    - HTTP 422 for invalid sensor values.
    - Successful processing of a valid sensor observation.
    - HTTP 422 for invalid vibration signals.
    - HTTP 200 for valid feature extraction.
    - HTTP 404 for an unsupported experimental result name.
    """

    client = TestClient(api.app)

    # ------------------------------------------------------
    # Test unavailable digital twin model
    # ------------------------------------------------------

    monkeypatch.setattr(
        api,
        "MODELS",
        tmp_path
    )

    monkeypatch.setattr(
        api.service,
        "twin",
        None
    )

    status_response = client.get(
        "/api/status"
    )

    assert status_response.status_code == 503

    # ------------------------------------------------------
    # Initialize the service using the test digital twin
    # ------------------------------------------------------

    monkeypatch.setattr(
        api.service,
        "twin",
        twin
    )

    # Negative RMS measurement.
    negative_response = client.post(
        "/api/sensor/update",
        json={"rms": -1}
    )

    assert negative_response.status_code == 422

    # Nonnumeric RMS measurement.
    invalid_type_response = client.post(
        "/api/sensor/update",
        json={"rms": "high"}
    )

    assert invalid_type_response.status_code == 422

    # Valid RMS measurement.
    valid_sensor_response = client.post(
        "/api/sensor/update",
        json={"rms": 0.2}
    )

    assert (
        valid_sensor_response.json()["observations"] == 1
    )

    # ------------------------------------------------------
    # Validate incorrect vibration signals
    # ------------------------------------------------------

    invalid_signals = [
        ([], "empty"),

        (
            [1.0] * 3000,
            "constant"
        ),

        (
            GOOD[:50].tolist(),
            "too short"
        )
    ]

    for samples, message in invalid_signals:

        response = client.post(
            "/api/signal/features",
            json={
                "samples": samples
            }
        )

        assert response.status_code == 422

        assert message in response.json()["detail"]

    # ------------------------------------------------------
    # Verify valid feature extraction
    # ------------------------------------------------------

    valid_features_response = client.post(
        "/api/signal/features",
        json={
            "samples": GOOD.tolist()
        }
    )

    assert valid_features_response.status_code == 200

    # ------------------------------------------------------
    ###### Verify experimental result name restrictions
    # ------------------------------------------------------

    unsupported_result_response = client.get(
        "/api/results/secrets"
    )

    assert unsupported_result_response.status_code == 404