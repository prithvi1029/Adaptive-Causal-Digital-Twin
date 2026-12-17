"""

Dataset acquisition and loading module for the Adaptive Causal Digital Twin.

Project: Adaptive Causal Digital Twin

Course: AAI/CPE/EE 551 - Engineering Programming: Python


This module provides functionality for downloading public datasets,

parsing downloaded files, validating tabular data, handling download
failures, and loading MATLAB vibration measurements.


Supported datasets:
    - CWRU Bearing Dataset
    - NASA IMS Bearing Dataset
    - FEMTO-ST Bearing Dataset
    - AI4I 2020 Predictive Maintenance Dataset
"""

import io

import time


import zipfile

from pathlib import Path

import numpy as np


import requests
import pandas as pd

from scipy.io import loadmat
from scipy.io.matlab import MatReadError

from .config import DATA


# ==========================================================
###### Dataset source configuration
# ==========================================================


SOURCES = {
    **{
        f"cwru/{n}.mat":
        f"https://engineering.case.edu/sites/default/files/{n}.mat"
        for n in (97, 105, 118, 130)
    },

    **{
        f"ims/test{n}_features.csv":
        "https://raw.githubusercontent.com/bhavjeetsinghh/"
        "ims-bearing-label-free-early-warning/main/data/"
        f"test{n}_features.csv"
        for n in (1, 2, 3)
    },

    "femto/femto_features.csv": (
        "https://raw.githubusercontent.com/bhavjeetsinghh/"
        "bearing-early-warning-transfer/main/data/"
        "femto_features.csv"
    ),

    "ai4i/ai4i.csv": (
        "https://archive.ics.uci.edu/static/public/601/"
        "ai4i+2020+predictive+maintenance+dataset.zip"
    ),
}


# ==========================================================
###### Custom dataset exception
# ==========================================================




class DatasetError(RuntimeError):
    """Represent failures during dataset acquisition or loading."""


##### Downloaded data parsing
# ==========================================================

def parse_download(name, content):
    """
    Parse downloaded dataset content before saving it locally.

    Parameters
    ----------
    name : str
        Relative dataset filename.
    content : bytes
        Raw content received from the download request.

    Returns
    -------
    bytes
        Original MATLAB content or CSV-encoded tabular data.

    Raises
    ------
    ValueError
        If the parsed dataset contains no rows.

    Notes
    -----
    Parsing helps detect unreadable or malformed downloads before
    they are saved. Successful parsing does not guarantee complete
    dataset integrity.
    """

    ###### Validate MATLAB files by attempting to read their contents.
    if name.endswith(".mat"):
        loadmat(io.BytesIO(content))
        return content

    ###### The AI4I dataset is distributed as a ZIP archive.
    
    
    compression = "zip" if name.startswith("ai4i") else None

    
    data = pd.read_csv(
        io.BytesIO(content),
        compression=compression
    )

    
    if data.empty:
        raise ValueError("no rows")

    
    
    return data.to_csv(index=False).encode()


# ==========================================================
####### Individual dataset download
# ==========================================================




def download_file(name, url, retries=3, wait=2):


    """
    Download and validate an individual dataset.

    Parameters
    ----------
    name : str
        Relative destination filename inside the data directory.
    url : str
        Dataset download URL.
    retries : int, optional
        Maximum number of download attempts.
    wait : float, optional
        Waiting time between attempts in seconds.

    Returns
    -------
    pathlib.Path
        Path to the successfully downloaded dataset.

    Raises
    ------
    DatasetError
        If the dataset cannot be downloaded or parsed successfully.
    """


    path = DATA / name

    path.parent.mkdir(parents=True, exist_ok=True)

####    # Use a temporary file to avoid replacing a dataset with
    ##### partially written content.
    temp = path.with_suffix(".part")

    error = None

    for attempt in range(1, retries + 1):

        try:
            response = requests.get(url, timeout=120)
            response.raise_for_status()

            validated_content = parse_download(
                name,
                response.content
            )

        
        
            temp.write_bytes(validated_content)
        
        
        
            temp.replace(path)

            return path

        
        
        
        except (
            requests.RequestException,
            ValueError,
            MatReadError,
            zipfile.BadZipFile,
            OSError
        ) as exc:

            error = exc

          ######  # Remove temporary files after an unsuccessful attempt.
            temp.unlink(missing_ok=True)

           ##### # Stop retrying after an HTTP error below status 500.
            if (
                isinstance(exc, requests.HTTPError)
                and exc.response is not None
                and exc.response.status_code < 500
            ):
                break

            if attempt < retries:
                time.sleep(wait)

    raise DatasetError(f"{name}: {error}")


# ==========================================================
###### Download all configured datasets
# ==========================================================



def download_datasets(retries=3):


    """
    Download all datasets defined in the source configuration.

    Existing nonempty files are reused. Failed downloads are
    collected and reported together after processing the sources.

    Parameters
    ----------
    retries : int, optional
        Maximum download attempts for each dataset.

    Raises
    ------
    DatasetError
        If one or more datasets cannot be downloaded.
    """



    failed = []




    for name, url in SOURCES.items():



        path = DATA / name

####        # Reuse existing nonempty datasets.
        if path.is_file() and path.stat().st_size:
            continue

        try:
            download_file(name, url, retries)
            print("Downloaded", name)

        except DatasetError as exc:
            failed.append(str(exc))
            print("Failed", name)

    # Report all unsuccessful downloads together.
    if failed:
        raise DatasetError(
            "Download failed:\n  "
            + "\n  ".join(failed)
            + "\nPlace these files in data/ and run "
              "python pipeline.py --skip-download"
        )


# ==========================================================
####### Tabular dataset loading
# ==========================================================




def load_table(name, columns=()):
    """
    Load a CSV dataset and validate its required columns.

    Parameters
    ----------
    name : str
        Relative CSV filename inside the data directory.
    columns : tuple or iterable of str, optional
        Column names required by the calling function.

    Returns
    -------
    pandas.DataFrame
        Dataset containing the loaded observations.

    Raises
    ------
    FileNotFoundError
        If the requested dataset does not exist.
    DatasetError
        If the file cannot be parsed, contains no rows,
        or is missing required columns.
    """

    path = DATA / name



    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. "
            "Run python pipeline.py or place the file there"
        )

    try:
        data = pd.read_csv(path)

    except (ValueError, UnicodeDecodeError) as exc:
        raise DatasetError(
            f"{name} is empty or not a valid CSV"
        ) from exc

   ##### # Use normalized column names for case-insensitive validation.
    names = {
        str(column).strip().lower()
        for column in data
    }

    missing = [
        column
        for column in columns
        if column.lower() not in names
    ]

    if missing:
        raise DatasetError(
            f'{name} is missing columns: {", ".join(missing)}'
        )

    if data.empty:
        raise DatasetError(f"{name} has no rows")

    return data


# ==========================================================
####### MATLAB vibration signal loading
# ==========================================================

def load_vibration(path):
    
    
    
    """
    Load a drive-end vibration signal from a MATLAB file.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a CWRU MATLAB vibration dataset.

    Returns
    -------
    numpy.ndarray
        Flattened one-dimensional vibration signal containing
        floating-point measurements.

    Raises
    ------
    FileNotFoundError
        If the requested MATLAB file does not exist.
    DatasetError
        If the MATLAB file cannot be read.
    ValueError
        If the drive-end signal is missing or empty.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. "
            "Run python pipeline.py or place the CWRU file there"
        )

    try:
        data = loadmat(path)

    except (ValueError, MatReadError, OSError) as exc:
        raise DatasetError(
            f"{path.name} is not a readable MATLAB file"
        ) from exc

    ###### Locate the drive-end vibration measurement.
    key = next(
        (key for key in data if "DE_time" in key),
        None
    )

    if key is None:
        raise ValueError("Drive-end signal missing")

    ###### Convert MATLAB measurements into a one-dimensional array.
    signal = np.asarray(
        data[key],
        dtype=float
    ).ravel()

    if not signal.size:
        raise ValueError("Drive-end signal empty")

    return signal