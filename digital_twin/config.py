"""

Configuration module for the Adaptive Causal Digital Twin.


Defines project directory paths, random seed, vibration signal
processing parameters and health forecasting settings.


Centralizes configuration values to ensure consistency across
data processing, model training, monitoring and visualization modules.

"""

from pathlib import Path


#### ==========================================================
###### PROJECT DIRECTORY CONFIGURATION
#### ==========================================================

# Identify the project root directory independently of the
###### current working directory.


ROOT = Path(__file__).resolve().parents[1]

###### Directory for downloaded and local datasets.


DATA = ROOT / 'data'

####### Directory for trained models and saved digital twin objects.


MODELS = ROOT / 'models'

####### Directory for experimental results and generated reports.


RESULTS = ROOT / 'results'


##### ==========================================================
###### REPRODUCIBILITY
# ==========================================================

####### Default random seed for reproducible experiments.

SEED = 42


# ==========================================================
####### VIBRATION SIGNAL PROCESSING PARAMETERS
# ==========================================================

###### Sampling frequency in Hertz.
FS = 12000

####### Low-pass filter cutoff frequency in Hertz.
CUTOFF = 5000

####### Number of vibration samples in each processing window.
WINDOW = 2048

###### Number of samples between consecutive windows.
####### A stride of 1024 produces 50% overlap with a window size of 2048.

STRIDE = 1024


##### ==========================================================

###### HEALTH STATE FORECASTING

###### ==========================================================

###### Number of future observation steps used for health forecasting.

HORIZON = 30


###### ==========================================================

###### DIRECTORY INITIALIZATION

###### ==========================================================

####### Create the required project directories if they do not exist.
####### Existing directories and their contents are preserved.

for folder in (DATA, MODELS, RESULTS):

    folder.mkdir(exist_ok=True)