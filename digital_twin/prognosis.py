"""

Remaining Useful Life prediction module for the Adaptive Causal Digital Twin.


Implements bearing degradation analysis using recurrent neural networks, including Long Short-Term Memory (LSTM) and Gated
Recurrent Unit (GRU) models.

The module performs dataset preprocessing, bearing-level train-test separation, feature standardization, sequence generation,
model training and performance evaluation.

Remaining Useful Life targets represent the estimated time remaining until the recorded bearing trajectory endpoint.
"""

import numpy as np

import pandas as pd

import torch

import joblib


from torch import nn

from torch.utils.data import DataLoader, TensorDataset


from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split


from sklearn.metrics import (

    mean_absolute_error,

    mean_squared_error

)


from .config import MODELS, RESULTS


# ==========================================================
##### BEARING HEALTH FEATURES
# ==========================================================

#### Vibration features used for Remaining Useful Life prediction.
##### Preserve the feature order during training and inference.


FEATURES = [

    'rms',

    'kurtosis_pearson',

    'skewness',

    'variance',

    'peak2peak'

]


# ==========================================================
##### RECURRENT NEURAL NETWORK MODEL
# ==========================================================

class RULModel(nn.Module):
    """

    Recurrent neural network for Remaining Useful Life prediction.


    Supports LSTM and GRU architectures using a recurrent layer

    with 32 hidden units followed by a fully connected output layer.


    Produces one numerical RUL prediction for each input sequence.

    """

    def __init__(self, kind='LSTM', input_size=5):
        """

        Initialize the recurrent neural network.


        Args:
            kind (str): Recurrent architecture, intended to be
                        either LSTM or GRU.
            input_size (int): Number of input vibration features.
        """

    ####    # Initialize the inherited PyTorch neural network class.
        super().__init__()

        ##### Select the recurrent architecture.
        recurrent_type = (

            nn.LSTM if kind == 'LSTM' else nn.GRU
        )

        ##### Construct the recurrent layer.
        self.recurrent = recurrent_type(

            input_size,
            32,
            batch_first=True
        )

        #### Convert the final recurrent representation into
        ##### one Remaining Useful Life prediction.

        self.fc = nn.Linear(
            32,
            1
        )

    def forward(self, x):

        """
        Perform forward propagation through the network.

        Args:
            x (torch.Tensor): Input tensor with dimensions
                              batch size, sequence length and
                              number of features.

        Returns:
            torch.Tensor: Predicted RUL values for the input batch.
        """

        #### Retrieve the final recurrent output and pass it
        ##### through the fully connected layer.

        return self.fc(
            self.recurrent(x)[0][:, -1, :]
        )


# ==========================================================
##### SEQUENTIAL DATA GENERATION
# ==========================================================

def sequences(data, window=20):
    """
    Generate contiguous bearing degradation sequences.

    Creates overlapping time-series windows independently for
    each bearing. Sequences containing missing snapshot steps
    are excluded.

    Args:
        data (pandas.DataFrame): Preprocessed bearing observations.
        window (int): Number of observations per sequence.

    Returns:
        tuple:
            Input feature tensor.
            RUL target tensor.
            List of associated bearing identifiers.

    Raises:
        ValueError: If no contiguous sequences can be generated.
    """

    ##### Store the input sequences, target values and bearing IDs.

    x = []


    y = []


    ids = []

    ##### Generate sequences separately for each bearing.

    for bearing, g in data.groupby('bearing'):

       ### # Ensure chronological snapshot ordering.
        g = g.sort_values('snapshot')

        #### Extract vibration features and RUL targets.
        v = g[FEATURES].to_numpy()

        t = g.RUL.to_numpy()

        steps = g.snapshot.to_numpy()

       ### # Generate overlapping sequential windows.
        for i in range(len(g) - window + 1):

          ####  # Verify that consecutive observations have
            ##### consecutive snapshot indices.

            if np.all(

                np.diff(steps[i:i + window]) == 1

            ):


                x.append(

                    v[i:i + window]

                )
#
              ####  # Use the RUL value at the end of each window.
                y.append(
                    t[i + window - 1]
                )

                ids.append(bearing)

    ##### Reject datasets without valid contiguous sequences.


    if not x:


        raise ValueError(

            'No contiguous sequences'

        )

    #### Convert generated inputs and targets into PyTorch tensors.


    return (


        torch.tensor(

            np.array(x),

            dtype=torch.float32

        ),


        torch.tensor(

            y,

            dtype=torch.float32

        ).reshape(-1, 1),



        ids

    )


##### ==========================================================
##### REMAINING USEFUL LIFE MODEL TRAINING
# ==========================================================



def train_rul(data, epochs=10):

    """

    Train and compare LSTM and GRU bearing RUL prediction models.

    Selects learning trajectories from the FEMTO dataset,
    constructs chronological RUL targets and performs a
    bearing-disjoint training-testing split.

    Trained neural networks are compared against a median
    baseline using Mean Absolute Error and Root Mean Squared Error.

    Args:
        data (pandas.DataFrame): FEMTO bearing feature dataset.
        epochs (int): Number of training epochs for each model.

    Returns:
        None. Trained models, preprocessing configuration and
        experimental results are saved to local files.

    Raises:
        ValueError: If duplicate bearing snapshots are detected
                    or valid training sequences cannot be generated.

    Outputs:
        models/lstm.pt
        models/gru.pt
        models/rul_config.pkl
        results/rul_results.csv
        results/rul_predictions.csv
        results/training_history.csv

    Notes:
        RUL targets represent time remaining until each recorded
        bearing trajectory endpoint, assuming ten seconds between
        consecutive snapshots.
    """

    # ======================================================
####    # REPRODUCIBILITY AND DATA PREPROCESSING
    # ======================================================

    torch.manual_seed(42)

    ##### Preserve the original input dataset.
    data = data.copy()

    ##### Normalize dataset column names.


    data.columns = (


        data.columns

        .str.strip()

        .str.lower()
    )

   ### # Select learning trajectories from the horizontal sensor axis.


    data = data[


        (
            data.group
            .astype(str)
            .str.strip()
            .str.lower()
            == 'learning_set'
        )

        &

        (
            data.axis
            .astype(str)
            .str.strip()
            .str.upper()
            == 'H'
        )

    ].copy()

    ###### Convert snapshot indices and vibration features to numeric data.


    for col in ['snapshot'] + FEATURES:

        data[col] = pd.to_numeric(
            data[col],
            errors='coerce'
        )

    ##### Replace non-finite numeric values with missing values.

    data = (

        data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        .dropna(
            subset=['snapshot', 'bearing']
        )
    )

    # ======================================================
    ###### REMAINING USEFUL LIFE TARGET GENERATION
    # ======================================================

    ##### Calculate the remaining time to the recorded endpoint
    ##### for each bearing trajectory.


    data['RUL'] = (

        data.groupby('bearing')
        .snapshot
        .transform('max')

        - data.snapshot

    ) * 10

   #### # Remove observations with unavailable vibration features.
    data = data.dropna(
        subset=FEATURES
    )

   #### # Ensure that each bearing has unique snapshot indices.
    if data.duplicated(
        ['bearing', 'snapshot']
    ).any():

        raise ValueError(
            'Duplicate snapshots'
        )

    # ======================================================
   #### # BEARING-DISJOINT TRAIN-TEST SPLIT
    # ======================================================

   #### # Split bearing identifiers rather than individual observations.
   ## # This prevents the same bearing from appearing in both sets.

    train, test = train_test_split(


        data.bearing.unique(),
        test_size=.3,
        random_state=42
    )

    ##### Select the corresponding training and testing trajectories.


    tr = data[

        data.bearing.isin(train)

    ].copy()


    te = data[

        data.bearing.isin(test)

    ].copy()

    # ======================================================
   #### # FEATURE AND TARGET STANDARDIZATION
    # ======================================================

    #### Fit feature scaling parameters using training data only.


    scaler = StandardScaler().fit(

        tr[FEATURES]

    )

    tr[FEATURES] = scaler.transform(
        tr[FEATURES]
    )


    te[FEATURES] = scaler.transform(
        te[FEATURES]
    )

   #### # Normalize the RUL targets using the training maximum.


    scale = max(
        float(tr.RUL.max()),
        1
    )

    tr.RUL /= scale

    te.RUL /= scale

    # ======================================================
    ##### TRAINING AND TESTING SEQUENCES
    # ======================================================

    x, y, _ = sequences(tr)

    xt, yt, ids = sequences(te)

    #### Restore the original scale of testing targets.
    actual = yt.numpy().ravel() * scale

    ##### Establish a constant median baseline using training targets.

    predictions = {


        'Median Baseline': np.full(



            len(actual),



            np.median(y.numpy()) * scale

        )
    }

    # ======================================================
####    # PYTORCH DATA LOADER
    # ======================================================

    ##### Combine training inputs and targets into batches.


    loader = DataLoader(

        TensorDataset(x, y),

        batch_size=64,

        shuffle=True
    )

    ##### Store training loss values for both neural networks.
    history = []

    # ======================================================
    ##### LSTM AND GRU MODEL TRAINING
    # ======================================================

    for kind in ['LSTM', 'GRU']:

        ###### Initialize the selected recurrent architecture.
        model = RULModel(kind)

        ###### Configure the Adam optimizer.
        opt = torch.optim.Adam(

            model.parameters(),


            lr=.001

        )

        #### Train the model for the specified number of epochs.


        for epoch in range(epochs):

        ####    # Enable training mode.
            model.train()

            total = 0

            ##### Process each training batch.

            for xb, yb in loader:

            ####    # Clear gradients from the previous batch.

                opt.zero_grad()

                #### Calculate Mean Squared Error loss.

                loss = nn.functional.mse_loss(

                    model(xb),

                    yb
                )

                ##### Compute gradients through backpropagation.

                loss.backward()

                #### Limit gradient magnitude for training stability.

                nn.utils.clip_grad_norm_(


                    model.parameters(),


                    1
                )

               #### # Update the neural network parameters.

                opt.step()

                ##### Accumulate sample-weighted training loss.


                total += loss.item() * len(xb)

            #### Record the average training loss for this epoch.


            history.append(


                dict(

                    model=kind,

                    epoch=epoch + 1,

                    loss=total / len(x)

                )

            )

        # ==================================================
        ###### MODEL EVALUATION
        # ==================================================

        model.eval()

        ##### Disable gradient calculations during inference.

        with torch.no_grad():

            predictions[kind] = np.maximum(

                np.concatenate([

                    model(b).numpy().ravel()

                    for b in xt.split(256)

                ]) * scale,

                0
            )

        ##### Save the learned neural network parameters.

        torch.save(

            model.state_dict(),

            MODELS / f'{kind.lower()}.pt'
        )

    # ======================================================
    #### SAVE MODEL CONFIGURATION
    # ======================================================

    #### Store preprocessing information and bearing partitions
    ###### required for reproducible inference.


    joblib.dump(

        dict(


            scaler=scaler,

            scale=scale,

            features=FEATURES,

            train_bearings=train,
            test_bearings=test

        ),

        MODELS / 'rul_config.pkl'
    )

    # ======================================================
    ##### MODEL PERFORMANCE COMPARISON
    # ======================================================

    #### Compare the median baseline, LSTM and GRU predictions.


    pd.DataFrame([

        dict(

            Model=k,

            MAE=mean_absolute_error(
                actual,
                v
            ),

            RMSE=np.sqrt(

                mean_squared_error(
                    actual,
                    v
                )
            )
        )

        for k, v in predictions.items()

    ]).to_csv(

        RESULTS / 'rul_results.csv',

        index=False
    )

    # ======================================================
    ###### SAVE PREDICTIONS AND TRAINING HISTORY
    # ======================================================

    ###### Save actual and predicted RUL values by bearing.
    pd.DataFrame(

        dict(

            bearing=ids,

            actual=actual,

            **predictions
        )

    ).to_csv(

        RESULTS / 'rul_predictions.csv',

        index=False
    )

    ###### Save epoch-level training losses for both architectures.
    pd.DataFrame(history).to_csv(

        RESULTS / 'training_history.csv',

        index=False
    )