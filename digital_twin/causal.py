"""
Causal inference module for the Adaptive Causal Digital Twin.

Generates synthetic equipment degradation data using a structural
causal model, estimates maintenance treatment effects using DoWhy,
evaluates intervention scenarios and performs counterfactual analysis.

All causal outcomes are based on simulated assumptions rather than
validated industrial maintenance experiments.
"""

import numpy as np
import pandas as pd
import networkx as nx

from scipy.special import expit

from .config import RESULTS, MODELS


def causal_experiment(n=10000):
    """
    Perform a synthetic causal equipment degradation experiment.

    Generates simulated equipment observations, constructs a causal
    graph, estimates maintenance effects and compares alternative
    interventions.

    Args:
        n (int): Number of synthetic equipment observations.

    Outputs:
        Synthetic causal dataset.
        Estimated and simulated causal treatment effects.
        Intervention ranking.
        Counterfactual maintenance comparison.
        Causal graph and refutation results.

    Notes:
        Equipment degradation, failure probabilities and remaining
        useful life proxies are based on illustrative assumptions.
    """

    from dowhy import CausalModel

    # ==========================================================
    ##### SYNTHETIC EQUIPMENT DATA GENERATION
    # ==========================================================

    # Use a fixed random seed for reproducible simulation.
    rng = np.random.default_rng(42)

    load = rng.random(n)
    lub = rng.random(n)

    #### Generate independent noise for the structural equations.
    tn = rng.normal(0, .05, n)
    dn = rng.normal(0, .08, n)
    noise = rng.normal(0, .06, n)

    #### Model temperature as a function of load and lubrication.
    temp = .3 + .6 * load - .3 * lub + tn

    #### Keep the degradation indicator between zero and one.
    
    
    deg = np.clip(
        .15 + .35 * load + .4 * temp - .2 * lub + dn,
        0,
        1
    )

    ##### Generate noisy vibration measurements.
    vibration = deg + rng.normal(0, .05, n)

    #### Maintenance assignment depends on the operating load and
    #### existing degradation, introducing confounding.
    
    maint = rng.binomial(
        1,
        expit(-2 + 3 * deg + 1.2 * load)
    )

    # ==========================================================
    ##### EQUIPMENT DEGRADATION TRANSITION
    # ==========================================================

    def next_deg(m):
        """
        
        Calculate subsequent equipment degradation.

        Args:
            m: Maintenance intervention indicator, where zero
               represents no maintenance and one represents maintenance.
               An array of maintenance indicators is also supported.

        Returns:
            NumPy array of simulated subsequent degradation values
            bounded between zero and one.
        """

        return np.clip(
            deg + .15 * load - .35 * m + noise,
            0,
            1
        )

    #### Calculate observed degradation after maintenance assignment.
    nxt = next_deg(maint)

    ##### Convert degradation into simulated failure probabilities.
    risk = expit(-5 + 8 * nxt)

    ##### Generate binary failure outcomes.
    failure = rng.binomial(1, risk)

    # ==========================================================
    ##### CAUSAL DATASET
    # ==========================================================

    #### Combine simulated variables into a tabular dataset.
    
    data = pd.DataFrame(
        dict(
            Load=load,
            Lubrication=lub,
            Temperature=temp,
            Degradation=deg,
            Vibration=vibration,
            Maintenance=maint,
            Next_Degradation=nxt,
            Failure=failure,
            RUL=20000 * (1 - nxt)
        )
    )

    # ==========================================================
    ##### DIRECTED ACYCLIC CAUSAL GRAPH
    # ==========================================================

    #### Define the assumed causal relationships between variables.
    
    dag = nx.DiGraph([
        ('Load', 'Temperature'),
        ('Lubrication', 'Temperature'),
        ('Load', 'Degradation'),
        ('Temperature', 'Degradation'),
        ('Lubrication', 'Degradation'),
        ('Degradation', 'Vibration'),
        ('Degradation', 'Maintenance'),
        ('Load', 'Maintenance'),
        ('Degradation', 'Next_Degradation'),
        ('Load', 'Next_Degradation'),
        ('Maintenance', 'Next_Degradation'),
        ('Next_Degradation', 'Failure'),
        ('Next_Degradation', 'RUL')
    ])

    ###### Save the causal graph for subsequent analysis.
    nx.write_graphml(
        dag,
        MODELS / 'causal_graph.graphml'
    )

    # ==========================================================
    ##### SIMULATED CAUSAL TREATMENT EFFECTS
    # ==========================================================

    ##### Evaluate the same simulated units under both treatments.
    a = next_deg(0)
    b = next_deg(1)

    ##### Compute the known treatment effects under the simulation.
    true = [
        np.mean(b - a),
        np.mean(
            expit(-5 + 8 * b) - expit(-5 + 8 * a)
        ),
        np.mean(20000 * (a - b))
    ]

    rows = []

    # ==========================================================
   #### # CAUSAL EFFECT ESTIMATION USING DOWHY
    # ==========================================================

   ### # Estimate maintenance effects on the three selected outcomes.
    for outcome, truth in zip(
        ['Next_Degradation', 'Failure', 'RUL'],
        true
    ):

        model = CausalModel(
            data=data,
            treatment='Maintenance',
            outcome=outcome,
            graph=dag
        )

      ####  # Identify the causal effect using the assumed graph.
        estimand = model.identify_effect()

       #### # Estimate the average treatment effect.
        effect = model.estimate_effect(
            estimand,
            method_name='backdoor.linear_regression',
            target_units='ate'
        )

        #### Compare the estimated effect with the simulated effect.
        rows.append(
            dict(
                outcome=outcome,
                estimate=float(effect.value),
                true_simulated_effect=truth
            )
        )

        # ======================================================
        #### CAUSAL REFUTATION TESTS
        # ======================================================

        if outcome == 'Next_Degradation':

           #### # Assess sensitivity using the selected refutation methods.
            for method in [
                'random_common_cause',
                'placebo_treatment_refuter'
            ]:

                ref = model.refute_estimate(
                    estimand,
                    effect,
                    method_name=method,
                    num_simulations=10
                )
#
 ###               # Save the refutation output as a text file.
                (RESULTS / f'{method}.txt').write_text(str(ref))

    # ==========================================================
    #### CAUSAL INTERVENTION ANALYSIS
    # ==========================================================

    def intervene(l, u, cooling=0):
        """
        Simulate degradation under modified operating conditions.

        Args:
            l: Equipment load values.
            u: Lubrication values.
            cooling (float): Reduction applied to the temperature
                             structural equation.

        Returns:
            NumPy array of degradation values under the intervention.

        Notes:
            Reuses the original temperature and degradation noise
            to compare matched simulated scenarios.
        """

        return np.clip(
            .15
            + .35 * l
            + .4 * (.3 + .6 * l - .3 * u + tn - cooling)
            - .2 * u
            + dn,
            0,
            1
        )

    ##### Compare three operating-condition interventions.
    ranking = pd.DataFrame([
        dict(
            intervention=k,
            reduction=float(np.mean(deg - v))
        )
        for k, v in [
            (
                'Reduce load 50%',
                intervene(load * .5, lub)
            ),
            (
                'Improve lubrication',
                intervene(load, np.ones(n))
            ),
            (
                'Reduce temperature',
                intervene(load, lub, .2)
            )
        ]
    ]).sort_values(
        'reduction',
        ascending=False
    )

    # ==========================================================
    ##### COUNTERFACTUAL MAINTENANCE ANALYSIS
    # ==========================================================

    #### Select the simulated unit with maximum degradation
   #### # under the no-maintenance scenario.
    i = np.argmax(a)

    ##### Compare the same equipment unit with and without maintenance.
    counter = pd.DataFrame([
        dict(
            scenario=k,
            degradation=v,
            failure_risk=expit(-5 + 8 * v),
            rul_proxy=20000 * (1 - v)
        )
        for k, v in [
            ('No maintenance', a[i]),
            ('Maintenance', b[i])
        ]
    ])

    # ==========================================================
    #### SAVE EXPERIMENTAL RESULTS
    # ==========================================================

    ####### Export datasets and analysis results for the dashboard.
    for name, df in [
        ('synthetic_causal_data', data),
        ('causal_effect_results', pd.DataFrame(rows)),
        ('causal_root_cause_results', ranking),
        ('counterfactual_results', counter)
    ]:

        df.to_csv(
            RESULTS / f'{name}.csv',
            index=False
        )