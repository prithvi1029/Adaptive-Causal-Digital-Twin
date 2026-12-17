"""
Multi-objective maintenance optimization module.

Project: Adaptive Causal Digital Twin
Course: AAI/CPE/EE 551 - Engineering Programming: Python

This module evaluates hypothetical maintenance interventions using
equipment health-state probabilities and illustrative causal equations.

NSGA-II is used to optimize three competing objectives:

    1. Minimize expected total maintenance and failure cost.
    2. Minimize expected equipment downtime.
    3. Maximize the remaining useful life proxy.

The optimization is subject to maintenance budget and failure-risk
constraints.

The intervention coefficients, costs, degradation levels and remaining
useful life proxy represent synthetic scenario assumptions rather than
empirically validated industrial maintenance effects.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from scipy.special import expit


# ==========================================================
# Maintenance strategy representation
# ==========================================================

@dataclass
class MaintenanceStrategy:
    """
    Represent a candidate maintenance strategy.

    Attributes
    ----------
    score : float
        Weighted and normalized compromise score.

    index : int
        Position of the strategy in the Pareto solution set.

    Notes
    -----
    Lower scores indicate more desirable maintenance strategies
    under the specified objective preferences.
    """

    score: float
    index: int

    def __lt__(self, other):
        """
        Compare maintenance strategies using compromise scores.

        Parameters
        ----------
        other : MaintenanceStrategy
            Maintenance strategy being compared.

        Returns
        -------
        bool
            True if this strategy has a lower compromise score.

        Notes
        -----
        Overloads the less-than operator, allowing Python's min()
        function to select the preferred maintenance strategy.
        """

        return self.score < other.score


# ==========================================================
# Maintenance optimization model
# ==========================================================

class MaintenanceOptimizer:
    """
    Perform constrained multi-objective maintenance optimization.

    The optimizer evaluates maintenance scenarios using a
    probabilistic representation of the current equipment state.

    Decision variables
    ------------------
    repair_intensity : float
        Normalized repair intensity between 0 and 1.

    load_reduction : float
        Fractional operating load reduction between 0 and 0.5.

    lubrication_improvement : float
        Normalized lubrication improvement between 0 and 1.

    Objectives
    ----------
    - Minimize expected total cost.
    - Minimize expected downtime.
    - Maximize the remaining useful life proxy.

    Constraints
    -----------
    - Maintenance cost must not exceed the available budget.
    - Expected failure risk must not exceed the specified limit.
    """

    def __init__(self, belief, budget=30, max_risk=0.35):
        """
        Initialize the maintenance optimizer.

        Parameters
        ----------
        belief : array-like
            Equipment health-state probabilities corresponding
            to low, medium and high degradation states.

        budget : float, optional
            Maximum permitted direct maintenance cost.

        max_risk : float, optional
            Maximum permitted expected failure probability.

        Notes
        -----
        The supplied belief values are normalized to sum to one.
        Valid, finite and nonnegative belief values with a positive
        sum are assumed by this implementation.
        """

        self.belief = np.asarray(belief, dtype=float)

        # Normalize the equipment health-state belief.
        self.belief /= self.belief.sum()

        self.budget = budget
        self.max_risk = max_risk

    # ======================================================
    # Maintenance intervention outcome calculation
    # ======================================================

    def outcomes(self, x):
        """
        Evaluate the expected outcomes of maintenance decisions.

        Parameters
        ----------
        x : array-like
            Maintenance decisions with three columns:

            - Repair intensity.
            - Operating load reduction.
            - Lubrication improvement.

        Returns
        -------
        numpy.ndarray
            Matrix containing six outcome measures:

            1. Expected total cost.
            2. Expected downtime in hours.
            3. Remaining useful life proxy in seconds.
            4. Expected failure probability.
            5. Direct maintenance cost.
            6. Expected degradation.

        Notes
        -----
        Outcomes are calculated using illustrative causal
        relationships and the current equipment-state probabilities.
        """

        # Support either one decision or multiple decisions.
        decisions = np.atleast_2d(x)

        repair, load_reduction, lubrication = decisions.T

        # --------------------------------------------------
        # Operating condition interventions
        # --------------------------------------------------

        current_load = 0.8

        new_load = current_load * (1 - load_reduction)

        load_change = new_load - current_load

        lubrication_change = 0.6 * lubrication

        # Temperature response to load and lubrication changes.
        temperature_change = (
            0.6 * load_change
            - 0.3 * lubrication_change
        )

        # --------------------------------------------------
        # Expected degradation after intervention
        # --------------------------------------------------

        degradation_levels = np.array([0.15, 0.5, 0.85])

        degradation_change = (
            0.35 * load_change
            + 0.4 * temperature_change
            - 0.2 * lubrication_change
            + 0.15 * new_load
            - 0.35 * repair
        )

        next_degradation = np.clip(
            degradation_levels[None, :]
            + degradation_change[:, None],
            0,
            1
        )

        # --------------------------------------------------
        # Failure probability and expected degradation
        # --------------------------------------------------

        conditional_risk = expit(
            -5 + 8 * next_degradation
        )

        # Average conditional risks over health-state uncertainty.
        failure_risk = conditional_risk @ self.belief

        expected_degradation = (
            next_degradation @ self.belief
        )

        # --------------------------------------------------
        # Economic outcome calculation
        # --------------------------------------------------

        maintenance_cost = (
            25 * repair
            + 15 * load_reduction
            + 8 * lubrication
        )

        total_cost = (
            maintenance_cost
            + 100 * failure_risk
        )

        # --------------------------------------------------
        # Expected equipment downtime
        # --------------------------------------------------

        downtime_hours = (
            4 * repair
            + 0.5 * lubrication
            + 12 * failure_risk
        )

        # --------------------------------------------------
        # Remaining useful life proxy
        # --------------------------------------------------

        rul_proxy_seconds = (
            20000 * (1 - expected_degradation)
        )

        # Return the six outcomes in their established order.
        return np.column_stack([
            total_cost,
            downtime_hours,
            rul_proxy_seconds,
            failure_risk,
            maintenance_cost,
            expected_degradation
        ])

    # ======================================================
    # NSGA-II multi-objective optimization
    # ======================================================

    def optimize(self, generations=150):
        """
        Generate Pareto-optimal maintenance alternatives.

        Parameters
        ----------
        generations : int, optional
            Number of NSGA-II optimization generations.

        Returns
        -------
        tuple
            A pandas DataFrame containing Pareto solutions and
            a dictionary representing the preferred strategy.

        Raises
        ------
        ValueError
            If no feasible maintenance scenario is found.

        Notes
        -----
        NSGA-II minimizes all objective functions. The remaining
        useful life objective is therefore negated.

        A weighted normalized compromise score is used to select
        one maintenance strategy from the Pareto solution set.
        """

        from pymoo.core.problem import Problem
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.optimize import minimize

        # Provide the nested optimization problem with access
        # to the current maintenance optimizer.
        parent = self

        class ProblemImpl(Problem):
            """
            Define the constrained maintenance optimization problem.

            Inherits the pymoo Problem class and implements
            the evaluation of objective functions and constraints.
            """

            def __init__(self):
                """
                Configure decision bounds, objectives and constraints.

                Decision bounds:
                    Repair intensity: 0 to 1.
                    Load reduction: 0 to 0.5.
                    Lubrication improvement: 0 to 1.
                """

                super().__init__(
                    n_var=3,
                    n_obj=3,
                    n_ieq_constr=2,
                    xl=np.zeros(3),
                    xu=np.array([1, 0.5, 1])
                )

            def _evaluate(self, x, out, *args, **kwargs):
                """
                Evaluate maintenance objectives and constraints.

                Parameters
                ----------
                x : numpy.ndarray
                    Population of candidate maintenance decisions.

                out : dict
                    Dictionary populated with objective values
                    under F and constraint violations under G.

                *args, **kwargs
                    Additional arguments provided by pymoo.
                """

                outcomes = parent.outcomes(x)

                # Minimize total cost, downtime and negative RUL.
                out["F"] = outcomes[:, :3] * [1, 1, -1]

                # Feasible solutions satisfy both constraints <= 0.
                out["G"] = np.column_stack([
                    outcomes[:, 4] - parent.budget,
                    outcomes[:, 3] - parent.max_risk
                ])

        # --------------------------------------------------
        # Execute the NSGA-II optimization algorithm
        # --------------------------------------------------

        problem = ProblemImpl()

        algorithm = NSGA2(
            pop_size=100,
            eliminate_duplicates=True
        )

        result = minimize(
            problem,
            algorithm,
            ("n_gen", generations),
            seed=42,
            verbose=False
        )

        if result.X is None:
            raise ValueError(
                "No feasible maintenance scenario"
            )

        # --------------------------------------------------
        # Evaluate the Pareto-optimal maintenance decisions
        # --------------------------------------------------

        pareto_decisions = np.atleast_2d(result.X)

        pareto_outcomes = self.outcomes(
            pareto_decisions
        )

        objective_values = (
            pareto_outcomes[:, :3] * [1, 1, -1]
        )

        # Normalize objective values to comparable scales.
        objective_minimum = objective_values.min(axis=0)

        objective_range = np.maximum(
            np.ptp(objective_values, axis=0),
            1e-10
        )

        normalized_objectives = (
            objective_values - objective_minimum
        ) / objective_range

        # Illustrative stakeholder preferences:
        # Cost = 40%, downtime = 30%, RUL = 30%.
        objective_weights = np.array([0.4, 0.3, 0.3])

        scores = (
            normalized_objectives @ objective_weights
        )

        # --------------------------------------------------
        # Construct the maintenance results table
        # --------------------------------------------------

        pareto_results = pd.DataFrame(
            np.column_stack([
                pareto_decisions,
                pareto_outcomes,
                scores
            ]),
            columns=[
                "repair_intensity",
                "load_reduction",
                "lubrication_improvement",
                "total_cost",
                "downtime_hours",
                "rul_proxy_seconds",
                "failure_risk",
                "maintenance_cost",
                "expected_degradation",
                "score"
            ]
        )

        # Select the lowest-scoring strategy using __lt__().
        best_strategy = min(
            MaintenanceStrategy(score, index)
            for index, score in enumerate(scores)
        )

        recommendation = (
            pareto_results
            .iloc[best_strategy.index]
            .to_dict()
        )

        return pareto_results, recommendation