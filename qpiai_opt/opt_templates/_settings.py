"""Default platform solver settings of the templates."""

from ..opt_solvers.milp.models import MILPSolverConfig

# On 17 QUBO templates, 30000 or 50000 evaluations gave no significant gain over 10000
# (paired sign test) at 1.5 to 2 times the time.
_QUBO = {
    "max_evaluations": 10000,
    "solver_config": {
        "start_temperature": 1.4,
        "minimum_temperature": 1e-6,
        "single_trial_temp_iter": 1000,
        "flip_prob": 0.32,
        "sub_iterations": 1,
        "single_trial_sub_iterations": 6,
    },
}
# On all 11 templates with a native HUBO form, 1000 short anneals matched or beat 100 long
# ones of the same total sweeps in the same time; the platform caps num_reads below 2000.
_HUBO = {"solver_config": {"num_reads": 1000, "num_sweeps": 100}}
_MILP = {"time_limit": 300.0, "mip_rel_gap": 1e-4}


def platform_settings(template, formulation, model):
    """Return the platform settings for one model of a template."""

    if formulation == "QUBO":
        return {"max_evaluations": _QUBO["max_evaluations"], "solver_config": dict(_QUBO["solver_config"])}
    if formulation == "HUBO":
        return {"solver_config": dict(_HUBO["solver_config"])}
    return {"config": MILPSolverConfig(**_MILP)}
