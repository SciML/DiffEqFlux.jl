"""
    multiple_shoot(p, ode_data, tsteps, prob, loss_function,
        [continuity_loss = _default_continuity_loss], solver, group_size;
        continuity_term = 100, kwargs...)

Returns a total loss after trying a 'Direct multiple shooting' on ODE data and an array of
predictions from each of the groups (smaller intervals). In Direct Multiple Shooting, the
Neural Network divides the interval into smaller intervals and solves for them separately.
The default continuity term is 100, implying any losses arising from the non-continuity
of 2 different groups will be scaled by 100.

# Arguments

  - `p`: The parameters of the Neural Network to be trained.
  - `ode_data`: Original Data to be modelled.
  - `tsteps`: Timesteps on which ode_data was calculated.
  - `prob`: ODE problem that the Neural Network attempts to solve.
  - `loss_function`: Any arbitrary function to calculate loss.
  - `continuity_loss`: Function that takes states ``\\hat{u}_{end}`` of group ``k`` and
    ``u_{0}`` of group ``k+1`` as input and calculates prediction continuity loss between
    them. If no custom `continuity_loss` is specified, `sum(abs, û_end - u_0)` is used.
  - `solver`: ODE Solver algorithm.
  - `group_size`: The group size achieved after splitting the ode_data into equal sizes.
  - `continuity_term`: Weight term to ensure continuity of predictions throughout
    different groups.
  - `kwargs`: Additional arguments splatted to the ODE solver. Refer to the
    [Local Sensitivity Analysis](https://docs.sciml.ai/SciMLSensitivity/stable/) and
    [Common Solver Arguments](https://docs.sciml.ai/DiffEqDocs/stable/basics/common_solver_opts/)
    documentation for more details.

# Returns

  - `loss`: Total data-fitting and continuity-penalty loss. Returns `Inf` if any
    group solve does not have a successful retcode.
  - `group_predictions`: Array of predictions, one entry per shooting group.

# Examples

```julia
using DiffEqFlux, OrdinaryDiffEq, SciMLBase

f(u, p, t) = p .* u
prob = ODEProblem(f, [1.0], (0.0, 1.0), [1.0])
tsteps = range(0, 1; length = 6)
ode_data = reduce(hcat, ([exp(t)] for t in tsteps))
loss_function(u, û) = sum(abs2, u .- û)

loss, predictions = multiple_shoot(
    [1.0], ode_data, tsteps, prob, loss_function, Tsit5(), 3; abstol = 1e-8)
```

!!! note

    The parameter 'continuity_term' should be a relatively big number to enforce a large penalty
    whenever the last point of any group doesn't coincide with the first point of next group.
"""
function multiple_shoot(
        p, ode_data, tsteps, prob::ODEProblem, loss_function::F,
        continuity_loss::C, solver::SciMLBase.AbstractODEAlgorithm,
        group_size::Integer; continuity_term::Real = 100, kwargs...
    ) where {F, C}
    datasize = size(ode_data, ndims(ode_data))
    griddims = ntuple(_ -> Colon(), ndims(ode_data) - 1)

    if group_size < 2 || group_size > datasize
        throw(DomainError(group_size, "group_size can't be < 2 or > number of data points"))
    end

    # Get ranges that partition data to groups of size group_size
    ranges = group_ranges(datasize, group_size)

    # Multiple shooting predictions
    sols = [
        solve(
            remake(
                prob; p, tspan = (tsteps[first(rg)], tsteps[last(rg)]),
                u0 = ode_data[griddims..., first(rg)]
            ),
            solver;
            saveat = tsteps[rg],
            kwargs...
        ) for rg in ranges
    ]
    group_predictions = Array.(sols)

    # Abort and return infinite loss if one of the integrations failed
    retcodes = [sol.retcode for sol in sols]
    loss = if all(SciMLBase.successful_retcode, retcodes)
        _multiple_shoot_single_loss(
            ode_data, griddims, ranges, group_predictions, loss_function,
            continuity_loss, continuity_term
        )
    else
        Inf
    end

    return loss, group_predictions
end

function _multiple_shoot_single_loss(
        ode_data, griddims, ranges, group_predictions, loss_function,
        continuity_loss, continuity_term
    )
    first_range = first(ranges)
    first_data = ode_data[griddims..., first_range]
    first_prediction = group_predictions[1][griddims..., :]
    loss = 0 + loss_function(first_data, first_prediction)
    for i in 2:length(ranges)
        rg = ranges[i]
        u = ode_data[griddims..., rg]
        û = group_predictions[i][griddims..., :]
        loss += loss_function(u, û)

        # Ensure continuity between last state in previous prediction
        # and current initial condition in ode_data
        loss += continuity_term * continuity_loss(group_predictions[i - 1][griddims..., end], u[griddims..., 1])
    end

    return loss
end

function multiple_shoot(
        p, ode_data, tsteps, prob::ODEProblem, loss_function::F,
        solver::SciMLBase.AbstractODEAlgorithm, group_size::Integer; kwargs...
    ) where {F}
    return multiple_shoot(
        p, ode_data, tsteps, prob, loss_function,
        _default_continuity_loss, solver, group_size; kwargs...
    )
end

"""
    multiple_shoot(p, ode_data, tsteps, ensembleprob, ensemblealg, loss_function,
        [continuity_loss = _default_continuity_loss], solver, group_size;
        continuity_term = 100, kwargs...)

Returns a total loss after trying a 'Direct multiple shooting' on ODE data and an array of
predictions from each of the groups (smaller intervals). In Direct Multiple Shooting, the
Neural Network divides the interval into smaller intervals and solves for them separately.
The default continuity term is 100, implying any losses arising from the non-continuity
of 2 different groups will be scaled by 100.

# Arguments

  - `p`: The parameters of the Neural Network to be trained.
  - `ode_data`: Original Data to be modelled.
  - `tsteps`: Timesteps on which ode_data was calculated.
  - `ensemble_prob`: Ensemble problem that the Neural Network attempts to solve.
  - `ensemble_alg`: Ensemble algorithm, e.g. `EnsembleThreads()`.
  - `prob`: ODE problem that the Neural Network attempts to solve.
  - `loss_function`: Any arbitrary function to calculate loss.
  - `continuity_loss`: Function that takes states ``\\hat{u}_{end}`` of group ``k`` and
    ``u_{0}`` of group ``k+1`` as input and calculates prediction continuity loss between
    them. If no custom `continuity_loss` is specified, `sum(abs, û_end - u_0)` is used.
  - `solver`: ODE Solver algorithm.
  - `group_size`: The group size achieved after splitting the ode_data into equal sizes.
  - `continuity_term`: Weight term to ensure continuity of predictions throughout different groups.
  - `kwargs`: Additional arguments splatted to the ODE solver. Refer to the
    [Local Sensitivity Analysis](https://docs.sciml.ai/SciMLSensitivity/stable/) and
    [Common Solver Arguments](https://docs.sciml.ai/DiffEqDocs/stable/basics/common_solver_opts/) documentation for more details.

# Returns

  - `loss`: Total data-fitting and continuity-penalty loss. Returns `Inf` if any
    ensemble group solve reports non-convergence.
  - `group_predictions`: Array of ensemble predictions, one entry per shooting group.

# Examples

```julia
using DiffEqFlux, OrdinaryDiffEq, SciMLBase

f(u, p, t) = p .* u
prob = ODEProblem(f, [1.0], (0.0, 1.0), [1.0])
ensembleprob = EnsembleProblem(prob)
tsteps = range(0, 1; length = 6)
ode_data = reshape([exp(t) for t in tsteps], 1, :, 1)
loss_function(u, û) = sum(abs2, u .- û)

loss, predictions = multiple_shoot(
    [1.0], ode_data, tsteps, ensembleprob, EnsembleSerial(),
    loss_function, Tsit5(), 3; trajectories = 1, abstol = 1e-8)
```

!!! note

    The parameter 'continuity_term' should be a relatively big number to enforce a large penalty
    whenever the last point of any group doesn't coincide with the first point of next group.
"""
function multiple_shoot(
        p, ode_data, tsteps, ensembleprob::EnsembleProblem,
        ensemblealg::SciMLBase.BasicEnsembleAlgorithm, loss_function::F,
        continuity_loss::C, solver::SciMLBase.AbstractODEAlgorithm,
        group_size::Integer; continuity_term::Real = 100, kwargs...
    ) where {F, C}
    ntraj = size(ode_data, ndims(ode_data))
    datasize = size(ode_data, ndims(ode_data) - 1)
    griddims = ntuple(_ -> Colon(), ndims(ode_data) - 2)
    prob = ensembleprob.prob

    if group_size < 2 || group_size > datasize
        throw(DomainError(group_size, "group_size can't be < 2 or > number of data points"))
    end

    @assert ndims(ode_data) >= 3 "ode_data must have at least three dimension: `size(ode_data) = (problem_dimension,length(tsteps),trajectories)"
    @assert datasize == length(tsteps)
    @assert ntraj == kwargs[:trajectories]

    # Get ranges that partition data to groups of size group_size
    ranges = group_ranges(datasize, group_size)

    # Multiple shooting predictions by using map we avoid mutating an array
    sols = map(
        rg -> begin
            newprob = remake(prob; p = p, tspan = (tsteps[first(rg)], tsteps[last(rg)]))
            function prob_func(prob, ctx)
                return remake(prob; u0 = ode_data[griddims..., first(rg), ctx.sim_id])
            end
            newensembleprob = EnsembleProblem(
                newprob; prob_func,
                output_func = ensembleprob.output_func,
                reduction = ensembleprob.reduction,
                u_init = ensembleprob.u_init,
                safetycopy = ensembleprob.safetycopy
            )
            solve(newensembleprob, solver, ensemblealg; saveat = tsteps[rg], kwargs...)
        end,
        ranges
    )
    group_predictions = Array.(sols)

    # Abort and return infinite loss if one of the integrations did not converge?
    convergeds = [sol.converged for sol in sols]
    any(.!convergeds) && return Inf, group_predictions

    # Calculate multiple shooting loss
    loss = 0
    for (i, rg) in enumerate(ranges)
        û = group_predictions[i]
        u = ode_data[griddims..., rg, :] # trajectories are at dims 3
        # just summing up losses for all trajectories
        # but other alternatives might be considered

        loss += loss_function(u, û)

        if i > 1
            # Ensure continuity between last state in previous prediction
            # and current initial condition in ode_data
            loss += continuity_term * continuity_loss(group_predictions[i - 1][griddims..., end, :], u[griddims..., 1, :])
        end
    end

    return loss, group_predictions
end

function multiple_shoot(
        p, ode_data, tsteps, ensembleprob::EnsembleProblem,
        ensemblealg::SciMLBase.BasicEnsembleAlgorithm, loss_function::F,
        solver::SciMLBase.AbstractODEAlgorithm, group_size::Integer;
        continuity_term::Real = 100, kwargs...
    ) where {F}
    return multiple_shoot(
        p, ode_data, tsteps, ensembleprob, ensemblealg, loss_function,
        _default_continuity_loss, solver, group_size; continuity_term, kwargs...
    )
end

"""
    group_ranges(datasize, groupsize)

Get ranges that partition data of length `datasize` in groups of `groupsize` observations.
If the data isn't perfectly dividable by `groupsize`, the last group contains
the reminding observations.

# Arguments

  - `datasize`: amount of data points to be partitioned.
  - `groupsize`: maximum amount of observations in each group.

# Returns

A vector of overlapping `UnitRange{Int}` values. Adjacent ranges share one index so
the last prediction from group `k` can be compared to the first point in group `k + 1`.

# Examples

```julia-repl
julia> group_ranges(10, 5)
3-element Vector{UnitRange{Int64}}:
 1:5
 5:9
 9:10
```
"""
function group_ranges(datasize::Integer, groupsize::Integer)
    2 ≤ groupsize ≤ datasize || throw(
        DomainError(
            groupsize,
            "datasize must be positive and groupsize must to be within [2, datasize]"
        )
    )
    return [i:min(datasize, i + groupsize - 1) for i in 1:(groupsize - 1):(datasize - 1)]
end

# Default ontinuity loss between last state in previous prediction
# and current initial condition in ode_data
_default_continuity_loss(û_end, u_0) = sum(abs, û_end - u_0)
