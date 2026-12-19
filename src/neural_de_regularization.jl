@concrete struct TimeConditionedNeuralODE <: NeuralDELayer
    model <: AbstractLuxLayer
    tspan
    args
    kwargs
end

(n::TimeConditionedNeuralODE)(x, p, st) = solve_time_conditioned_neuralode(n, x, p, st)

neuralode_input(::Val{false}, u, t) = u
neuralode_input(::Val{true}, u, t) = (u, t)

function neuralode_function(model, time_conditioned::Val{T}) where {T}
    dudt(u, p, t) = model(neuralode_input(time_conditioned, u, t), p)
    return T ? ODEFunction{false}(dudt) : ODEFunction{false}(dudt; tgrad = basic_tgrad)
end

function solve_neuralode_rhs(n, x, p, model, kwargs, time_conditioned)
    prob = ODEProblem{false}(neuralode_function(model, time_conditioned), x, n.tspan, p)
    return solve(
        prob, n.args...;
        sensealg = InterpolatingAdjoint(; autojacvec = ZygoteVJP()), kwargs...
    )
end

function solve_time_conditioned_neuralode(n, x, p, st)
    model = StatefulLuxLayer{fixed_state_type(n.model)}(n.model, nothing, st)
    sol = solve_neuralode_rhs(n, x, p, model, n.kwargs, Val(true))
    return sol, model.st
end

@concrete struct RegularizedNeuralODE{R, TimeConditioned} <: NeuralDELayer
    model <: AbstractLuxLayer
    tspan
    args
    kwargs
end

LuxCore.preserves_state_type(::Union{RegularizedNeuralODE{:biased}, RegularizedNeuralODE{:unbiased}}) = false

function regularized_neuralode(model, tspan, regularize, time_conditioned, args, kwargs)
    regularize in (:none, :unbiased, :biased) ||
        throw(
        ArgumentError(
            "regularize must be one of (:none, :unbiased, :biased), " *
                "or `nothing` to use the ordinary NeuralODE."
        )
    )
    return RegularizedNeuralODE{regularize, time_conditioned}(model, tspan, args, kwargs)
end

owned_regularization_rng(rng::AbstractRNG) = Lux.replicate(rng)
owned_regularization_rng(rng::Random.TaskLocalRNG) = copy(rng)

function LuxCore.initialstates(rng::AbstractRNG, n::RegularizedNeuralODE)
    model_rng = owned_regularization_rng(rng)
    return (;
        model = LuxCore.initialstates(model_rng, n.model),
        nfe = -1,
        reg_val = 0.0f0,
        rng = owned_regularization_rng(model_rng),
        training = Val(true),
    )
end

function error_estimate_regularization end

function check_regularization_algorithm(alg)
    throw(ArgumentError("NeuralODE local regularization requires Tsit5()."))
end

stateless_rhs(state) = false
stateless_rhs(state::NamedTuple) = all(stateless_rhs, values(state))

function check_stateless_rhs(state)
    return stateless_rhs(state) ||
        throw(ArgumentError("NeuralODE local regularization requires a stateless Lux RHS."))
end

mutable struct ReservoirState{R}
    rng::R
    count::Int
    stop::Union{Nothing, Number}
    sample::Union{Nothing, Tuple{Number, Any}}
end

function (reservoir::ReservoirState)(integrator)
    reservoir.stop = integrator.t
    reservoir.count += 1
    if reservoir.count == 1 || rand(reservoir.rng, 1:reservoir.count) == 1
        reservoir.sample = (integrator.tprev, copy(integrator.uprev))
    end
    return nothing
end

function regularization_callback(mode, rng)
    observer = regularization_observer(mode, rng)
    function observe(u, t, integrator)
        # A true discrete condition triggers solver save bookkeeping before the affect.
        # Store only the sample here so user callbacks control their own save positions.
        t != integrator.tprev && observer(integrator)
        return false
    end
    callback = SciMLBase.DiscreteCallback(
        observe, identity;
        save_positions = (false, false),
    )
    return observer, callback
end

regularization_observer(::Val{:biased}, rng) = ReservoirState(rng, 0, nothing, nothing)

mutable struct UnbiasedSample{R}
    rng::R
    start::Union{Nothing, Number}
    stop::Union{Nothing, Number}
    sample::Union{Nothing, Tuple{Number, Any}}
end

regularization_observer(::Val{:unbiased}, rng) = UnbiasedSample(rng, nothing, nothing, nothing)

function (observer::UnbiasedSample)(integrator)
    (; t, tprev, tdir) = integrator
    t0 = something(observer.start, tprev)
    observer.start = t0
    observer.stop = t
    # Retain the old uniform sample unless the new draw lies in the latest step.
    # This gives the new segment probability proportional to its duration.
    treg = t0 + rand(observer.rng, typeof(t)) * (t - t0)
    if tdir * (treg - tprev) >= 0
        # Rounding to the endpoint would leave no room for a local step.
        treg == t && (treg = tdir > 0 ? prevfloat(t) : nextfloat(t))
        observer.sample = (treg, copy(integrator(treg)))
    end
    return nothing
end

function init_regularization_probe(prob, args; kwargs...)
    integrator_ref = Ref{SciMLBase.DEIntegrator}()
    stage_dt = Ref{Number}()
    isoutofdomain = get(kwargs, :isoutofdomain, Returns(false))
    function record_trial_size(u, p, t)
        # The domain check runs after the stages, before the solver can restore its proposal.
        # Each retry overwrites this value, leaving the accepted trial's stage size.
        stage_dt[] = integrator_ref[].dt
        return isoutofdomain(u, p, t)
    end
    integrator = SciMLBase.init(prob, args...; kwargs..., isoutofdomain = record_trial_size)
    integrator_ref[] = integrator
    return integrator, stage_dt
end

function local_regularization_from_state(n, model, p, tspan, ureg, time_conditioned)
    integrator, stage_dt = CRC.@ignore_derivatives begin
        # The probe starts at a private sample and needs only solver step options.
        kws = NamedTuple(
            filter(pairs(n.kwargs)) do (key, _)
                return key ∉ (
                    :callback, :callback_adj, :sensealg, :tspan, :tstops, :d_discontinuities,
                    :u0, :p,
                    :saveat, :save_idxs, :save_on, :save_start, :save_end, :save_everystep,
                    :save_discretes, :dense, :calck, :advance_to_tstop, :stop_at_next_tstop,
                )
            end
        )
        prob = ODEProblem{false}(neuralode_function(model, time_conditioned), ureg, tspan, p)
        init_regularization_probe(
            prob, n.args; kws..., save_on = false, dense = false,
            advance_to_tstop = false, stop_at_next_tstop = false
        )
    end
    return error_estimate_regularization(integrator, p, stage_dt)
end

function solve_regularized_trajectory(n, x, p, model, kwargs, time_conditioned)
    return solve_neuralode_rhs(n, x, p, model, kwargs, time_conditioned)
end

function CRC.rrule(
        config::CRC.RuleConfig{>:CRC.HasReverseMode}, ::typeof(solve_regularized_trajectory),
        n, x, p::NamedTuple, model, kwargs, time_conditioned
    )
    sensealg = get(kwargs, :sensealg, nothing)
    if sensealg !== nothing && SciMLSensitivity.supports_functor_params(sensealg)
        return CRC.rrule_via_ad(
            config, solve_neuralode_rhs, n, x, p, model, kwargs, time_conditioned
        )
    end

    # A penalty-only loss uses the sample as a constant and does not need the trajectory adjoint.
    sol = solve_regularized_trajectory(n, x, p, model, kwargs, time_conditioned)
    function trajectory_pullback(Δ)
        CRC.unthunk(Δ) isa CRC.AbstractZero || throw(
            ArgumentError(
                "Differentiating the NeuralODE trajectory with NamedTuple parameters requires " *
                    "ComponentArray parameters or a compatible sensealg, such as " *
                    "GaussAdjoint(; autojacvec = ZygoteVJP())."
            )
        )
        return ntuple(_ -> CRC.NoTangent(), 7)
    end
    return sol, trajectory_pullback
end

function solve_without_regularization(n, x, p, st, ::Val{T}) where {T}
    sol, model_st = if T
        solve_time_conditioned_neuralode(n, x, p, st.model)
    else
        NeuralODE(n.model, n.tspan, n.args, n.kwargs)(x, p, st.model)
    end
    return sol, (; model = model_st, nfe = sol.stats.nf, reg_val = 0.0f0, st.rng, st.training)
end

function (n::RegularizedNeuralODE{:none, T})(x, p, st) where {T}
    return solve_without_regularization(n, x, p, st, Val(T))
end

function (n::RegularizedNeuralODE{R, T})(x, p, st) where {R, T}
    st.training === Val(true) || return solve_without_regularization(n, x, p, st, Val(T))
    CRC.@ignore_derivatives begin
        get(n.kwargs, :adaptive, true) ||
            throw(ArgumentError("NeuralODE local regularization requires adaptive=true."))
        check_regularization_algorithm(get(n.args, 1, nothing))
        check_stateless_rhs(st.model)
        # For unit-bearing numbers, only oneunit retains the units.
        state_type = eltype(get(n.kwargs, :u0, x))
        if isconcretetype(state_type) && state_type <: Number &&
                typeof(oneunit(state_type)) !== typeof(one(state_type))
            throw(ArgumentError("NeuralODE local regularization does not support unit-bearing states."))
        end
    end
    function model(input, p)
        y, state = LuxCore.apply(n.model, input, p, st.model)
        CRC.@ignore_derivatives check_stateless_rhs(state)
        return y
    end
    # Resolve the parameter override before either solve so they share the same AD input.
    effective_p = something(get(n.kwargs, :p, nothing), Some(p))
    rng = owned_regularization_rng(st.rng)
    observer, solve_kwargs, no_saved_states = CRC.@ignore_derivatives begin
        observer, callback = regularization_callback(Val(R), rng)
        user_callback = get(n.kwargs, :callback, nothing)
        callbacks = SciMLBase.CallbackSet(callback, user_callback)
        kws = NamedTuple(filter(pair -> first(pair) !== :p, pairs(n.kwargs)))
        kws = merge(kws, (; callback = callbacks))
        # The unbiased observer interpolates even when saved output is sparse.
        kws = R === :unbiased ? merge(kws, (; calck = true)) : kws
        skip_endpoints = get(kws, :save_start, true) === false && get(kws, :save_end, true) === false
        # A user callback can still save a state when step saving is disabled.
        skip_steps = get(kws, :save_everystep, true) === false &&
            isempty(get(kws, :saveat, ())) && user_callback === nothing
        observer, kws, skip_endpoints && (!get(kws, :save_on, true) || skip_steps)
    end
    sol = if no_saved_states
        # The observer supplies a sample even when there is no trajectory to differentiate.
        CRC.@ignore_derivatives solve_neuralode_rhs(n, x, effective_p, model, solve_kwargs, Val(T))
    else
        solve_regularized_trajectory(n, x, effective_p, model, solve_kwargs, Val(T))
    end
    nf, succeeded = CRC.@ignore_derivatives begin
        # SciML resolves callable spans before it initializes the forward observer.
        t0, tf = sol.prob.tspan
        t0 == tf && throw(ArgumentError("NeuralODE local regularization requires a nonzero time span."))
        sol.stats.nf, SciMLBase.successful_retcode(sol)
    end
    if !succeeded
        return sol, (; st.model, nfe = nf, reg_val = oftype(st.reg_val, NaN), rng, st.training)
    end
    sample, stop = CRC.@ignore_derivatives (observer.sample, observer.stop)
    if sample === nothing
        return sol, (; st.model, nfe = nf, reg_val = 0.0f0, rng, st.training)
    end
    treg, ureg = sample
    tspan = (treg, stop)
    reg_val, local_nf = local_regularization_from_state(n, model, effective_p, tspan, ureg, Val(T))
    return sol, (; st.model, nfe = nf + local_nf, reg_val, rng, st.training)
end
