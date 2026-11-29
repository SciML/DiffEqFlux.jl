@concrete struct RegularizedNeuralODE{R, TimeConditioned} <: NeuralDELayer
    model <: AbstractLuxLayer
    tspan
    args
    kwargs
end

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

LuxCore.initialstates(rng::AbstractRNG, n::RegularizedNeuralODE) = (;
    model = LuxCore.initialstates(rng, n.model),
    nfe = -1,
    reg_val = 0.0f0,
    rng = Lux.replicate(rng),
    training = Val(true),
)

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
    sample::Union{Nothing, Tuple{Number, Any}}
end

function (reservoir::ReservoirState)(integrator)
    reservoir.count += 1
    if reservoir.count == 1 || rand(reservoir.rng, 1:reservoir.count) == 1
        reservoir.sample = (integrator.tprev, copy(integrator.uprev))
    end
    # Report a storage-only callback so the adjoint records no event to replay.
    SciMLBase.derivative_discontinuity!(integrator, false)
    return nothing
end

function regularization_callback(::Val{:biased}, rng)
    reservoir = ReservoirState(rng, 0, nothing)
    callback = SciMLBase.DiscreteCallback(
        (u, t, integrator) -> t != integrator.tprev,
        reservoir;
        save_positions = (false, false),
    )
    return reservoir, callback
end

mutable struct UnbiasedSample
    time::Union{Nothing, Number}
    sample::Union{Nothing, Tuple{Number, Any}}
end

function regularization_callback(::Val{:unbiased}, rng)
    sample = UnbiasedSample(nothing, nothing)
    function initialize(c, u, t, integrator)
        tf = convert(typeof(t), last(SciMLBase.get_sol(integrator).prob.tspan))
        treg = t + rand(rng, typeof(t)) * (tf - t)
        # A floating-point sample can round to the endpoint, where no local step fits.
        sample.time = treg == tf ? (t < tf ? prevfloat(tf) : nextfloat(tf)) : treg
        SciMLBase.derivative_discontinuity!(integrator, false)
        return nothing
    end
    function condition(u, t, integrator)
        return sample.sample === nothing && integrator.tdir * (t - sample.time) >= 0
    end
    function capture!(integrator)
        treg = sample.time
        sample.sample = (treg, copy(integrator(treg)))
        SciMLBase.derivative_discontinuity!(integrator, false)
        return nothing
    end
    callback = SciMLBase.DiscreteCallback(
        condition, capture!; initialize, save_positions = (false, false)
    )
    return sample, callback
end

function local_regularization_from_state(n, model, p, tspan, ureg, time_conditioned)
    integrator = CRC.@ignore_derivatives begin
        # The probe starts at a private sample and needs only solver step options.
        kws = NamedTuple(
            filter(pairs(n.kwargs)) do (key, _)
                return key ∉ (
                    :callback, :callback_adj, :sensealg, :tspan, :tstops, :d_discontinuities,
                    :saveat, :save_idxs, :save_on, :save_start, :save_end, :save_everystep,
                    :save_discretes, :dense, :calck,
                )
            end
        )
        prob = ODEProblem{false}(neuralode_function(model, time_conditioned), ureg, tspan, p)
        SciMLBase.init(prob, n.args...; kws..., save_on = false, dense = false)
    end
    return error_estimate_regularization(integrator, p)
end

function solve_without_regularization(n, x, p, st, time_conditioned)
    sol, model_st = solve_neuralode(n, x, p, st.model, time_conditioned)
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
        first(n.tspan) == last(n.tspan) &&
            throw(ArgumentError("NeuralODE local regularization requires a nonzero time span."))
    end
    function model(input, p)
        y, state = LuxCore.apply(n.model, input, p, st.model)
        CRC.@ignore_derivatives check_stateless_rhs(state)
        return y
    end
    rng = Lux.replicate(st.rng)
    observer, solve_kwargs = CRC.@ignore_derivatives begin
        observer, callback = regularization_callback(Val(R), rng)
        user_callback = get(n.kwargs, :callback, nothing)
        callbacks = SciMLBase.CallbackSet(callback, user_callback)
        kws = merge(n.kwargs, (; callback = callbacks))
        # The unbiased observer interpolates even when saved output is sparse.
        observer, R === :unbiased ? merge(kws, (; calck = true)) : kws
    end
    sol = solve_neuralode_rhs(n, x, p, model, solve_kwargs, Val(T))
    treg, ureg = CRC.@ignore_derivatives begin
        observer.sample === nothing &&
            error("NeuralODE local regularization could not sample the forward solution.")
        observer.sample
    end
    tspan = (treg, convert(typeof(treg), last(sol.prob.tspan)))
    reg_val, local_nf = local_regularization_from_state(n, model, p, tspan, ureg, Val(T))
    return sol, (; st.model, nfe = sol.stats.nf + local_nf, reg_val, rng, st.training)
end
