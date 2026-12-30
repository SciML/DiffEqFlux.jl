"""
    LTC(model, hidden_dim, args...; ordering = BatchLastIndex(), return_sequence = false,
        kwargs...)

Constructs a Liquid Time-Constant (LTC) network [1]. The hidden state `h` follows

```math
\\frac{dh}{dt} = -\\left[\\frac{1}{\\tau} + f(h, I(t); \\theta)\\right] \\odot h
                 + f(h, I(t); \\theta) \\odot A
```

with `f = w ⊙ sigmoid(model(vcat(h, I)))`, `w = softplus(w_raw)` and
`τ = softplus(τ_raw) + ϵ`. The parameters of `model`, `w_raw`, `τ_raw` and `A` are trained.
Because `0 < fᵢ < wᵢ` and `τᵢ > 0`, the effective time constant lies in
`[τᵢ / (1 + τᵢ wᵢ), τᵢ]` (Theorem 1 of [1]), and the hidden state, which starts at zero,
remains in `[min(0, Aᵢ), max(0, Aᵢ)]` (Theorem 2 of [1]).

The input is held constant between observations, i.e. `x[:, i, :]` drives the dynamics on
`[ts[i], ts[i+1]]`, and each interval is solved separately. Irregularly sampled sequences
therefore need no special treatment. See [`CfC`](@ref) for closed-form variants that avoid
the solve.

# Arguments

  - `model`: A `Flux.Chain` or `Lux.AbstractLuxLayer` that maps `vcat(h, x_i)`, i.e.
    `hidden_dim + input_dim` features, to `hidden_dim` features. Its output is passed
    through `sigmoid` and scaled by `w`. It must be stateless, since it is evaluated inside
    the ODE solve.
  - `hidden_dim`: Size of the hidden state.
  - `args`: Positional arguments passed to `solve`, usually the ODE algorithm.
  - `ordering`: Batch ordering of the input sequence. Defaults to `BatchLastIndex()`.
  - `return_sequence`: If `true`, return a vector of the hidden states after every
    interval. If `false`, return only the final one.
  - `kwargs`: Keyword arguments passed to `solve`, such as `sensealg`. LTC sets the saving
    options itself (`saveat`, `save_idxs` and the like), since it only needs the state at the
    end of each interval. Each solve must reach the end of its interval, otherwise an error
    is thrown.

# Inputs

`(x, ts)` or `x`, where `x` has shape `(input_dim, seq_len, batch)` (for
`BatchLastIndex()`) with `seq_len ≥ 1`, and `ts` is a vector of `seq_len + 1` strictly
increasing times, the edges of the intervals. If `ts` is omitted, unit intervals
`0:seq_len` are used. Integer times are converted to the state type, widened to `Float64`
when the state type cannot represent them exactly. Integer times that `Float64` cannot
represent either, such as Unix times in nanoseconds, are rejected; pass elapsed times
instead.

# Returns

`(y, st)`. `y` is the final hidden state of size `(hidden_dim, batch)`. With
`return_sequence = true`, `y` is a vector of `seq_len` such states.

# Example

```julia
using ComponentArrays, DiffEqFlux, Lux, OrdinaryDiffEq, Random

in_dim, hidden, seq_len, batch = 2, 4, 10, 3
ltc = LTC(Dense(hidden + in_dim => hidden), hidden, Tsit5())
ps, st = Lux.setup(Random.default_rng(), ltc)
ps = ComponentArray(ps)  # required for adjoint gradients

x = randn(Float32, in_dim, seq_len, batch)
ts = cumsum(rand(Float32, seq_len + 1))  # irregular sampling
h, st = ltc((x, ts), ps, st)
```

# References

[1] Hasani, Ramin, Mathias Lechner, Alexander Amini, Daniela Rus, and Radu Grosu.
"Liquid time-constant networks." Proceedings of the AAAI Conference on Artificial
Intelligence 35 (2021).
"""
@concrete struct LTC <: AbstractLuxLayer
    model <: AbstractLuxLayer
    hidden_dim
    return_sequence
    ordering
    args
    kwargs
end

function LTC(
        model, hidden_dim, args...;
        ordering = Lux.BatchLastIndex(), return_sequence::Bool = false, kwargs...
    )
    !(model isa AbstractLuxLayer) && (model = FromFluxAdaptor()(model))
    return LTC(model, hidden_dim, static(return_sequence), ordering, args, kwargs)
end

const CFC_MODES = (:gated, :no_gate, :pure, :linearized)

"""
    CfC(model, hidden_dim; mode = :gated, ordering = BatchLastIndex(),
        return_sequence = false)

Constructs a closed-form continuous-time (CfC) network [1], which updates the hidden state
over each interval with an explicit formula instead of solving an ODE. Below, `z` is
`model(vcat(h, x_i))`, `Δt` is the length of the interval, and `ff₁, ff₂, a, b` are the four
consecutive `hidden_dim`-sized blocks of `z`. The last layer of `model` should be linear,
and `model` must be stateless, as for [`LTC`](@ref).

  - `mode = :gated`: the CfC of [1], Eq. (9), as in the `ncps` reference implementation.
    `model` maps `hidden_dim + input_dim` features to `4 * hidden_dim`, and

    ```math
    h \\leftarrow \\tanh(ff_1) \\odot (1 - \\sigma(a \\Delta t + b))
        + \\sigma(a \\Delta t + b) \\odot \\tanh(ff_2)
    ```

  - `mode = :no_gate`: as `:gated`, with
    `h ← tanh(ff₁) + σ(a Δt + b) ⊙ tanh(ff₂)`.

  - `mode = :pure`: the direct closed-form approximation of [1], Eq. (2), as in `ncps`.
    `model` maps to `hidden_dim` features (`ff₁ = z`), with trained `w_τ` and `A`:
    `h ← A - A ⊙ exp(-Δt (|w_τ| + |ff₁|)) ⊙ ff₁`.

  - `mode = :linearized`: not from [1]. The [`LTC`](@ref) equation with `f` evaluated once
    at the start of each interval, which makes it linear over the interval. This is one
    exponential Euler step per interval. With `λ = 1/τ + f` and `h∞ = f ⊙ A ./ λ`,

    ```math
    h \\leftarrow h_\\infty + (h - h_\\infty) \\odot e^{-\\lambda \\Delta t}
    ```

    The parameters are those of [`LTC`](@ref) and `model` maps to `hidden_dim` features.
    When `model` does not depend on `h` this is the exact LTC solution; otherwise it
    approximates it, with an error that grows with `Δt`.

Inputs, `ordering` and `return_sequence` are as for [`LTC`](@ref).

# Example

```julia
using DiffEqFlux, Lux, Random

in_dim, hidden, seq_len, batch = 2, 4, 10, 3
cfc = CfC(Chain(Dense(hidden + in_dim => 16, tanh), Dense(16 => 4hidden)), hidden)
ps, st = Lux.setup(Random.default_rng(), cfc)

x = randn(Float32, in_dim, seq_len, batch)
ts = cumsum(rand(Float32, seq_len + 1))
h, st = cfc((x, ts), ps, st)
```

# References

[1] Hasani, Ramin, Mathias Lechner, Alexander Amini, Lucas Liebenwein, Aaron Ray, Max
Tschaikowski, Gerald Teschl, and Daniela Rus. "Closed-form continuous-time neural
networks." Nature Machine Intelligence 4 (2022).
"""
@concrete struct CfC <: AbstractLuxLayer
    model <: AbstractLuxLayer
    hidden_dim
    mode
    return_sequence
    ordering
end

function CfC(
        model, hidden_dim; mode::Symbol = :gated, ordering = Lux.BatchLastIndex(),
        return_sequence::Bool = false
    )
    mode in CFC_MODES || throw(
        ArgumentError(lazy"CfC `mode` must be one of $CFC_MODES, got `:$mode`.")
    )
    !(model isa AbstractLuxLayer) && (model = FromFluxAdaptor()(model))
    return CfC(model, hidden_dim, static(mode), static(return_sequence), ordering)
end

# Chosen so that softplus(raw) = 1 at initialization, for both τ and w.
const LTC_SOFTPLUS_ONE = log(expm1(1.0))

function LuxCore.initialparameters(rng::AbstractRNG, l::Union{LTC, CfC})
    ps_model = LuxCore.initialparameters(rng, l.model)
    H = l.hidden_dim
    l isa CfC && known(l.mode) in (:gated, :no_gate) && return (; model = ps_model)
    l isa CfC && known(l.mode) === :pure &&
        return (; model = ps_model, w_τ = ones(Float32, H), A = randn(rng, Float32, H))
    return (;
        model = ps_model,
        w_raw = fill(Float32(LTC_SOFTPLUS_ONE), H),
        τ_raw = fill(Float32(LTC_SOFTPLUS_ONE), H),
        A = randn(rng, Float32, H),
    )
end

function LuxCore.initialstates(rng::AbstractRNG, l::Union{LTC, CfC})
    return (; model = LuxCore.initialstates(rng, l.model))
end

function (l::Union{LTC, CfC})(x::AbstractArray, ps, st)
    seq_len = length(Lux.LuxOps.eachslice(x, l.ordering))
    return l((x, 0:seq_len), ps, st)
end

function __check_interval_times(layer, ts, seq_len)
    seq_len > 0 || throw(ArgumentError(lazy"$layer expects a sequence of at least one input."))
    length(ts) == seq_len + 1 || throw(
        ArgumentError(
            lazy"$layer expects seq_len + 1 interval edges in `ts`, got $(length(ts)) for $seq_len inputs."
        )
    )
    all(i -> ts[i + 1] > ts[i], firstindex(ts):(lastindex(ts) - 1)) ||
        throw(ArgumentError(lazy"$layer expects `ts` to be strictly increasing."))
    return nothing
end

__state_eltype(x, ps, ts) = float(promote_type(eltype(x), Lux.recursive_eltype(ps), eltype(ts)))

# A stateless Lux model has a state made only of empty containers. Any leaf, even an
# empty array, could be updated by the model, so it is rejected.
__is_stateless(st::Union{NamedTuple, Tuple}) = all(__is_stateless, values(st))
__is_stateless(::Nothing) = true
__is_stateless(_) = false

function __check_stateless(layer, st)
    __is_stateless(st) || throw(ArgumentError(lazy"$layer requires a stateless `model`."))
    return nothing
end

# Integer times are converted to the state type `T`, since the solvers reject a `tspan`
# whose type differs from the state's. Both are widened if `T` would round the times.
function __ltc_time_eltype(T, ts)
    eltype(ts) <: Integer || return T, eltype(ts)
    all(t -> T(t) == t, ts) || (T = promote_type(T, Float64))
    all(t -> T(t) == t, ts) || throw(
        ArgumentError(
            lazy"LTC cannot represent the integer times in `ts` exactly as $T. Subtract the first time to pass elapsed times instead."
        )
    )
    return T, T
end

function __check_model_output(layer, z, out_dim)
    size(z, 1) == out_dim || throw(
        DimensionMismatch(lazy"$layer `model` returned $(size(z, 1)) features, expected $out_dim.")
    )
    return nothing
end

# Applies `step(h, i)` for each interval, starting from `h0`, and returns the final state
# or a vector of all of them. The states are collected with `vcat` rather than `push!`,
# which Zygote cannot differentiate, or `accumulate`, which loses the concrete element
# type. This copies the vector of references at each step, which is cheap next to `step`.
function __scan_intervals(step, h0, seq_len, return_sequence)
    known(return_sequence) || return foldl(step, 1:seq_len; init = h0)
    hs0 = CRC.@ignore_derivatives typeof(h0)[]
    _, hs = foldl(1:seq_len; init = (h0, hs0)) do (h, hs), i
        h_next = step(h, i)
        return (h_next, vcat(hs, [h_next]))
    end
    return hs
end

function (l::LTC)((x, ts)::Tuple{<:AbstractArray, <:AbstractVector}, ps, st)
    xs = Lux.LuxOps.eachslice(x, l.ordering)
    CRC.@ignore_derivatives __check_interval_times("LTC", ts, length(xs))
    CRC.@ignore_derivatives __check_stateless("LTC", st.model)

    H = l.hidden_dim
    T, Tt = CRC.@ignore_derivatives __ltc_time_eltype(__state_eltype(x, ps, ts), ts)
    x0 = first(xs)
    model = StatefulLuxLayer{true}(l.model, nothing, st.model)
    dx = CRC.@ignore_derivatives fill!(similar(x0, T), 0)

    # The input is carried in the state with zero derivative, so that `u = vcat(h, x_i)`
    # is exactly the model input and gradients with respect to `x` pass through `u0`.
    function dudt(u, p, t)
        h = selectdim(u, 1, 1:H)
        z = model(u, p.model)
        CRC.@ignore_derivatives __check_model_output("LTC", z, H)
        f = Lux.softplus.(p.w_raw) .* Lux.sigmoid.(z)
        τ = Lux.softplus.(p.τ_raw) .+ eps(eltype(u))
        dh = @. -(inv(τ) + f) * h + f * p.A
        return vcat(dh, dx)
    end
    ff = ODEFunction{false}(dudt; tgrad = basic_tgrad)

    t0 = firstindex(ts)
    function step(h, i)
        tspan = (Tt(ts[t0 + i - 1]), Tt(ts[t0 + i]))
        prob = ODEProblem{false}(ff, vcat(h, xs[i]), tspan, ps)
        sol = solve(
            prob, l.args...; l.kwargs...,
            saveat = (), save_idxs = nothing, save_everystep = false, save_start = false,
            save_end = true
        )
        CRC.@ignore_derivatives __check_interval_solve("LTC", sol, prob.tspan)
        return copy(selectdim(last(sol.u), 1, 1:H))
    end

    h0 = CRC.@ignore_derivatives fill!(similar(x0, T, H, size(x0)[2:end]...), 0)
    y = __scan_intervals(step, h0, length(xs), l.return_sequence)
    return y, st
end

function (l::CfC)((x, ts)::Tuple{<:AbstractArray, <:AbstractVector}, ps, st)
    xs = Lux.LuxOps.eachslice(x, l.ordering)
    CRC.@ignore_derivatives __check_interval_times("CfC", ts, length(xs))

    CRC.@ignore_derivatives __check_stateless("CfC", st.model)

    H, mode = l.hidden_dim, known(l.mode)
    out_dim = mode in (:gated, :no_gate) ? 4H : H
    model = StatefulLuxLayer{true}(l.model, nothing, st.model)
    block(z, k) = selectdim(z, 1, ((k - 1) * H + 1):(k * H))

    t0 = firstindex(ts)
    function step(h, i)
        Δt = ts[t0 + i] - ts[t0 + i - 1]
        z = model(vcat(h, xs[i]), ps.model)
        CRC.@ignore_derivatives __check_model_output("CfC", z, out_dim)
        if mode === :linearized
            f = Lux.softplus.(ps.w_raw) .* Lux.sigmoid.(z)
            λ = @. inv(Lux.softplus(ps.τ_raw) + eps(eltype(z))) + f
            h∞ = @. f * ps.A / λ
            # Equal to h∞ + (h - h∞) e^{-λΔt}, written to avoid cancellation for small λΔt.
            return @. h * exp(-λ * Δt) - h∞ * expm1(-λ * Δt)
        elseif mode === :pure
            return @. ps.A - ps.A * exp(-Δt * (abs(ps.w_τ) + abs(z))) * z
        end
        ff1, ff2, a, b = block(z, 1), block(z, 2), block(z, 3), block(z, 4)
        gate = @. Lux.sigmoid(a * Δt + b)
        mode === :no_gate && return @. tanh(ff1) + gate * tanh(ff2)
        return @. tanh(ff1) * (1 - gate) + gate * tanh(ff2)
    end

    T = CRC.@ignore_derivatives __state_eltype(x, ps, ts)
    x0 = first(xs)
    h0 = CRC.@ignore_derivatives fill!(similar(x0, T, H, size(x0)[2:end]...), 0)
    y = __scan_intervals(step, h0, length(xs), l.return_sequence)
    return y, st
end
