# [Liquid Time-Constant and Closed-Form Continuous-Time Networks](@id ltc_cfc)

Liquid Time-Constant (LTC) networks [1] are continuous-time recurrent layers whose hidden
state ``h(t)`` evolves according to the differential equation

```math
\frac{dh}{dt} = -\left[\frac{1}{\tau} + f(h, I(t); \theta)\right] \odot h
                + f(h, I(t); \theta) \odot A
```

In [`LTC`](@ref), the gating function is parameterized as
``f = w \odot \sigma(\mathrm{model}(\mathrm{vcat}(h, I)))`` with
``w = \mathrm{softplus}(w_{\mathrm{raw}})``,
``\tau = \mathrm{softplus}(\tau_{\mathrm{raw}}) + \epsilon``, and a learned target vector
``A``. Since ``0 < f_i < w_i``, the effective time constant of each unit stays in
``[\tau_i / (1 + \tau_i w_i), \tau_i]`` and varies with ``h`` and ``I``. Starting from
``h(t_0) = 0``, the hidden state stays in ``[\min(0, A_i), \max(0, A_i)]`` [1]. On each
interval ``[t_i, t_{i+1}]``, [`LTC`](@ref) holds the input ``I(t) = x_i`` fixed and solves
the ODE up to ``t_{i+1}``, so irregular timestamps need no resampling.

An ODE solve per interval, plus an adjoint solve for the gradient, is slow to train.
Closed-Form Continuous-Time (CfC) networks [2] replace the solve with an explicit update of
``h`` over each interval of length ``\Delta t = t_{i+1} - t_i``. [`CfC`](@ref) provides four modes:
`:gated` and `:no_gate` implement the sigmoid-gated closed-form updates of [2] (requiring
`model` to output `4 * hidden_dim` features), `:pure` implements the direct exponential
approximation of [2], and `:linearized` evaluates the [`LTC`](@ref) gate ``f(h, x_i)`` once
at the start of each interval and takes one exponential Euler step,

```math
h \leftarrow h_\infty + (h - h_\infty) \odot e^{-\lambda \Delta t}, \qquad
\lambda = \frac{1}{\tau} + f, \quad
h_\infty = \frac{f \odot A}{\lambda}
```

`:linearized` has the same parameters as [`LTC`](@ref). If `model` does not depend on ``h``,
the equation is linear on each interval and `:linearized` is exact. Otherwise, freezing
``f`` over the interval is an approximation, and its error grows with ``\Delta t``.

Below we fit [`LTC`](@ref) and `CfC(...; mode = :linearized)` to a switched RC circuit with
irregular time steps, and see how fast they train and how well they handle longer gaps.

## Copy-Pasteable Code

```julia
using ComponentArrays, DiffEqFlux, Lux, Optimization, OptimizationOptimJL,
      OrdinaryDiffEq, Printf, Random, Statistics, Zygote

function make_rc_batches(rng, n_batches, batch_size; dt_range)
    dt_min, dt_max = dt_range
    return map(1:n_batches) do _
        dts = dt_min .+ (dt_max - dt_min) .* rand(rng, Float32, 4)
        ts = vcat(0.0f0, cumsum(dts))
        switches = Float32.(rand(rng, Bool, 1, 4, batch_size))
        v = zeros(Float32, 1, batch_size)
        for i in 1:4
            s = selectdim(switches, 2, i)
            g = ifelse.(s .> 0.5f0, 0.8f0, 0.1f0)
            k = g .+ 0.25f0
            q = g ./ k
            v = q .+ (v .- q) .* exp.(-k .* dts[i])
        end
        (switches, ts, v)
    end
end

rng = Xoshiro(42)
train_data = make_rc_batches(rng, 6, 16; dt_range = (0.15f0, 1.0f0))
test_data = make_rc_batches(rng, 6, 16; dt_range = (0.15f0, 1.0f0))
long_gap_data = make_rc_batches(rng, 6, 16; dt_range = (1.0f0, 3.0f0))

gate = Dense(2 => 1)
ltc = LTC(gate, 1, Tsit5())
cfc = CfC(gate, 1; mode = :linearized)

ps0, st = Lux.setup(Xoshiro(0), ltc)
ps_init = ComponentArray(ps0)

function mse_loss(layer, ps, st, batches)
    total = sum(batches) do (x, ts, y)
        pred, _ = layer((x, ts), ps, st)
        mean(abs2, pred .- y)
    end
    return total / length(batches)
end

function train_layer(layer, ps_init, st, batches; maxiters = 120)
    optf = OptimizationFunction((p, _) -> mse_loss(layer, p, st, batches), AutoZygote())
    prob = OptimizationProblem(optf, copy(ps_init))
    opt = OptimizationOptimJL.LBFGS()
    solve(prob, opt; maxiters = 1)
    elapsed = @elapsed res = solve(prob, opt; maxiters = maxiters)
    return res, elapsed
end

res_ltc, time_ltc = train_layer(ltc, ps_init, st, train_data)
res_cfc, time_cfc = train_layer(cfc, ps_init, st, train_data)

for (name, layer, res, elapsed) in (("LTC", ltc, res_ltc, time_ltc),
                                    ("CfC (:linearized)", cfc, res_cfc, time_cfc))
    err_short = mse_loss(layer, res.u, st, test_data)
    err_long = mse_loss(layer, res.u, st, long_gap_data)
    @printf("%-18s | time: %6.3fs | train MSE: %.2e | test [0.15, 1]: %.2e | test [1, 3]: %.2e\n",
        name, elapsed, res.objective, err_short, err_long)
end
```

## Step-by-Step Explanation

### Switched RC Circuit Dataset

Consider a unit capacitor initially at zero voltage, connected to ground through a constant
leak conductance of ``0.25`` and to a unit voltage supply through a binary switch. On each of
four consecutive intervals, the switch selects a supply conductance of either ``g = 0.1`` or
``g = 0.8``. Within an interval of duration ``d``, the capacitor voltage satisfies

```math
\frac{dv}{dt} = -(g + 0.25) v + g
```

Setting ``k = g + 0.25`` and steady-state voltage ``q = g / k``, the exact voltage after an
interval of length ``d`` is ``q + (v - q) e^{-k d}``. Applying this update across all four
intervals gives the target final voltage.

Both [`LTC`](@ref) and [`CfC`](@ref) expect inputs `(x, ts)` where `x` has shape
`(input_dim, seq_len, batch)` under the default `BatchLastIndex()` ordering and `ts` is a
strictly increasing vector of `seq_len + 1` interval edges. Here we generate six irregular
time grids per split with sixteen switch sequences per grid (`96` trajectories each): a
training set and a held-out test set with interval lengths drawn uniformly from `[0.15, 1]`,
and an additional test set with longer gaps drawn from `[1, 3]`.

```julia
using ComponentArrays, DiffEqFlux, Lux, Optimization, OptimizationOptimJL,
      OrdinaryDiffEq, Printf, Random, Statistics, Zygote

function make_rc_batches(rng, n_batches, batch_size; dt_range)
    dt_min, dt_max = dt_range
    return map(1:n_batches) do _
        dts = dt_min .+ (dt_max - dt_min) .* rand(rng, Float32, 4)
        ts = vcat(0.0f0, cumsum(dts))
        switches = Float32.(rand(rng, Bool, 1, 4, batch_size))
        v = zeros(Float32, 1, batch_size)
        for i in 1:4
            s = selectdim(switches, 2, i)
            g = ifelse.(s .> 0.5f0, 0.8f0, 0.1f0)
            k = g .+ 0.25f0
            q = g ./ k
            v = q .+ (v .- q) .* exp.(-k .* dts[i])
        end
        (switches, ts, v)
    end
end

rng = Xoshiro(42)
train_data = make_rc_batches(rng, 6, 16; dt_range = (0.15f0, 1.0f0))
test_data = make_rc_batches(rng, 6, 16; dt_range = (0.15f0, 1.0f0))
long_gap_data = make_rc_batches(rng, 6, 16; dt_range = (1.0f0, 3.0f0))
```

### Defining the LTC and CfC Layers

With `hidden_dim = 1` and `input_dim = 1`, the gate network receives `vcat(h, x_i)` of size
`2` and produces `1` output, so `Dense(2 => 1)` is sufficient for both layers. We wrap the
initial parameters in a `ComponentArray`, which is required by the `InterpolatingAdjoint`
sensitivity path used inside [`LTC`](@ref) and accepted directly by `Optimization.jl`. Because
`CfC` with `mode = :linearized` uses the same parameter layout and state as [`LTC`](@ref),
both layers start from identical initial parameters.

```julia
gate = Dense(2 => 1)
ltc = LTC(gate, 1, Tsit5())
cfc = CfC(gate, 1; mode = :linearized)

ps0, st = Lux.setup(Xoshiro(0), ltc)
ps_init = ComponentArray(ps0)
```

### Training with LBFGS

We minimize the mean squared error between the final hidden state returned by each layer and
the exact final capacitor voltage. Both models are trained on the same `train_data` with
`OptimizationOptimJL.LBFGS()` and `AutoZygote()`. Running a single iteration before `@elapsed`
compiles the forward and reverse passes so that the reported duration measures optimization
rather than compilation.

```julia
function mse_loss(layer, ps, st, batches)
    total = sum(batches) do (x, ts, y)
        pred, _ = layer((x, ts), ps, st)
        mean(abs2, pred .- y)
    end
    return total / length(batches)
end

function train_layer(layer, ps_init, st, batches; maxiters = 120)
    optf = OptimizationFunction((p, _) -> mse_loss(layer, p, st, batches), AutoZygote())
    prob = OptimizationProblem(optf, copy(ps_init))
    opt = OptimizationOptimJL.LBFGS()
    solve(prob, opt; maxiters = 1)
    elapsed = @elapsed res = solve(prob, opt; maxiters = maxiters)
    return res, elapsed
end

res_ltc, time_ltc = train_layer(ltc, ps_init, st, train_data)
res_cfc, time_cfc = train_layer(cfc, ps_init, st, train_data)
```

### Comparing Test Error and Training Time

Evaluate both models on the `[0.15, 1]` test set and on the longer `[1, 3]` gaps:

```julia
for (name, layer, res, elapsed) in (("LTC", ltc, res_ltc, time_ltc),
                                    ("CfC (:linearized)", cfc, res_cfc, time_cfc))
    err_short = mse_loss(layer, res.u, st, test_data)
    err_long = mse_loss(layer, res.u, st, long_gap_data)
    @printf("%-18s | time: %6.3fs | train MSE: %.2e | test [0.15, 1]: %.2e | test [1, 3]: %.2e\n",
        name, elapsed, res.objective, err_short, err_long)
end
```

Running this prints something like:

```text
LTC                | time:  4.663s | train MSE: 1.34e-08 | test [0.15, 1]: 3.30e-08 | test [1, 3]: 2.83e-07
CfC (:linearized)  | time:  0.376s | train MSE: 1.87e-15 | test [0.15, 1]: 1.15e-15 | test [1, 3]: 4.73e-15
```

Here `CfC` trains about 12 times faster. Each gradient evaluation of `LTC` runs four
`Tsit5()` solves and four adjoint solves per batch, while `CfC` only does four elementwise
exponential updates.

Both models also fit the `[1, 3]` gaps, which are longer than anything seen in training.
In this circuit the conductance depends only on the switch and not on the voltage ``v``, so
it is the [`LTC`](@ref) equation with ``A = 1``, ``\tau = 4`` and zero weight on ``h``. Once
LBFGS drives that weight to zero, `:linearized` is exact for any interval length, so `CfC`
reaches `Float32` precision. `LTC` solves the same equation numerically, so its error also
depends on the solver tolerances. When
the gate does depend on ``h``, freezing ``f`` over long intervals adds error, and `LTC`
extrapolates better, at the cost of the ODE solve.

## References

[1] Hasani, Ramin, Mathias Lechner, Alexander Amini, Daniela Rus, and Radu Grosu. "Liquid time-constant networks." Proceedings of the AAAI Conference on Artificial Intelligence 35 (2021).

[2] Hasani, Ramin, Mathias Lechner, Alexander Amini, Lucas Liebenwein, Aaron Ray, Max Tschaikowski, Gerald Teschl, and Daniela Rus. "Closed-form continuous-time neural networks." Nature Machine Intelligence 4 (2022).
