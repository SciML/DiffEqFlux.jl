using DiffEqFlux, OrdinaryDiffEqTsit5, Random, Test, Zygote
using OrdinaryDiffEqTsit5: OrdinaryDiffEqCore, SciMLBase
using ComponentArrays: ComponentArray

struct LinearRegularizationRHS <: AbstractLuxLayer end
(::LinearRegularizationRHS)(u::AbstractVector, p, st) = (only(p) .* u, st)
(layer::LinearRegularizationRHS)((u, t), p, st) = layer(u, p, st)

struct ChangingRegularizationRHS <: AbstractLuxLayer end
Lux.initialstates(::AbstractRNG, ::ChangingRegularizationRHS) = (; calls = 0)
function (::ChangingRegularizationRHS)(u::AbstractVector, p, st)
    rhs = (1 + 0.01 * st.calls) * only(p) .* u
    return rhs, (; calls = st.calls + 1)
end
(layer::ChangingRegularizationRHS)((u, t), p, st) = layer(u, p, st)

struct CoupledRegularizationRHS <: AbstractLuxLayer end
function (::CoupledRegularizationRHS)(u::AbstractVector, p, st)
    return only(p) .* [u[2], -u[1]], st
end
(layer::CoupledRegularizationRHS)((u, t), p, st) = layer(u, p, st)

struct CountedRegularizationRHS <: AbstractLuxLayer
    calls::Base.RefValue{Int}
end
function (layer::CountedRegularizationRHS)(u::AbstractVector, p, st)
    layer.calls[] += 1
    return only(p) .* u, st
end
(layer::CountedRegularizationRHS)((u, t), p, st) = layer(u, p, st)

struct TimeConditionedRHS <: AbstractLuxLayer end
(::TimeConditionedRHS)((u, t), p, st) = (only(p) * t .* one.(u), st)

const X = [2.0]
const P = [1.0]
const TSPAN = (0.0, 1.0)
const TOLERANCES = (; abstol = 0.01, reltol = 0.0)

initial_state(n) = Lux.initialstates(Xoshiro(123), n)

@testset "NeuralODE local regularization contract" begin
    @testset "Reject fixed-step training ($mode)" for mode in (:biased, :unbiased)
        calls = Ref(0)
        n = NeuralODE(
            CountedRegularizationRHS(calls), TSPAN, Tsit5();
            regularize = mode, adaptive = false, dt = 1.0
        )
        st = initial_state(n)
        @test_throws r"adaptive" n(X, P, st)
        @test iszero(calls[])
    end

    @testset "Reject stateful training ($mode)" for mode in (:biased, :unbiased)
        n = NeuralODE(
            ChangingRegularizationRHS(), TSPAN, Tsit5();
            regularize = mode, dt = 0.5, TOLERANCES...
        )
        st = initial_state(n)
        @test_throws r"stateless" n(X, P, st)
        @test_throws r"stateless" Zygote.gradient(p -> last(n(X, p, st)).reg_val, P)
    end

    @testset "Stateless one-step finite difference" begin
        n = NeuralODE(
            LinearRegularizationRHS(), TSPAN, Tsit5();
            regularize = :biased, dt = 1.0, TOLERANCES...
        )
        st = initial_state(n)
        function penalty(p)
            sol, out = n(X, p, st)
            @test sol.stats.naccept == 1
            @test sol.stats.nreject == 0
            return out.reg_val
        end
        h = 1.0e-5
        centered = (penalty(P .+ h) - penalty(P .- h)) / (2h)
        ad = only(only(Zygote.gradient(p -> last(n(X, p, st)).reg_val, P)))
        @test ad ≈ centered rtol = 2.0e-5
    end

    @testset "Unbiased save grid and projected state" begin
        x = [2.0, 1.0]
        model = CoupledRegularizationRHS()
        options = (; saveat = 0.25, abstol = 1.0e-9, reltol = 1.0e-9)
        full = NeuralODE(model, TSPAN, Tsit5(); regularize = :unbiased, options...)
        projected = NeuralODE(
            model, TSPAN, Tsit5(); regularize = :unbiased, save_idxs = 1, options...
        )
        full_sol, full_out = full(x, P, initial_state(full))
        @test full_sol.t == collect(0.0:0.25:1.0)
        st = initial_state(projected)
        proj_sol, proj_out = projected(x, P, st)
        @test proj_sol.t == full_sol.t
        @test proj_sol.u == first.(full_sol.u)
        @test proj_out.reg_val == full_out.reg_val
        @test isfinite(proj_out.reg_val)
        @test last(proj_sol.u) ≈ 2cos(1) + sin(1) rtol = 1.0e-8
        dp = only(only(Zygote.gradient(q -> last(first(projected(x, q, st)).u), P)))
        @test dp ≈ -2sin(1) + cos(1) rtol = 1.0e-6
    end

    @testset "Integer spans ($mode)" for mode in (:biased, :unbiased)
        options = (; regularize = mode, dt = 0.25, saveat = 0.25, TOLERANCES...)
        n = NeuralODE(LinearRegularizationRHS(), (0, 1), Tsit5(); options...)
        float_n = NeuralODE(LinearRegularizationRHS(), TSPAN, Tsit5(); options...)
        sol, out = n(X, P, initial_state(n))
        float_sol, float_out = float_n(X, P, initial_state(float_n))
        @test sol.t == float_sol.t == collect(0.0:0.25:1.0)
        @test sol.u == float_sol.u
        @test isfinite(out.reg_val)
        @test out.reg_val == float_out.reg_val
    end

    @testset "Dense disabled modes and trajectory gradient" begin
        model = Dense(1 => 1)
        p = ComponentArray(; weight = ones(1, 1), bias = zeros(1))
        options = (; abstol = 1.0e-10, reltol = 1.0e-10)
        ordinary = NeuralODE(model, TSPAN, Tsit5(); options...)
        reference_st = initial_state(ordinary)
        reference, _ = ordinary(X, p, reference_st)
        reference_dp = only(Zygote.gradient(q -> sum(first(ordinary(X, q, reference_st))), p))
        @test only.(reference.u) ≈ 2 .* exp.(reference.t) rtol = 1.0e-9
        @test only(last(reference.u)) ≈ 2exp(1) rtol = 1.0e-9
        for mode in (:none, :biased, :unbiased)
            n = NeuralODE(model, TSPAN, Tsit5(); regularize = mode, options...)
            st = initial_state(n)
            mode === :none || (st = Lux.testmode(st))
            sol, out = n(X, p, st)
            @test sol.t == reference.t
            @test sol.u == reference.u
            @test iszero(out.reg_val)
            @test out.rng == st.rng
            @test only(Zygote.gradient(q -> sum(first(n(X, q, st))), p)) == reference_dp
            endpoint_dp = only(Zygote.gradient(q -> only(last(first(n(X, q, st)).u)), p))
            @test only(endpoint_dp.weight) ≈ 2exp(1) rtol = 1.0e-9
            @test only(endpoint_dp.bias) ≈ exp(1) - 1 rtol = 1.0e-9
        end
    end

    @testset "Explicit time input ($mode)" for mode in (nothing, :none)
        n = NeuralODE(
            TimeConditionedRHS(), TSPAN, Tsit5(); time_conditioned = true,
            regularize = mode, saveat = 0.25
        )
        sol, _ = n(X, P, initial_state(n))
        @test only(last(sol.u)) ≈ 2.5
    end

    @testset "One-step biased sample with save_start=false" begin
        n = NeuralODE(
            LinearRegularizationRHS(), TSPAN, Tsit5();
            regularize = :biased, dt = 1.0, save_start = false, TOLERANCES...
        )
        sol, out = n(X, P, initial_state(n))
        @test sol.t == [1.0]
        @test sol.stats.naccept == 1
        @test isfinite(out.reg_val) && out.reg_val > 0
    end

    @testset "User callbacks and local initialization count ($mode)" for mode in (:biased, :unbiased)
        initialized = Float64[]
        affected = Float64[]
        callback = DiscreteCallback(
            (u, t, integrator) -> t == 0.25,
            integrator -> begin
                push!(affected, integrator.t)
                SciMLBase.derivative_discontinuity!(integrator, false)
            end;
            initialize = (c, u, t, integrator) -> begin
                push!(initialized, t)
                SciMLBase.derivative_discontinuity!(integrator, false)
            end,
            save_positions = (false, false),
        )
        calls = Ref(0)
        n = NeuralODE(
            CountedRegularizationRHS(calls), TSPAN, Tsit5();
            regularize = mode, callback, tstops = [0.25], saveat = 0.25, dt = 0.5
        )
        x = copy(X)
        _, out = n(x, P, initial_state(n))
        @test initialized == [0.0]
        @test affected == [0.25]
        @test x == X
        @test out.nfe == calls[]
    end
end

struct ZeroRegularizationRHS <: AbstractLuxLayer end
(::ZeroRegularizationRHS)(u, p, st) = (p .* zero.(u), st)

ordinary_dispatch(n) = :fallback
ordinary_dispatch(::NeuralODE{LinearRegularizationRHS}) = :specialized

@testset "NeuralODE integration regressions" begin
    @testset "Ordinary NeuralODE model dispatch" begin
        n = NeuralODE(LinearRegularizationRHS(), TSPAN, Tsit5(); saveat = 0.25)
        @test ordinary_dispatch(n) === :specialized
        @test fieldnames(typeof(n)) == (:model, :tspan, :args, :kwargs)
        @test Tuple(typeof(n).parameters) == map(typeof, (n.model, n.tspan, n.args, n.kwargs))
    end

    @testset "Zero residual gradient" begin
        x, p = [2.0, 1.0], [1.0, 2.0]
        n = NeuralODE(ZeroRegularizationRHS(), TSPAN, Tsit5(); regularize = :biased, dt = 1.0)
        st = initial_state(n)
        penalty(q) = last(n(x, q, st)).reg_val
        @test iszero(penalty(p))
        @test only(Zygote.gradient(penalty, p)) == zero(p)
    end

    @testset "Single-step probe with multi-step forward options" begin
        span = (0.0, 0.9)
        flags = Tuple{Bool, Bool}[]
        callback = DiscreteCallback(
            (u, t, integrator) -> false,
            identity;
            initialize = (c, u, t, integrator) -> begin
                push!(flags, (integrator.opts.advance_to_tstop, integrator.opts.stop_at_next_tstop))
                SciMLBase.derivative_discontinuity!(integrator, false)
            end,
            save_positions = (false, false),
        )
        options = (; dt = 0.25, dtmax = 0.25, TOLERANCES...)
        n = NeuralODE(
            LinearRegularizationRHS(), span, Tsit5();
            regularize = :biased, advance_to_tstop = true, stop_at_next_tstop = true,
            tstops = [0.5], callback, options...
        )
        st = initial_state(n)
        sol, out = n(X, P, st)
        @test flags == [(true, true)]
        @test sol.t == [0.0, 0.25, 0.5, 0.75, 0.9]

        rng = copy(st.rng)
        selected = 1
        for i in 2:(length(sol.t) - 1)
            rand(rng, 1:i) == 1 && (selected = i)
        end
        t, u = sol.t[selected], sol.u[selected]
        @test t + 0.25 < last(span)

        function probe(q)
            rhs(x, p, t) = only(p) .* x
            prob = ODEProblem(rhs, u, (t, t + 0.25), q)
            integ = init(prob, Tsit5(); options...)
            step!(integ)
            @test integ.stats.naccept == 1
            return OrdinaryDiffEqCore.get_EEst(integ) * abs(integ.t - integ.tprev), integ.stats.nf
        end
        expected, nf = probe(P)
        @test out.reg_val ≈ expected rtol = 1.0e-8
        @test out.nfe == sol.stats.nf + nf
        h = 1.0e-5
        fd = (first(probe(P .+ h)) - first(probe(P .- h))) / (2h)
        ad = only(only(Zygote.gradient(p -> last(n(X, p, st)).reg_val, P)))
        @test ad ≈ fd rtol = 2.0e-4
    end

    @testset "Sampling on the completed trajectory" begin
        stop = 0.1
        callback = DiscreteCallback(
            (u, t, integrator) -> t == stop, SciMLBase.terminate!;
            save_positions = (false, false)
        )
        options = (; dt = stop, TOLERANCES...)
        n = NeuralODE(
            LinearRegularizationRHS(), TSPAN, Tsit5();
            regularize = :unbiased, tstops = [stop], callback, dense = false, options...
        )
        st = initial_state(n)
        t = stop * rand(copy(st.rng), Float64)
        reference = solve(
            ODEProblem((x, p, t) -> only(p) .* x, X, (0.0, stop), P), Tsit5(); options...
        )
        local_prob = ODEProblem((x, p, t) -> only(p) .* x, reference(t), (t, stop), P)
        local_step = init(local_prob, Tsit5(); options...)
        step!(local_step)
        expected = OrdinaryDiffEqCore.get_EEst(local_step) * (stop - t)
        @test expected > 0

        sol, out = n(X, P, st)
        @test sol.retcode == SciMLBase.ReturnCode.Terminated
        @test last(sol.t) == stop
        @test out.reg_val ≈ expected rtol = 1.0e-7
        @test out.nfe == sol.stats.nf + local_step.stats.nf

        hidden = NeuralODE(
            LinearRegularizationRHS(), TSPAN, Tsit5();
            regularize = :unbiased, tstops = [stop], callback,
            dense = false, save_on = false, save_start = false, save_end = false, options...
        )
        hidden_st = initial_state(hidden)
        hidden_sol, hidden_out = hidden(X, P, hidden_st)
        @test isempty(hidden_sol.t)
        @test hidden_out.reg_val == out.reg_val
        hidden_dp = only(only(Zygote.gradient(q -> last(hidden(X, q, hidden_st)).reg_val, P)))
        @test isfinite(hidden_dp) && !iszero(hidden_dp)
    end

    @testset "Owned task-local sampling RNG" begin
        rng = Random.default_rng()
        snapshot = copy(rng)
        n = NeuralODE(
            LinearRegularizationRHS(), TSPAN, Tsit5();
            regularize = :unbiased, dt = 0.5, TOLERANCES...
        )
        st = Lux.initialstates(rng, n)
        _, first_out = n(X, P, st)
        _, second_out = n(X, P, st)
        @test st.rng isa Xoshiro
        @test first_out.reg_val == second_out.reg_val
        @test first_out.rng == second_out.rng
        @test copy(rng) == snapshot
    end

    @testset "User callback save positions ($mode)" for mode in (:biased, :unbiased)
        tstop = 0.4
        callback = DiscreteCallback(
            (u, t, integrator) -> t == tstop, integrator -> (integrator.u .*= 2);
            save_positions = (true, true)
        )
        span = (0.0, 0.5)
        options = (; dt = tstop, tstops = [tstop], callback, dense = false, TOLERANCES...)
        reference = solve(
            ODEProblem((u, p, t) -> only(p) .* u, X, span, P), Tsit5(); options...
        )
        n = NeuralODE(LinearRegularizationRHS(), span, Tsit5(); regularize = mode, options...)
        sol, out = n(X, P, initial_state(n))
        @test count(==(tstop), sol.t) == 2
        @test sol.t == reference.t
        @test sol.u == reference.u
        @test out.reg_val > 0
    end

    @testset "Empty completed interval ($mode)" for mode in (:biased, :unbiased)
        callback = DiscreteCallback(
            (u, t, integrator) -> false, identity;
            initialize = (c, u, t, integrator) -> SciMLBase.terminate!(integrator),
            save_positions = (false, false)
        )
        n = NeuralODE(
            LinearRegularizationRHS(), TSPAN, Tsit5();
            regularize = mode, dt = 0.1, callback, TOLERANCES...
        )
        st = initial_state(n)
        sol, out = n(X, P, st)
        @test sol.retcode == SciMLBase.ReturnCode.Terminated
        @test iszero(sol.stats.naccept)
        @test iszero(out.reg_val)
        @test out.rng == st.rng
        @test out.nfe == sol.stats.nf
    end
end

@testset "NamedTuple and ComponentArray losses ($mode)" for mode in (:biased, :unbiased)
    model = Lux.Dense(1 => 1; init_weight = Lux.ones32)
    span = (0.0f0, 0.5f0)
    x = Float32[2]
    options = (; regularize = mode, dt = 0.5f0, abstol = 0.01f0, reltol = 0.0f0)
    n = NeuralODE(model, span, Tsit5(); options...)
    named, st = Lux.setup(Xoshiro(123), n)
    flat = ComponentArray(named)
    penalty(p) = last(n(x, p, st)).reg_val
    endpoint(p) = sum(last(first(n(x, p, st)).u))
    function combined(node, p)
        sol, out = node(x, p, st)
        return sum(last(sol.u)) + out.reg_val
    end
    @test named isa NamedTuple
    @test penalty(named) == penalty(flat) > 0
    flat_penalty = only(Zygote.gradient(penalty, flat))
    @test !iszero(flat_penalty)
    flat_combined = only(Zygote.gradient(p -> combined(n, p), flat))
    @test flat_combined ≈ only(Zygote.gradient(endpoint, flat)) + flat_penalty
    @test ComponentArray(only(Zygote.gradient(penalty, named))) ≈ flat_penalty
    @test_throws r"ComponentArray.*GaussAdjoint" Zygote.gradient(p -> combined(n, p), named)

    gauss = NeuralODE(
        model, span, Tsit5(); options..., sensealg = GaussAdjoint(; autojacvec = ZygoteVJP())
    )
    @test ComponentArray(only(Zygote.gradient(p -> combined(gauss, p), named))) ≈
        flat_combined rtol = 2.0f-4
end

@testset "Failed solve and intentional termination ($mode)" for mode in (:biased, :unbiased)
    options = (; regularize = mode, dt = 0.1, maxiters = 1, TOLERANCES...)
    n = NeuralODE(LinearRegularizationRHS(), TSPAN, Tsit5(); options...)
    sol, out = n(X, P, initial_state(n))
    @test sol.retcode == SciMLBase.ReturnCode.MaxIters
    @test sol.stats.naccept == 1
    @test isnan(out.reg_val)
    @test out.nfe == sol.stats.nf

    callback = DiscreteCallback(
        (u, t, integrator) -> t == 0.1, SciMLBase.terminate!;
        save_positions = (false, false)
    )
    stopped = NeuralODE(LinearRegularizationRHS(), TSPAN, Tsit5(); options..., callback)
    stopped_sol, stopped_out = stopped(X, P, initial_state(stopped))
    @test stopped_sol.retcode == SciMLBase.ReturnCode.Terminated
    @test isfinite(stopped_out.reg_val) && stopped_out.reg_val > 0
    @test stopped_out.nfe > stopped_sol.stats.nf
end

@testset "Callable time span ($mode)" for mode in (:biased, :unbiased)
    span(p) = (0.0, only(p))
    options = (; regularize = mode, dt = 0.25, TOLERANCES...)
    model = LinearRegularizationRHS()
    n = NeuralODE(model, span, Tsit5(); options...)
    fixed = NeuralODE(model, span(P), Tsit5(); options...)
    st = initial_state(n)
    sol, out = n(X, P, st)
    fixed_sol, fixed_out = fixed(X, P, st)
    @test SciMLBase.successful_retcode(sol)
    @test sol.t == fixed_sol.t
    @test sol.u == fixed_sol.u
    @test out.reg_val == fixed_out.reg_val > 0
    @test out.nfe == fixed_out.nfe
    p2 = [0.5]
    @test last(first(n(X, p2, st)).t) == last(span(p2))
    penalty(node, p) = last(node(X, p, st)).reg_val
    @test only(Zygote.gradient(p -> penalty(n, p), P)) ≈
        only(Zygote.gradient(p -> penalty(fixed, p), P))
    @test_throws r"nonzero time span" n(X, [0.0], st)
end

@testset "StatefulLuxLayer with Float64 NeuralODE ($mode)" for mode in (nothing, :none, :biased, :unbiased)
    options = mode === nothing ? (;) : (; regularize = mode)
    span = (0.0, 0.5)
    node = NeuralODE(LinearRegularizationRHS(), span, Tsit5(); options..., dt = 0.5, TOLERANCES...)
    @test LuxCore.preserves_state_type(node) == (mode in (nothing, :none))
    wrapped = StatefulLuxLayer(node, P, initial_state(node))
    sol = wrapped(X)
    @test SciMLBase.successful_retcode(sol)
    @test eltype(last(sol.u)) === Float64
    @test only(last(sol.u)) ≈ 2exp(0.5) rtol = 2.0e-6
end
