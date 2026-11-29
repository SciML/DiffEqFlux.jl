using DiffEqFlux, OrdinaryDiffEqTsit5, Random, Test, Zygote
using OrdinaryDiffEqTsit5: SciMLBase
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
        rng = Xoshiro(123)
        p = ComponentArray(Lux.initialparameters(rng, model))
        ordinary = NeuralODE(model, TSPAN, Tsit5())
        reference_st = initial_state(ordinary)
        reference, _ = ordinary(X, p, reference_st)
        reference_dp = only(Zygote.gradient(q -> sum(first(ordinary(X, q, reference_st))), p))
        for mode in (:none, :biased, :unbiased)
            n = NeuralODE(model, TSPAN, Tsit5(); regularize = mode)
            st = initial_state(n)
            mode === :none || (st = Lux.testmode(st))
            sol, out = n(X, p, st)
            @test sol.t == reference.t
            @test sol.u == reference.u
            @test iszero(out.reg_val)
            @test out.rng == st.rng
            @test only(Zygote.gradient(q -> sum(first(n(X, q, st))), p)) == reference_dp
        end
    end

    @testset "Explicit time input" begin
        n = NeuralODE(
            TimeConditionedRHS(), TSPAN, Tsit5(); time_conditioned = true,
            regularize = :none, saveat = 0.25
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
