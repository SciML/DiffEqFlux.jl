using DiffEqFlux, Lux, ComponentArrays, Random, Optimization,
    OptimizationOptimisers, OrdinaryDiffEq, Test
using Optimisers: Adam
import Enzyme

@testset "Second Order Neural ODE" begin
    rng = Xoshiro(0)
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse)

    u0 = Float32[0.0; 2.0]
    du0 = Float32[0.0; 0.0]
    tspan = (0.0f0, 1.0f0)
    t = range(tspan[1], tspan[2]; length = 20)

    model = Chain(Dense(2, 50, tanh), Dense(50, 2))
    p, st = Lux.setup(rng, model)
    p = ComponentArray(p)
    ff(du, u, p, t) = first(model(u, p, st))
    prob = SecondOrderODEProblem{false}(ff, du0, u0, tspan, p)

    correct_pos = Float32.(
        transpose(
            hcat(
                collect(0:0.05:1)[2:end], collect(2:-0.05:1)[2:end]
            )
        )
    )

    function callback(p, l)
        @info "[SecondOrderODE] Loss: $l"
        return l < 0.01
    end

    @testset "$(nameof(typeof(sensealg)))" for sensealg in (
            InterpolatingAdjoint(; autojacvec = EnzymeVJP(; mode)),
            QuadratureAdjoint(; autojacvec = EnzymeVJP(; mode)),
            BacksolveAdjoint(; autojacvec = EnzymeVJP(; mode)),
        )
        function predict(p)
            return Array(solve(prob, Tsit5(); p, saveat = t, sensealg))
        end

        function loss_n_ode(p)
            pred = predict(p)
            return sum(abs2, correct_pos .- pred[1:2, :])
        end

        l1 = loss_n_ode(p)
        optfunc = Optimization.OptimizationFunction(
            (x, p) -> loss_n_ode(x), Optimization.AutoEnzyme(; mode)
        )
        optprob = Optimization.OptimizationProblem(optfunc, p)
        res = Optimization.solve(optprob, Adam(0.01f0); callback = callback, maxiters = 100)
        l2 = loss_n_ode(res.u)
        @test l2 < l1
    end
end
