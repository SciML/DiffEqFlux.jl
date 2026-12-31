using DiffEqFlux, Lux, Zygote, Enzyme, Distances, Distributions, DistributionsAD, Optimization,
    LinearAlgebra, OrdinaryDiffEq, Random, Test, OptimizationOptimisers,
    Statistics, ComponentArrays
using Optimisers: Adam

Random.seed!(1999)

# Outer reverse-mode Enzyme. Runtime activity is required (plain `AutoEnzyme()` throws
# `EnzymeRuntimeActivityError`). The adjoint's inner VJP stays the layer's `ZygoteVJP` and
# the Jacobian-trace method is unchanged.
const EnzymeReverse = Optimization.AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))

function callback(adtype)
    return function (p, l)
        @info "[FFJORD $(nameof(typeof(adtype)))] Loss: $(l)"
        return false
    end
end

@testset "Smoke test for FFJORD" begin
    nn = Chain(Dense(1, 1, tanh))
    tspan = (0.0f0, 1.0f0)
    ffjord_mdl = FFJORD(nn, tspan, (1,), Tsit5())
    ps, st = Lux.setup(Xoshiro(0), ffjord_mdl)
    ps = ComponentArray(ps)

    data_dist = Beta(2.0f0, 2.0f0)
    train_data = Float32.(rand(data_dist, 1, 100))

    function loss(model, θ)
        logpx, λ₁, λ₂ = model(train_data, θ)
        return -mean(logpx)
    end

    @testset "ADType: $(adtype)" for adtype in (
            Optimization.AutoForwardDiff(),
            Optimization.AutoReverseDiff(), Optimization.AutoTracker(),
            Optimization.AutoZygote(), EnzymeReverse, Optimization.AutoFiniteDiff(),
        )
        @testset "regularize = $(regularize) & monte_carlo = $(monte_carlo)" for regularize in
                (
                    true, false,
                ),
                monte_carlo in (true, false)

            @info "regularize = $(regularize) & monte_carlo = $(monte_carlo)"
            st_ = (; st..., regularize, monte_carlo)
            model = StatefulLuxLayer{true}(ffjord_mdl, nothing, st_)
            optf = Optimization.OptimizationFunction((θ, _) -> loss(model, θ), adtype)
            optprob = Optimization.OptimizationProblem(optf, ps)
            @test !isnothing(
                Optimization.solve(
                    optprob, Adam(0.1); callback = callback(adtype), maxiters = 3
                )
            ) broken = (
                adtype isa
                    Optimization.AutoTracker
            )
        end
    end
end

@testset "Smoke test for FFJORDDistribution (sampling & pdf)" begin
    nn = Chain(Dense(1, 1, tanh))
    tspan = (0.0f0, 1.0f0)
    ffjord_mdl = FFJORD(nn, tspan, (1,), Tsit5())
    ps, st = Lux.setup(Xoshiro(0), ffjord_mdl)
    ps = ComponentArray(ps)

    regularize = false
    monte_carlo = false

    data_dist = Beta(2.0f0, 2.0f0)
    train_data = Float32.(rand(data_dist, 1, 100))

    function loss(model, θ)
        logpx, λ₁, λ₂ = model(train_data, θ)
        return -mean(logpx)
    end

    adtype = EnzymeReverse

    st_ = (; st..., regularize, monte_carlo)
    model = StatefulLuxLayer{true}(ffjord_mdl, nothing, st_)

    optf = Optimization.OptimizationFunction((θ, _) -> loss(model, θ), adtype)
    optprob = Optimization.OptimizationProblem(optf, ps)
    res = Optimization.solve(optprob, Adam(0.1); callback = callback(adtype), maxiters = 10)

    ffjord_d = FFJORDDistribution(ffjord_mdl, res.u, st_)

    @test !isnothing(pdf(ffjord_d, train_data))
    @test !isnothing(rand(ffjord_d))
    @test !isnothing(rand(ffjord_d, 10))
end

@testset "Test for default base distribution and deterministic trace FFJORD" begin
    nn = Chain(Dense(1, 1, tanh))
    tspan = (0.0f0, 1.0f0)
    ffjord_mdl = FFJORD(nn, tspan, (1,), Tsit5())
    ps, st = Lux.setup(Xoshiro(0), ffjord_mdl)
    ps = ComponentArray(ps)

    regularize = false
    monte_carlo = false

    data_dist = Beta(7.0f0, 7.0f0)
    train_data = Float32.(rand(data_dist, 1, 100))
    test_data = Float32.(rand(data_dist, 1, 100))

    function loss(model, θ)
        logpx, λ₁, λ₂ = model(train_data, θ)
        return -mean(logpx)
    end

    adtype = EnzymeReverse
    st_ = (; st..., regularize, monte_carlo)
    model = StatefulLuxLayer{true}(ffjord_mdl, nothing, st_)

    optf = Optimization.OptimizationFunction((θ, _) -> loss(model, θ), adtype)
    optprob = Optimization.OptimizationProblem(optf, ps)
    res = Optimization.solve(optprob, Adam(0.1); callback = callback(adtype), maxiters = 10)

    actual_pdf = pdf.(data_dist, test_data)
    learned_pdf = exp.(model(test_data, res.u)[1])

    @test ps != res.u
    @test totalvariation(learned_pdf, actual_pdf) / size(test_data, 2) < 0.9
end

@testset "Test for alternative base distribution and deterministic trace FFJORD" begin
    nn = Chain(Dense(1, 3, tanh), Dense(3, 1, tanh))
    tspan = (0.0f0, 1.0f0)
    ffjord_mdl = FFJORD(
        nn, tspan, (1,), Tsit5(); basedist = MvNormal([0.0f0], Diagonal([4.0f0]))
    )
    ps, st = Lux.setup(Xoshiro(0), ffjord_mdl)
    ps = ComponentArray(ps)

    regularize = false
    monte_carlo = false

    data_dist = Normal(6.0f0, 0.7f0)
    train_data = Float32.(rand(data_dist, 1, 100))
    test_data = Float32.(rand(data_dist, 1, 100))

    function loss(model, θ)
        logpx, λ₁, λ₂ = model(train_data, θ)
        return -mean(logpx)
    end

    adtype = EnzymeReverse
    st_ = (; st..., regularize, monte_carlo)
    model = StatefulLuxLayer{true}(ffjord_mdl, nothing, st_)

    optf = Optimization.OptimizationFunction((θ, _) -> loss(model, θ), adtype)
    optprob = Optimization.OptimizationProblem(optf, ps)
    res = Optimization.solve(optprob, Adam(0.1); callback = callback(adtype), maxiters = 30)

    actual_pdf = pdf.(data_dist, test_data)
    learned_pdf = exp.(model(test_data, res.u)[1])

    @test ps != res.u
    @test totalvariation(learned_pdf, actual_pdf) / size(test_data, 2) < 0.25
end

@testset "Test for multivariate distribution and deterministic trace FFJORD" begin
    nn = Chain(Dense(2, 2, tanh))
    tspan = (0.0f0, 1.0f0)
    ffjord_mdl = FFJORD(nn, tspan, (2,), Tsit5())
    ps, st = Lux.setup(Xoshiro(0), ffjord_mdl)
    ps = ComponentArray(ps)

    regularize = false
    monte_carlo = false

    μ = ones(Float32, 2)
    Σ = Diagonal([7.0f0, 7.0f0])
    data_dist = MvNormal(μ, Σ)
    train_data = Float32.(rand(data_dist, 100))
    test_data = Float32.(rand(data_dist, 100))

    function loss(model, θ)
        logpx, λ₁, λ₂ = model(train_data, θ)
        return -mean(logpx)
    end

    adtype = EnzymeReverse
    st_ = (; st..., regularize, monte_carlo)
    model = StatefulLuxLayer{true}(ffjord_mdl, nothing, st_)

    optf = Optimization.OptimizationFunction((θ, _) -> loss(model, θ), adtype)
    optprob = Optimization.OptimizationProblem(optf, ps)
    res = Optimization.solve(
        optprob, Adam(0.01); callback = callback(adtype), maxiters = 30
    )

    actual_pdf = pdf(data_dist, test_data)
    learned_pdf = exp.(model(test_data, res.u)[1])

    @test ps != res.u
    @test totalvariation(learned_pdf, actual_pdf) / size(test_data, 2) < 0.25
end

@testset "Test for multivariate distribution and FFJORD with regularizers" begin
    nn = Chain(Dense(2, 2, tanh))
    tspan = (0.0f0, 1.0f0)
    ffjord_mdl = FFJORD(nn, tspan, (2,), Tsit5())
    ps, st = Lux.setup(Xoshiro(0), ffjord_mdl)
    ps = ComponentArray(ps) .* 0.001f0

    regularize = true
    monte_carlo = true

    μ = ones(Float32, 2)
    Σ = Diagonal([7.0f0, 7.0f0])
    data_dist = MvNormal(μ, Σ)
    train_data = Float32.(rand(data_dist, 100))
    test_data = Float32.(rand(data_dist, 100))

    function loss(model, θ)
        logpx, λ₁, λ₂ = model(train_data, θ)
        return -mean(logpx)
    end

    adtype = EnzymeReverse
    st_ = (; st..., regularize, monte_carlo)
    model = StatefulLuxLayer{true}(ffjord_mdl, nothing, st_)

    optf = Optimization.OptimizationFunction((θ, _) -> loss(model, θ), adtype)
    optprob = Optimization.OptimizationProblem(optf, ps)
    res = Optimization.solve(
        optprob, Adam(0.01); callback = callback(adtype), maxiters = 30
    )

    actual_pdf = pdf(data_dist, test_data)
    learned_pdf = exp.(model(test_data, res.u)[1])

    @test ps != res.u
    @test totalvariation(learned_pdf, actual_pdf) / size(test_data, 2) < 0.25
end

@testset "FFJORD regularizers per sample" begin
    model = FFJORD(Dense(2 => 2), (0.0f0, 1.0f0), (2,), Tsit5())
    ps, st = Lux.setup(Xoshiro(0), model)
    # A constant drift gives unit-time energy 1² + 2² and a zero Jacobian for every probe.
    p = ComponentArray(ps)
    fill!(p.weight, 0)
    p.bias .= Float32[1, 2]

    @testset "batch=$b, monte_carlo=$mc, regularize=$reg" for b in (1, 7),
            mc in (false, true), reg in (false, true)
        x = reshape(Float32.(1:(2 * b)), 2, b)
        (logpx, energy, jac), _ = model(x, p, (; st..., regularize = reg, monte_carlo = mc))
        @test size(logpx) == (1, b)
        @test size(energy) == size(jac) == size(logpx)
        @test logpx ≈ -sum(abs2, x .+ [1, 2]; dims = 1) ./ 2 .- log(2π)
        @test energy ≈ fill(reg ? 5.0f0 : 0.0f0, 1, b)
        @test iszero(jac)
    end
end
