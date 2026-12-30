using DiffEqFlux, OrdinaryDiffEqTsit5, Random, Test, Zygote
using OrdinaryDiffEqTsit5: OrdinaryDiffEqCore, SciMLBase
using Unitful: @u_str

struct LinearTimeModel <: AbstractLuxLayer end
(::LinearTimeModel)((u, t), p, st) = (only(p) .* u, st)

struct NonautonomousModel <: AbstractLuxLayer end
nonautonomous_rhs(u, p, t) = (only(p) * (1 + t)) .* u
(::NonautonomousModel)((u, t), p, st) = (nonautonomous_rhs(u, p, t), st)

struct StagePulseModel <: AbstractLuxLayer
    time::Float32
end
stage_pulse(model, u, p, t) = only(p) .* (t === model.time ? u : zero(u))
(model::StagePulseModel)((u, t), p, st) = (stage_pulse(model, u, p, t), st)

const X = [2.0]
const P = [1.0]
const TSPAN = (0.0, 0.5)
const TOLERANCES = (; abstol = 0.01, reltol = 0.0)

linear_rhs(u, p, t) = only(p) .* u

function probe(p, u = X, tspan = TSPAN; kwargs...)
    return init(ODEProblem(linear_rhs, u, tspan, p), Tsit5(); kwargs...)
end

function solver_penalty(integrator)
    step!(integrator)
    dt = integrator.t - integrator.tprev
    return OrdinaryDiffEqCore.get_EEst(integrator) * abs(dt), dt
end

function centered_penalty_difference(p, u, t, dt; h = 1.0e-5, kwargs...)
    # Perturb only p. Keep the sampled state, time and accepted step fixed.
    function fixed_step_penalty(p)
        res, accepted_dt = solver_penalty(probe(p, u, (t, t + dt); dt, kwargs...))
        @test accepted_dt ≈ dt
        return res
    end
    return (fixed_step_penalty(p .+ h) - fixed_step_penalty(p .- h)) / (2h)
end

@testset "NeuralODE local regularization" begin
    @testset "Public mode $mode" for mode in (:none, :unbiased, :biased)
        n = NeuralODE(
            LinearTimeModel(), TSPAN, Tsit5(); regularize = mode, time_conditioned = true, dt = 0.5,
            saveat = [last(TSPAN)], TOLERANCES...
        )
        st = Lux.initialstates(Xoshiro(123), n)
        sol, out = n(X, P, st)
        @test SciMLBase.successful_retcode(sol)
        @test last(sol.u) ≈ X .* exp(last(TSPAN)) rtol = 2.0e-6
        if mode === :none
            @test iszero(out.reg_val)
            @test out.nfe == sol.stats.nf
        else
            t, u = if mode === :biased
                first(TSPAN), X
            else
                t = rand(copy(st.rng), Float64) * last(TSPAN)
                dense = solve(ODEProblem(linear_rhs, X, TSPAN, P), Tsit5(); dt = 0.5, TOLERANCES...)
                t, dense(t)
            end
            reference = probe(P, u, (t, last(TSPAN)); dt = 0.5, TOLERANCES...)
            expected, accepted_dt = solver_penalty(reference)
            @test isfinite(out.reg_val)
            @test out.reg_val ≈ expected rtol = 1.0e-9
            @test out.nfe == sol.stats.nf + reference.stats.nf
            penalty(p) = last(n(X, p, st)).reg_val
            derivative = only(only(Zygote.gradient(penalty, P)))
            finite_difference = centered_penalty_difference(P, u, t, accepted_dt; TOLERANCES...)
            @test derivative ≈ finite_difference rtol = 2.0e-4
        end
    end

    @testset "Local penalty derivative (proposed dt = $proposed_dt)" for (
            proposed_dt, options,
        ) in (
            (0.5, TOLERANCES),
            (0.8, (; abstol = 1.0e-12, reltol = 1.0e-10)),
        )
        tspan = (0.0, 1.0)
        reference = probe(P, X, tspan; dt = proposed_dt, options...)
        expected, accepted_dt = solver_penalty(reference)
        if proposed_dt == 0.5
            @test accepted_dt == proposed_dt
            @test iszero(reference.stats.nreject)
        else
            @test accepted_dt < proposed_dt
            @test reference.stats.nreject > 0
        end

        function penalty(p)
            integrator, stage_dt = Zygote.ignore() do
                prob = ODEProblem(linear_rhs, X, tspan, p)
                DiffEqFlux.init_regularization_probe(prob, (Tsit5(),); dt = proposed_dt, options...)
            end
            return first(DiffEqFlux.error_estimate_regularization(integrator, p, stage_dt))
        end

        # The smaller accepted step needs a larger perturbation to resolve its residual.
        h = reference.stats.nreject > 0 ? 1.0e-3 : 1.0e-5
        finite_difference = centered_penalty_difference(P, X, first(tspan), accepted_dt; h, options...)
        @test penalty(P) ≈ expected rtol = 1.0e-9
        derivative = only(only(Zygote.gradient(penalty, P)))
        @test derivative ≈ finite_difference rtol = 2.0e-4
    end

    @testset "Biased observer during Zygote pullback" begin
        n = NeuralODE(
            LinearTimeModel(), TSPAN, Tsit5(); regularize = :biased, time_conditioned = true, dt = 0.1,
            saveat = [last(TSPAN)], reltol = 1.0e-8, abstol = 1.0e-10
        )
        st = Lux.initialstates(Xoshiro(123), n)
        input_rng = copy(st.rng)
        endpoint(p) = sum(last(first(n(X, p, st)).u))
        penalty(p) = last(n(X, p, st)).reg_val
        observed_rng = Ref(st.rng)
        function combined(p)
            sol, out = n(X, p, st)
            Zygote.ignore() do
                observed_rng[] = out.rng
            end
            return sum(last(sol.u)) + out.reg_val
        end

        endpoint_dp = only(only(Zygote.gradient(endpoint, P)))
        penalty_dp = only(only(Zygote.gradient(penalty, P)))
        loss, back = Zygote.pullback(combined, P)
        output_rng = copy(observed_rng[])
        @test output_rng != input_rng
        combined_dp = only(only(back(one(loss))))
        @test endpoint_dp ≈ only(X) * last(TSPAN) * exp(last(TSPAN)) rtol = 1.0e-5
        @test combined_dp ≈ endpoint_dp + penalty_dp
        @test st.rng == input_rng
        @test observed_rng[] == output_rng
    end
end

@testset "Stage size and elapsed time ($label)" for (label, x, p, span, dt, dtmax, elapsed, options) in (
        (
            "Float32 rounded time", Float32[2], Float32[4], (1.0f6, 1.0f6 + 0.25f0),
            0.15f0, 0.15f0, 0.25f0, (; abstol = 0.01f0, reltol = 0.0f0),
        ),
        ("Float64 clipped dt", X, P, (0.0, 0.25), 0.8, 0.25, 0.25, TOLERANCES),
    )
    n = NeuralODE(
        LinearTimeModel(), span, Tsit5(); regularize = :biased, time_conditioned = true,
        dt, dtmax, options...
    )
    st = Lux.initialstates(Xoshiro(123), n)
    sol, out = n(x, p, st)
    @test sol.stats.naccept == 1
    @test iszero(sol.stats.nreject)
    primal = probe(p, x, span; dt, dtmax, options...)
    expected, actual_elapsed = solver_penalty(primal)
    @test actual_elapsed == elapsed
    @test out.reg_val ≈ expected

    function reference(q)
        # Use Float64 so rounding in the small embedded residual is below the FD signal.
        t, stage_dt = Float64(first(span)), Float64(dtmax)
        integrator = probe(q, Float64.(x), (t, t + stage_dt); dt = stage_dt, options...)
        step!(integrator)
        @test integrator.t - integrator.tprev ≈ stage_dt
        @test iszero(integrator.stats.nreject)
        return OrdinaryDiffEqCore.get_EEst(integrator) * abs(elapsed)
    end
    h = 1.0e-5
    fd = (reference(Float64.(p) .+ h) - reference(Float64.(p) .- h)) / (2h)
    ad = only(only(Zygote.gradient(q -> last(n(x, q, st)).reg_val, p)))
    @test ad ≈ fd rtol = (eltype(p) === Float32 ? 0.02 : 2.0e-4)
end

@testset "Reject Unitful states ($mode)" for mode in (:biased, :unbiased)
    x = [2.0u"m"]
    n = NeuralODE(
        LinearTimeModel(), TSPAN, Tsit5(); regularize = mode, time_conditioned = true,
        dt = 0.5, TOLERANCES...
    )
    st = Lux.initialstates(Xoshiro(123), n)
    @test_throws r"does not support unit-bearing states" n(x, P, st)
    @test_throws r"does not support unit-bearing states" Zygote.gradient(
        p -> last(n(x, p, st)).reg_val, P
    )
    sol, out = n(x, P, Lux.testmode(st))
    @test SciMLBase.successful_retcode(sol)
    @test iszero(out.reg_val)
    @test only(last(sol.u)) ≈ only(x) * exp(last(TSPAN)) rtol = 2.0e-6
end

@testset "Time-dependent penalty gradient ($mode)" for mode in (:biased, :unbiased)
    x, model, rhs = X, NonautonomousModel(), nonautonomous_rhs
    options = (; dt = 0.5, TOLERANCES...)
    n = NeuralODE(
        model, TSPAN, Tsit5(); regularize = mode, time_conditioned = true, options...
    )
    st = Lux.initialstates(Xoshiro(123), n)
    sol, out = n(x, P, st)
    @test SciMLBase.successful_retcode(sol)
    @test sol.stats.naccept == 1
    @test iszero(sol.stats.nreject)

    stop = last(TSPAN)
    t, u = if mode === :biased
        first(TSPAN), x
    else
        t = rand(copy(st.rng), Float64) * stop
        reference = solve(ODEProblem(rhs, x, TSPAN, P), Tsit5(); options...)
        t, reference(t)
    end
    function reference_penalty(p)
        integrator = init(ODEProblem(rhs, u, (t, stop), p), Tsit5(); dt = stop - t, TOLERANCES...)
        penalty, elapsed = solver_penalty(integrator)
        @test iszero(integrator.stats.nreject)
        @test elapsed ≈ stop - t
        return penalty
    end
    @test out.reg_val ≈ reference_penalty(P) rtol = 1.0e-8
    h = 1.0e-5
    fd = (reference_penalty(P .+ h) - reference_penalty(P .- h)) / (2h)
    @test !iszero(fd)
    ad = only(only(Zygote.gradient(p -> last(n(x, p, st)).reg_val, P)))
    @test ad ≈ fd rtol = 2.0e-4
end

@testset "Replay matches the Tsit5 stages at t = $t" for (t, dt) in (
        (0.31350487f0, 0.23180485f0), (0.40145315195259523, 0.29135432105659065),
        (big"0.0", big"0.5"),
    )
    ext = Base.get_extension(DiffEqFlux, :DiffEqFluxOrdinaryDiffEqTsit5Ext)
    T = typeof(t)
    x, p, tspan = T.(X), T.(P), (t, t + dt)
    abstol, reltol = T(0.01), zero(T)
    stages = Tuple{T, Vector{T}}[]
    function recording_rhs(u, p, t)
        push!(stages, (t, copy(u)))
        return nonautonomous_rhs(u, p, t)
    end
    probe = init(ODEProblem(recording_rhs, x, tspan, p), Tsit5(); dt, abstol, reltol)
    step!(probe)
    @test iszero(probe.stats.nreject)
    solver_stages = copy(stages)
    empty!(stages)

    replay = ext._tsit5_error_estimate_regularization(
        x, recording_rhs, p, t, dt, abstol, reltol, probe.opts.internalnorm
    )
    @test length(stages) == length(solver_stages) == 7
    replay_times, solver_times = Tuple(first.(stages)), Tuple(first.(solver_stages))
    # BigFloat uses value equality for separately allocated numbers.
    if T === BigFloat
        @test replay_times == solver_times
    else
        @test replay_times === solver_times
    end
    @test reduce(hcat, last.(stages)) ≈ reduce(hcat, last.(solver_stages))
    @test replay ≈ OrdinaryDiffEqCore.get_EEst(probe)
end

@testset "Float32 pulse at the fifth Tsit5 stage" begin
    t, dt = 0.31350487f0, 0.23180485f0
    x, p, span = Float32[2], Float32[1], (t, t + dt)
    options = (; dt, dtmax = dt, abstol = 1.0f0, reltol = 0.0f0)
    times = Float32[]
    function recording_rhs(u, p, time)
        push!(times, time)
        return zero(u)
    end
    step!(init(ODEProblem(recording_rhs, x, span, p), Tsit5(); options...))
    @test length(times) == 7
    model = StagePulseModel(times[5])

    function reference_penalty(q)
        rhs(u, p, time) = stage_pulse(model, u, p, time)
        integrator = init(ODEProblem(rhs, x, span, q), Tsit5(); options...)
        value, elapsed = solver_penalty(integrator)
        @test integrator.stats.naccept == 1 && iszero(integrator.stats.nreject)
        @test elapsed === dt
        return value
    end

    node = NeuralODE(model, span, Tsit5(); regularize = :biased, time_conditioned = true, options...)
    st = Lux.initialstates(Xoshiro(123), node)
    penalty(q) = last(node(x, q, st)).reg_val
    @test penalty(p) == reference_penalty(p) > 0
    h = 0.001f0
    fd = (reference_penalty(p .+ h) - reference_penalty(p .- h)) / (2h)
    @test fd ≈ 0.0625886f0 rtol = 2.0e-4
    ad = only(only(Zygote.gradient(penalty, p)))
    @test ad ≈ fd rtol = 2.0e-4
end

@testset "Initial state override and sampling ($mode)" for mode in (:biased, :unbiased)
    x = [4.0]
    steps = (; dt = 0.3, dtmax = 0.3, TOLERANCES...)
    options = (; regularize = mode, time_conditioned = true, steps...)
    model = LinearTimeModel()
    direct = NeuralODE(model, TSPAN, Tsit5(); options...)
    overridden = NeuralODE(model, TSPAN, Tsit5(); options..., u0 = x)
    st = Lux.initialstates(Xoshiro(83), direct)
    sol, out = overridden(X, P, st)
    direct_sol, direct_out = direct(x, P, st)
    reference = solve(ODEProblem(linear_rhs, x, TSPAN, P), Tsit5(); steps...)
    @test reference.t == [0.0, 0.3, 0.5]
    @test sol.t == direct_sol.t == reference.t
    @test sol.u == direct_sol.u == reference.u
    @test only(last(sol.u)) ≈ 4exp(0.5) rtol = 2.0e-6

    rng = Xoshiro(83)
    t, u = if mode === :biased
        @test rand(rng, 1:2) == 1
        reference.t[2], reference.u[2]
    else
        first_draw, second_draw = rand(rng, Float64), rand(rng, Float64)
        # The longer first interval retains the sample. Equal weights would replace it.
        @test 0.5 < second_draw < 0.3 / 0.5
        t = 0.3 * first_draw
        t, reference(t)
    end
    expected, _ = solver_penalty(probe(P, u, (t, last(TSPAN)); steps...))
    @test direct_out.reg_val ≈ expected rtol = 1.0e-8
    @test out.reg_val == direct_out.reg_val
end

@testset "Parameter override ($mode)" for mode in (:biased, :unbiased)
    options = (; regularize = mode, time_conditioned = true, dt = 0.5, TOLERANCES...)
    direct = NeuralODE(LinearTimeModel(), TSPAN, Tsit5(); options...)
    overridden = NeuralODE(LinearTimeModel(), TSPAN, Tsit5(); options..., p = [1.0])
    st = Lux.initialstates(Xoshiro(123), direct)
    q = [2.0]
    sol, out = overridden(X, q, st)
    @test out.reg_val == last(direct(X, [1.0], st)).reg_val > 0
    @test only(last(sol.u)) ≈ 2exp(0.5) rtol = 2.0e-6
    t = mode === :biased ? first(TSPAN) : last(TSPAN) * rand(Xoshiro(123), Float64)
    reference = solve(ODEProblem(linear_rhs, X, TSPAN, [1.0]), Tsit5(); dt = 0.5, TOLERANCES...)
    expected, _ = solver_penalty(probe([1.0], reference(t), (t, last(TSPAN)); dt = 0.5, TOLERANCES...))
    @test out.reg_val ≈ expected rtol = 1.0e-8

    penalty(p) = last(overridden(X, p, st)).reg_val
    h = 1.0e-5
    fd = (penalty(q .+ h) - penalty(q .- h)) / (2h)
    @test iszero(fd)
    ad = only(Zygote.gradient(penalty, q))
    @test only(something(ad, zero(q))) == fd
end

@testset "Penalty with every save flag disabled ($mode)" for mode in (:biased, :unbiased)
    options = (; regularize = mode, time_conditioned = true, dt = 0.5, TOLERANCES...)
    no_saves = (; save_everystep = false, save_start = false, save_end = false)
    model = LinearTimeModel()
    n = NeuralODE(model, TSPAN, Tsit5(); options..., no_saves...)
    st = Lux.initialstates(Xoshiro(123), n)
    sol, out = n(X, P, st)
    @test isempty(sol.t) && isempty(sol.u)
    @test sol.stats.naccept == 1 && iszero(sol.stats.nreject)

    t, u = if mode === :biased
        first(TSPAN), X
    else
        t = last(TSPAN) * rand(Xoshiro(123), Float64)
        reference = solve(ODEProblem(linear_rhs, X, TSPAN, P), Tsit5(); dt = 0.5, TOLERANCES...)
        t, reference(t)
    end
    expected, dt = solver_penalty(probe(P, u, (t, last(TSPAN)); dt = 0.5, TOLERANCES...))
    @test out.reg_val ≈ expected rtol = 1.0e-8
    fd = centered_penalty_difference(P, u, t, dt; TOLERANCES...)
    @test !iszero(fd)
    ad = only(only(Zygote.gradient(p -> last(n(X, p, st)).reg_val, P)))
    @test ad ≈ fd rtol = 2.0e-4

    # A saveat request still carries a differentiable trajectory with the flags off.
    saved = NeuralODE(model, TSPAN, Tsit5(); options..., no_saves..., dt = 0.25, saveat = [0.25])
    saved_sol, _ = saved(X, P, st)
    @test saved_sol.t == [0.25]
    @test only(only(saved_sol.u)) ≈ 2exp(0.25) rtol = 2.0e-6
    derivative = only(only(Zygote.gradient(p -> only(only(first(saved(X, p, st)).u)), P)))
    @test derivative ≈ 0.5exp(0.25) rtol = 1.0e-4
end
