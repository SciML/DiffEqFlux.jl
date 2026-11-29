using DiffEqFlux, OrdinaryDiffEqTsit5, Random, Test, Zygote
using OrdinaryDiffEqTsit5: OrdinaryDiffEqCore, SciMLBase

struct LinearTimeModel <: AbstractLuxLayer end
(::LinearTimeModel)((u, t), p, st) = (only(p) .* u, st)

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
            integrator = Zygote.ignore() do
                probe(p, X, tspan; dt = proposed_dt, options...)
            end
            return first(DiffEqFlux.error_estimate_regularization(integrator, p))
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
