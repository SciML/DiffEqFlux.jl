module DiffEqFluxOrdinaryDiffEqTsit5Ext

import DiffEqFlux: check_regularization_algorithm, error_estimate_regularization
import ChainRulesCore as CRC
using SciMLBase: DEIntegrator, step!
using DiffEqBase: ODE_DEFAULT_NORM
using OrdinaryDiffEqCore: get_EEst
import OrdinaryDiffEqTsit5
import OrdinaryDiffEqTsit5: Tsit5

check_regularization_algorithm(::Tsit5) = nothing

component_norm(norm, u, t) = norm(u, t)
# The solver's default norm includes dual partials in the magnitude it measures.
# For the differentiated broadcast, use the default norm's scalar primal formula.
component_norm(::typeof(ODE_DEFAULT_NORM), u::Union{Real, Complex}, t) = abs(u)

replay_norm(norm, residuals, t) = norm(residuals, t)

function CRC.rrule(
        config::CRC.RuleConfig{>:CRC.HasReverseMode}, ::typeof(replay_norm),
        norm::typeof(ODE_DEFAULT_NORM), residuals, t
    )
    value, back = CRC.rrule_via_ad(config, norm, residuals, t)
    function replay_norm_pullback(Δ)
        # Select the zero subgradient of the RMS norm at an exactly zero residual.
        dresiduals = iszero(value) ? zero(residuals) : back(Δ)[2]
        return CRC.NoTangent(), CRC.NoTangent(), dresiduals, CRC.NoTangent()
    end
    return value, replay_norm_pullback
end

function _tsit5_error_estimate_regularization(
        uprev, rhs, p, t, dt, abstol, reltol, internalnorm
    )
    tab = OrdinaryDiffEqTsit5.Tsit5ConstantCacheActual(eltype(uprev), typeof(one(t)))
    (;
        c1, c2, c3, c4, a21, a31, a32, a41, a42, a43, a51, a52, a53, a54,
        a61, a62, a63, a64, a65, a71, a72, a73, a74, a75, a76,
        btilde1, btilde2, btilde3, btilde4, btilde5, btilde6, btilde7,
    ) = tab

    k1 = rhs(uprev, p, t)
    k2 = rhs((@. uprev + dt * a21 * k1), p, t + c1 * dt)
    k3 = rhs((@. uprev + dt * (a31 * k1 + a32 * k2)), p, t + c2 * dt)
    k4 = rhs((@. uprev + dt * (a41 * k1 + a42 * k2 + a43 * k3)), p, t + c3 * dt)
    k5 = rhs((@. uprev + dt * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4)), p, t + c4 * dt)
    g6 = @. uprev + dt * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5)
    k6 = rhs(g6, p, t + dt)
    unew = @. uprev +
        dt * (a71 * k1 + a72 * k2 + a73 * k3 + a74 * k4 + a75 * k5 + a76 * k6)
    k7 = rhs(unew, p, t + dt)
    utilde = @. dt * (
        btilde1 * k1 + btilde2 * k2 + btilde3 * k3 + btilde4 * k4 +
            btilde5 * k5 + btilde6 * k6 + btilde7 * k7
    )
    scalar_norm(u) = component_norm(internalnorm, u, t)
    residuals = @. utilde / (abstol + max(scalar_norm(uprev), scalar_norm(unew)) * reltol)
    return replay_norm(internalnorm, residuals, t)
end

function error_estimate_regularization(integrator::DEIntegrator{Alg}, p, stage_dt) where {Alg <: Tsit5}
    integrator.opts.adaptive ||
        throw(ArgumentError("NeuralODE local regularization requires adaptive=true."))
    accepted_before = integrator.stats.naccept
    step!(integrator)
    integrator.stats.naccept == accepted_before + 1 ||
        error("The NeuralODE local regularization probe requires exactly one accepted step.")
    dt = integrator.t - integrator.tprev
    return get_EEst(integrator) * abs(dt), integrator.stats.nf
end

function CRC.rrule(
        config::CRC.RuleConfig{>:CRC.HasReverseMode},
        ::typeof(error_estimate_regularization),
        integrator::DEIntegrator{Alg},
        p,
        stage_dt
    ) where {Alg <: Tsit5}
    uprev = copy(integrator.u)
    t = integrator.t
    (; abstol, reltol, internalnorm) = integrator.opts
    rhs = integrator.f
    y = error_estimate_regularization(integrator, p, stage_dt)
    dt = stage_dt[]
    # The penalty weights the replayed error estimate by the solver's elapsed time.
    elapsed = abs(integrator.t - integrator.tprev)

    function error_estimate_regularization_pullback(Delta)
        _, back = CRC.rrule_via_ad(
            config,
            p -> _tsit5_error_estimate_regularization(
                uprev, rhs, p, t, dt, abstol, reltol, internalnorm
            ),
            p,
        )
        d = back(elapsed * first(Delta))
        dp = d[2]
        return CRC.NoTangent(), CRC.NoTangent(), dp, CRC.NoTangent()
    end
    return y, error_estimate_regularization_pullback
end

end
