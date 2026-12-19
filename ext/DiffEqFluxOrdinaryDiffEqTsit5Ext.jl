module DiffEqFluxOrdinaryDiffEqTsit5Ext

import DiffEqFlux: check_regularization_algorithm, error_estimate_regularization
import ChainRulesCore as CRC
using SciMLBase: DEIntegrator, step!
using DiffEqBase: ODE_DEFAULT_NORM
using OrdinaryDiffEqCore: constvalue, get_EEst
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

# Tsitouras (2011), doi:10.1016/j.camwa.2011.06.002. Keep the full-precision
# coefficients for nonstandard numeric types and the solver rounding for Float32/64.
function tsit5_replay_tableau(::Type{T}, ::Type{Tt}) where {T, Tt}
    compiled = T <: Union{Float32, Float64} && Tt <: Union{Float32, Float64}
    return (;
        c1 = convert(Tt, 161 // 1000),
        c2 = convert(Tt, 327 // 1000),
        c3 = convert(Tt, 9 // 10),
        c4 = convert(Tt, big".9800255409045096857298102862870245954942137979563024768854764293221195950761080302604"),
        a21 = convert(T, 161 // 1000),
        a31 = convert(T, big"-.8480655492356988544426874250230774675121177393430391537369234245294192976164141156943e-2"),
        a32 = convert(T, big".3354806554923569885444268742502307746751211773934303915373692342452941929761641411569"),
        a41 = convert(T, big"2.897153057105493432130432594192938764924887287701866490314866693455023795137503079289"),
        a42 = convert(T, big"-6.359448489975074843148159912383825625952700647415626703305928850207288721235210244366"),
        a43 = convert(T, big"4.362295432869581411017727318190886861027813359713760212991062156752264926097707165077"),
        a51 = convert(T, big"5.325864828439256604428877920840511317836476253097040101202360397727981648835607691791"),
        a52 = convert(T, big"-11.74888356406282787774717033978577296188744178259862899288666928009020615663593781589"),
        a53 = convert(T, big"7.495539342889836208304604784564358155658679161518186721010132816213648793440552049753"),
        a54 = convert(T, big"-.9249506636175524925650207933207191611349983406029535244034750452930469056411389539635e-1"),
        a61 = convert(T, big"5.861455442946420028659251486982647890394337666164814434818157239052507339770711679748"),
        a62 = convert(T, big"-12.92096931784710929170611868178335939541780751955743459166312250439928519268343184452"),
        a63 = convert(T, big"8.159367898576158643180400794539253485181918321135053305748355423955009222648673734986"),
        a64 = convert(T, big"-.7158497328140099722453054252582973869127213147363544882721139659546372402303777878835e-1"),
        a65 = convert(T, big"-.2826905039406838290900305721271224146717633626879770007617876201276764571291579142206e-1"),
        a71 = convert(T, big".9646076681806522951816731316512876333711995238157997181903319145764851595234062815396e-1"),
        a72 = convert(T, 1 // 100),
        a73 = convert(T, big".4798896504144995747752495322905965199130404621990332488332634944254542060153074523509"),
        a74 = convert(T, big"1.379008574103741893192274821856872770756462643091360525934940067397245698027561293331"),
        a75 = convert(T, big"-3.290069515436080679901047585711363850115683290894936158531296799594813811049925401677"),
        a76 = convert(T, big"2.324710524099773982415355918398765796109060233222962411944060046314465391054716027841"),
        btilde1 = convert(T, compiled ? -0.00178001105222577714 : big"-1.780011052225771443378550607539534775944678804333659557637450799792588061629796e-03"),
        btilde2 = convert(T, big"-8.164344596567469032236360633546862401862537590159047610940604670770447527463931e-04"),
        btilde3 = convert(T, big"7.880878010261996010314727672526304238628733777103128603258129604952959142646516e-03"),
        btilde4 = convert(T, big"-1.44711007173262907537165147972635116720922712343167677619514233896760819649515e-01"),
        btilde5 = convert(T, big"5.823571654525552250199376106520421794260781239567387797673045438803694038950012e-01"),
        btilde6 = convert(T, big"-4.580821059291869466616365188325542974428047279788398179474684434732070620889539e-01"),
        btilde7 = convert(T, 1 // 66),
    )
end

function _tsit5_error_estimate_regularization(
        uprev, rhs, p, t, dt, abstol, reltol, internalnorm
    )
    state_type = constvalue(typeof(one(eltype(uprev))))
    time_type = constvalue(typeof(one(t)))
    tab = CRC.@ignore_derivatives tsit5_replay_tableau(state_type, time_type)
    (;
        c1, c2, c3, c4, a21, a31, a32, a41, a42, a43, a51, a52, a53, a54,
        a61, a62, a63, a64, a65, a71, a72, a73, a74, a75, a76,
        btilde1, btilde2, btilde3, btilde4, btilde5, btilde6, btilde7,
    ) = tab

    # Tsit5's @muladd rewrites the intermediate stage times to muladd(c, dt, t).
    k1 = rhs(uprev, p, t)
    k2 = rhs((@. uprev + dt * a21 * k1), p, muladd(c1, dt, t))
    k3 = rhs((@. uprev + dt * (a31 * k1 + a32 * k2)), p, muladd(c2, dt, t))
    k4 = rhs((@. uprev + dt * (a41 * k1 + a42 * k2 + a43 * k3)), p, muladd(c3, dt, t))
    k5 = rhs((@. uprev + dt * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4)), p, muladd(c4, dt, t))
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
