using DiffEqFlux: DiffEqFlux, Lux, NeuralODE
using OrdinaryDiffEq: Tsit5
using Random: AbstractRNG, Xoshiro
using SciMLBase: successful_retcode
using Test

struct ConstantForcing{P} <: Lux.AbstractLuxLayer
    forcing::P
end

Lux.initialparameters(::AbstractRNG, model::ConstantForcing) = (; forcing = model.forcing)
(::ConstantForcing)(u, ps, st) = (ps.forcing .* one.(u), st)

@testset "Complex constant Fourier mode" begin
    tspan = (0.0, 1.0)
    forcing = 2.0 + 3.0im

    @testset "$layout parameter" for (layout, parameter, expected) in (
            ("Scalar", forcing, [forcing]),
            ("Vector", [forcing, -forcing], [forcing, -forcing]),
        )
        model = ConstantForcing(parameter)
        basis = DiffEqFlux.FourierBasis{1}()
        galerkin = DiffEqFlux.GalerkinNeuralODE(model, basis, tspan, Tsit5())
        ordinary = NeuralODE(model, tspan, Tsit5())
        u0 = zero(expected)

        ps, st = Lux.setup(Xoshiro(0), ordinary)
        ordinary_sol, _ = ordinary(u0, ps, st)
        @test successful_retcode(ordinary_sol)
        @test ordinary_sol.u[end] ≈ expected

        coefficients, st = Lux.setup(Xoshiro(0), galerkin)
        galerkin_sol, _ = galerkin(u0, coefficients, st)
        @test successful_retcode(galerkin_sol)
        @test galerkin_sol.u[end] ≈ expected
    end
end
