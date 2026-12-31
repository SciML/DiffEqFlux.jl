using DiffEqFlux, Lux, ComponentArrays, Zygote, DelayDiffEq, OrdinaryDiffEq, StochasticDiffEq,
    Random, Test
import Enzyme
import Flux

rng = Xoshiro(0)

@testset "NeuralODE" begin
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
    interpolating_adjoint = InterpolatingAdjoint(; autojacvec = EnzymeVJP())
    backsolve_adjoint = BacksolveAdjoint(; autojacvec = EnzymeVJP())

    @testset "$(nnlib)" for nnlib in ("Flux", "Lux")
        mp = Float32[0.1, 0.1]
        x = Float32[2.0; 0.0]
        xs = Float32.(hcat([0.0; 0.0], [1.0; 0.0], [2.0; 0.0]))
        tspan = (0.0f0, 1.0f0)

        dudt = if nnlib == "Flux"
            Flux.Chain(Flux.Dense(2 => 50, tanh), Flux.Dense(50 => 2))
        else
            Chain(Dense(2 => 50, tanh), Dense(50 => 2))
        end

        aug_dudt = if nnlib == "Flux"
            Flux.Chain(Flux.Dense(4 => 50, tanh), Flux.Dense(50 => 4))
        else
            Chain(Dense(4 => 50, tanh), Dense(50 => 4))
        end

        @testset "u0: $(typeof(u0))" for u0 in (x, xs)
            @testset "kwargs: $(kwargs))" for kwargs in (
                    (; save_everystep = false, save_start = false),
                    (;
                        abstol = 1.0e-12, reltol = 1.0e-12,
                        save_everystep = false, save_start = false,
                    ),
                    (; save_everystep = false, save_start = false, sensealg = TrackerAdjoint()),
                    (;
                        save_everystep = false, save_start = false,
                        sensealg = BacksolveAdjoint(),
                    ),
                    (; saveat = 0.0f0:0.1f0:1.0f0),
                    (; saveat = 0.1f0),
                    (; saveat = 0.0f0:0.1f0:1.0f0, sensealg = TrackerAdjoint()),
                    (; saveat = 0.1f0, sensealg = TrackerAdjoint()),
                )
                sensealg = get(kwargs, :sensealg, interpolating_adjoint)
                if sensealg isa BacksolveAdjoint
                    sensealg = backsolve_adjoint
                end
                node = NeuralODE(dudt, tspan, Tsit5(); kwargs..., sensealg)
                pd, st = Lux.setup(rng, node)
                pd = ComponentArray(pd)
                grads = if sensealg isa TrackerAdjoint
                    Zygote.gradient(sum ∘ first ∘ node, u0, pd, st)
                else
                    Enzyme.gradient(mode, Enzyme.Const(sum ∘ first ∘ node), u0, pd, Enzyme.Const(st))
                end
                @test !iszero(grads[1])
                @test !iszero(grads[2])

                anode = AugmentedNDELayer(NeuralODE(aug_dudt, tspan, Tsit5(); kwargs...), 2)
                pd, st = Lux.setup(rng, anode)
                pd = ComponentArray(pd)
                grads = Zygote.gradient(sum ∘ first ∘ anode, u0, pd, st)
                @test !iszero(grads[1])
                @test !iszero(grads[2])
            end
        end
    end
end

@testset "NeuralDSDE" begin
    @testset "$(nnlib)" for nnlib in ("Flux", "Lux")
        mp = Float32[0.1, 0.1]
        x = Float32[2.0; 0.0]
        xs = Float32.(hcat([0.0; 0.0], [1.0; 0.0], [2.0; 0.0]))
        tspan = (0.0f0, 1.0f0)

        dudt = if nnlib == "Flux"
            Flux.Chain(Flux.Dense(2 => 50, tanh), Flux.Dense(50 => 2))
        else
            Chain(Dense(2 => 50, tanh), Dense(50 => 2))
        end

        aug_dudt = if nnlib == "Flux"
            Flux.Chain(Flux.Dense(4 => 50, tanh), Flux.Dense(50 => 4))
        else
            Chain(Dense(4 => 50, tanh), Dense(50 => 4))
        end

        diffusion = if nnlib == "Flux"
            Flux.Chain(Flux.Dense(2 => 50, tanh), Flux.Dense(50 => 2))
        else
            Chain(Dense(2 => 50, tanh), Dense(50 => 2))
        end

        aug_diffusion = if nnlib == "Flux"
            Flux.Chain(Flux.Dense(4 => 50, tanh), Flux.Dense(50 => 4))
        else
            Chain(Dense(4 => 50, tanh), Dense(50 => 4))
        end

        tspan = (0.0f0, 0.1f0)
        @testset "u0: $(typeof(u0)), solver: $(solver)" for u0 in (x, xs),
                solver in (EulerHeun(), LambaEM(), SOSRI())

            sode = NeuralDSDE(
                dudt, diffusion, tspan, solver; saveat = 0.0f0:0.01f0:0.1f0, dt = 0.01f0
            )
            pd, st = Lux.setup(rng, sode)
            pd = ComponentArray(pd)

            grads = Zygote.gradient(sum ∘ first ∘ sode, u0, pd, st)
            @test !iszero(grads[1])
            @test !iszero(grads[2])
            @test !iszero(grads[2][end])

            sode = NeuralDSDE(
                aug_dudt, aug_diffusion, tspan, solver;
                saveat = 0.0f0:0.01f0:0.1f0, dt = 0.01f0
            )
            anode = AugmentedNDELayer(sode, 2)
            pd, st = Lux.setup(rng, anode)
            pd = ComponentArray(pd)

            grads = Zygote.gradient(sum ∘ first ∘ anode, u0, pd, st)
            @test !iszero(grads[1])
            @test !iszero(grads[2])
            @test !iszero(grads[2][end])
        end
    end
end

@testset "NeuralSDE" begin
    @testset "$(nnlib)" for nnlib in ("Flux", "Lux")
        mp = Float32[0.1, 0.1]
        x = Float32[2.0; 0.0]
        xs = Float32.(hcat([0.0; 0.0], [1.0; 0.0], [2.0; 0.0]))
        tspan = (0.0f0, 1.0f0)

        dudt = if nnlib == "Flux"
            Flux.Chain(Flux.Dense(2 => 50, tanh), Flux.Dense(50 => 2))
        else
            Chain(Dense(2 => 50, tanh), Dense(50 => 2))
        end

        aug_dudt = if nnlib == "Flux"
            Flux.Chain(Flux.Dense(4 => 50, tanh), Flux.Dense(50 => 4))
        else
            Chain(Dense(4 => 50, tanh), Dense(50 => 4))
        end

        diffusion_sde = if nnlib == "Flux"
            Flux.Chain(
                Flux.Dense(2 => 50, tanh), Flux.Dense(50 => 4), x -> reshape(x, 2, 2)
            )
        else
            Chain(Dense(2 => 50, tanh), Dense(50 => 4), x -> reshape(x, 2, 2))
        end

        aug_diffusion_sde = if nnlib == "Flux"
            Flux.Chain(
                Flux.Dense(4 => 50, tanh), Flux.Dense(50 => 16), x -> reshape(x, 4, 4)
            )
        else
            Chain(Dense(4 => 50, tanh), Dense(50 => 16), x -> reshape(x, 4, 4))
        end

        @testset "u0: $(typeof(u0)), solver: $(solver)" for u0 in (x,),
                solver in (EulerHeun(), LambaEM())

            sode = NeuralSDE(
                dudt, diffusion_sde, tspan, 2, solver;
                saveat = 0.0f0:0.01f0:0.1f0, dt = 0.01f0
            )
            pd, st = Lux.setup(rng, sode)
            pd = ComponentArray(pd)

            grads = Zygote.gradient(sum ∘ first ∘ sode, u0, pd, st)
            @test !iszero(grads[1])
            @test !iszero(grads[2])
            @test !iszero(grads[2][end])

            sode = NeuralSDE(
                aug_dudt, aug_diffusion_sde, tspan, 4, solver;
                saveat = 0.0f0:0.01f0:0.1f0, dt = 0.01f0
            )
            anode = AugmentedNDELayer(sode, 2)
            pd, st = Lux.setup(rng, anode)
            pd = ComponentArray(pd)

            grads = Zygote.gradient(sum ∘ first ∘ anode, u0, pd, st)
            @test !iszero(grads[1])
            @test !iszero(grads[2])
            @test !iszero(grads[2][end])
        end
    end
end

@testset "NeuralCDDE" begin
    @testset "$(nnlib)" for nnlib in ("Flux", "Lux")
        mp = Float32[0.1, 0.1]
        x = Float32[2.0; 0.0]
        xs = Float32.(hcat([0.0; 0.0], [1.0; 0.0], [2.0; 0.0]))
        tspan = (0.0f0, 1.0f0)

        dudt = if nnlib == "Flux"
            Flux.Chain(Flux.Dense(6 => 50, tanh), Flux.Dense(50 => 2))
        else
            Chain(Dense(6 => 50, tanh), Dense(50 => 2))
        end

        aug_dudt = if nnlib == "Flux"
            Flux.Chain(Flux.Dense(12 => 50, tanh), Flux.Dense(50 => 4))
        else
            Chain(Dense(12 => 50, tanh), Dense(50 => 4))
        end

        @testset "NeuralCDDE u0: $(typeof(u0))" for u0 in (x, xs)
            dode = NeuralCDDE(
                dudt, (0.0f0, 2.0f0), (u, p, t) -> zero(u), (0.1f0, 0.2f0),
                MethodOfSteps(Tsit5()); saveat = 0.0f0:0.1f0:2.0f0
            )
            pd, st = Lux.setup(rng, dode)
            pd = ComponentArray(pd)

            grads = Zygote.gradient(sum ∘ first ∘ dode, u0, pd, st)
            @test !iszero(grads[1])
            @test !iszero(grads[2])

            dode = NeuralCDDE(
                aug_dudt, (0.0f0, 2.0f0), (u, p, t) -> zero(u), (0.1f0, 0.2f0),
                MethodOfSteps(Tsit5()); saveat = 0.0f0:0.1f0:2.0f0
            )
            anode = AugmentedNDELayer(dode, 2)
            pd, st = Lux.setup(rng, anode)
            pd = ComponentArray(pd)

            grads = Zygote.gradient(sum ∘ first ∘ anode, u0, pd, st)
            @test !iszero(grads[1])
            @test !iszero(grads[2])
        end
    end
end

@testset "DimMover" begin
    r = rand(2, 3, 4, 5)
    layer = DimMover()
    ps, st = Lux.setup(rng, layer)

    @test first(layer(r, ps, st))[:, :, :, 1] == r[:, :, 1, :]
end

# Fixtures for ODERNN checks against closed-form solutions: the cell adds its input to the
# hidden state, and the dynamics are dh/dt = 0.7h.
struct AdditiveCell <: Lux.AbstractLuxLayer end
(::AdditiveCell)(x::AbstractArray, ps, st) = ((x, (x,)), st)
(::AdditiveCell)((x, (h,))::Tuple, ps, st) = ((h .+ x, (h .+ x,)), st)

struct LinearGrowth <: Lux.AbstractLuxLayer end
(::LinearGrowth)(h, ps, st) = (0.7 .* h, st)

# A vector whose indices start at 0.
struct ZeroBasedVector{T} <: AbstractVector{T}
    v::Vector{T}
end
Base.size(z::ZeroBasedVector) = size(z.v)
Base.axes(z::ZeroBasedVector) = (Base.IdentityUnitRange(0:(length(z.v) - 1)),)
Base.getindex(z::ZeroBasedVector, i::Int) = z.v[i + 1]

@testset "ODERNN" begin
    rng = Xoshiro(0)
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
    sensealg = InterpolatingAdjoint(; autojacvec = EnzymeVJP(; mode))

    input_dim, hidden_dim, seq_len, batch_size = 2, 4, 10, 3

    # Note: We only test with Lux models because Flux recurrent cells have semantic
    # differences in bias handling and cannot be converted to Lux equivalents
    @testset "cell: $(cell_type)" for cell_type in ("LSTM", "GRU", "RNN")
        # ODE dynamics model (hidden_dim -> hidden_dim)
        ode_model = Chain(Dense(hidden_dim => hidden_dim, tanh))

        # Create appropriate RNN cell
        cell = if cell_type == "LSTM"
            LSTMCell(input_dim => hidden_dim)
        elseif cell_type == "GRU"
            GRUCell(input_dim => hidden_dim)
        else
            RNNCell(input_dim => hidden_dim)
        end

        @testset "return_sequence: $(return_seq)" for return_seq in (false, true)
            odernn = ODERNN(ode_model, cell, Tsit5(); return_sequence = return_seq, sensealg)
            ps, st = Lux.setup(rng, odernn)
            ps = ComponentArray(ps)

            # Create input data and time points
            x = randn(rng, Float32, input_dim, seq_len, batch_size)
            ts = collect(Float32, range(0, 1, length = seq_len))

            # Test forward pass
            output, st2 = odernn((x, ts), ps, st)

            if return_seq
                @test output isa Tuple
                @test length(output) == seq_len
                @test all(o -> size(o) == (hidden_dim, batch_size), output)
            else
                @test size(output) == (hidden_dim, batch_size)
            end

            # Test gradients
            function loss(ps)
                out, _ = odernn((x, ts), ps, st)
                if return_seq
                    return sum(sum, out)
                else
                    return sum(out)
                end
            end

            dps = Enzyme.make_zero(ps)
            Enzyme.autodiff(mode, Enzyme.Const(loss), Enzyme.Active, Enzyme.Duplicated(ps, dps))
            @test !iszero(dps)
            @test !iszero(dps.model)
            @test !iszero(dps.cell)
        end

        # Regression test: the hidden state must carry over between steps.
        @testset "memory" begin
            odernn = ODERNN(ode_model, cell, Tsit5())
            ps, st = Lux.setup(rng, odernn)
            x = randn(rng, Float32, input_dim, seq_len, batch_size)
            ts = collect(Float32, range(0, 1, length = seq_len))
            x2 = copy(x)
            x2[:, 2:(end - 1), :] .= randn(rng, Float32, input_dim, seq_len - 2, batch_size)
            @test !(first(odernn((x, ts), ps, st)) ≈ first(odernn((x2, ts), ps, st)))

            # With zero dynamics (`ode_model` maps 0 to 0 once its parameters are zeroed)
            # the layer reduces to a plain recurrence over the cell, at every step.
            odernn = ODERNN(ode_model, cell, Tsit5(); return_sequence = true)
            ps = ComponentArray(ps)
            ps.model .= 0
            rnn = Recurrence(cell; return_sequence = true)
            out, ref = first(odernn((x, ts), ps, st)), first(rnn(x, ps.cell, st.cell))
            @test length(out) == length(ref) == seq_len
            @test all(splat(≈), zip(out, ref))
        end
    end

    @testset "time points must match inputs" begin
        odernn = ODERNN(Chain(Dense(hidden_dim => hidden_dim)), RNNCell(input_dim => hidden_dim), Tsit5())
        ps, st = Lux.setup(rng, odernn)
        x = randn(rng, Float32, input_dim, seq_len, batch_size)
        @test_throws ArgumentError odernn((x, zeros(Float32, seq_len - 1)), ps, st)
    end

    @testset "incomplete solves throw" begin
        x = randn(rng, Float32, input_dim, seq_len, batch_size)
        ts = collect(Float32, range(0, 1, length = seq_len))
        stop = DiscreteCallback((u, t, integrator) -> true, terminate!)
        # Each interval needs several fixed steps, so both solves stop early.
        @testset "$name" for (name, kw) in (
                ("maxiters", (; maxiters = 1)), ("callback", (; callback = stop)),
            )
            odernn = ODERNN(
                Chain(Dense(hidden_dim => hidden_dim)), RNNCell(input_dim => hidden_dim),
                Tsit5(); dt = 0.01f0, adaptive = false, kw...
            )
            ps, st = Lux.setup(rng, odernn)
            @test_throws ErrorException odernn((x, ts), ps, st)
        end
    end

    @testset "closed form" begin
        odernn = ODERNN(
            LinearGrowth(), AdditiveCell(), Tsit5();
            return_sequence = true, abstol = 1.0e-12, reltol = 1.0e-12
        )
        ps, st = Lux.setup(rng, odernn)
        x = reshape([2.0, 3.0, 5.0], 1, 3, 1)
        expected = (2, 3 + 2exp(0.07), 5 + 3exp(0.63) + 2exp(0.7))

        # The rational time is promoted to Float64 by `ODEProblem`.
        out = first(odernn((x, Real[0.0, 1 // 10, 1.0]), ps, st))
        @test out isa Tuple && length(out) == 3
        @test all(only.(out) .≈ expected)

        ts = [0.0, 0.1, 1.0]
        @test first(odernn((x, ZeroBasedVector(ts)), ps, st)) == first(odernn((x, ts), ps, st))
    end
end
