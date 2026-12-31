using DiffEqFlux, Lux, ComponentArrays, Zygote, ForwardDiff, OrdinaryDiffEq, Random, Test

# A vector whose indices start at 0.
struct ZeroBasedVector{T} <: AbstractVector{T}
    v::Vector{T}
end
Base.size(z::ZeroBasedVector) = size(z.v)
Base.axes(z::ZeroBasedVector) = (Base.IdentityUnitRange(0:(length(z.v) - 1)),)
Base.getindex(z::ZeroBasedVector, i::Int) = z.v[i + 1]

# A Dense gate whose state is a buffer that starts empty and grows by one entry per call.
struct BufferedDense{D} <: Lux.AbstractLuxWrapperLayer{:dense}
    dense::D
end
Lux.initialstates(::Random.AbstractRNG, ::BufferedDense) = (; buffer = Float32[])
function (l::BufferedDense)(x, ps, st)
    return first(l.dense(x, ps, NamedTuple())), (; buffer = vcat(st.buffer, 1.0f0))
end

rng = Xoshiro(0)
in_dim, hidden, seq_len, batch = 2, 4, 6, 3

ltc = LTC(Dense(hidden + in_dim => hidden), hidden, Tsit5())
ps, st = Lux.setup(rng, ltc)
ps = ComponentArray(ps)

x = randn(rng, Float32, in_dim, seq_len, batch)
ts = cumsum(vcat(0.0f0, rand(rng, Float32, seq_len) .+ 0.1f0))

# Parameters for which the gate depends on the input only, so that the LTC equation is
# linear on each interval.
ps_lin = copy(ps)
ps_lin.model.weight[:, 1:hidden] .= 0

@testset "LTC" begin
    @testset "Forward pass" begin
        h, _ = ltc((x, ts), ps, st)
        @test size(h) == (hidden, batch)

        ltc_seq = LTC(ltc.model, hidden, Tsit5(); return_sequence = true)
        hs, _ = ltc_seq((x, ts), ps, st)
        @test hs isa Vector
        @test length(hs) == seq_len
        @test last(hs) ≈ h
        @test isconcretetype(eltype(hs))

        hs_mixed, _ = ltc_seq((x, Float64.(ts)), ps, st)
        @test isconcretetype(eltype(hs_mixed))
        @test eltype(eltype(hs_mixed)) === Float64
        @test last(hs_mixed) ≈ h

        ltc_saveat = LTC(ltc.model, hidden, Tsit5(); saveat = 0.05f0, save_end = false)
        @test first(ltc_saveat((x, ts), ps, st)) ≈ h

        @test_throws ArgumentError ltc((x, ts[1:(end - 1)]), ps, st)
        @test_throws ArgumentError ltc((x, reverse(ts)), ps, st)

        h_unit, _ = ltc(x, ps, st)
        @test eltype(h_unit) === Float32
        @test h_unit ≈ first(ltc((x, 0.0f0:seq_len), ps, st))

        ltc_bad = LTC(Dense(hidden + in_dim => 1), hidden, Tsit5())
        @test_throws DimensionMismatch ltc_bad((x, ts), Lux.setup(rng, ltc_bad)...)

        ltc_bn = LTC(Chain(Dense(hidden + in_dim => hidden), BatchNorm(hidden)), hidden, Tsit5())
        @test_throws ArgumentError ltc_bn((x, ts), Lux.setup(rng, ltc_bn)...)
        ltc_buf = LTC(BufferedDense(Dense(hidden + in_dim => hidden)), hidden, Tsit5())
        @test_throws ArgumentError ltc_buf((x, ts), Lux.setup(rng, ltc_buf)...)
        @test_throws ArgumentError ltc((x[:, 1:0, :], ts[1:1]), ps, st)

        # Float32 cannot hold these times exactly, so the state is widened to Float64. The
        # dynamics do not depend on t, so shifting the edges leaves the result unchanged.
        h_unix, _ = ltc((x, 1_750_000_000 .+ (0:seq_len)), ps, st)
        @test eltype(h_unix) === Float64
        @test h_unix ≈ h_unit rtol = 1.0e-4
        # Unix nanoseconds are not exact in Float64 either.
        @test_throws ArgumentError ltc((x, 1_750_000_000_000_000_000 .+ 150 .* (0:seq_len)), ps, st)

        # LTC saves the full state itself, whatever `save_idxs` asks for.
        for save_idxs in ([2, 1], 1)
            ltc_idxs = LTC(ltc.model, hidden, Tsit5(); save_idxs)
            @test first(ltc_idxs((x, ts), ps, st)) ≈ h
        end

        @test first(ltc((x, ZeroBasedVector(ts)), ps, st)) == h
    end

    @testset "Incomplete solves throw" begin
        ltc_short = LTC(ltc.model, hidden, Tsit5(); dt = 0.01f0, adaptive = false, maxiters = 1)
        @test_throws ErrorException ltc_short((x, ts), ps, st)
    end

    @testset "State stays in [min(0, A), max(0, A)]" begin
        hs, _ = LTC(ltc.model, hidden, Tsit5(); return_sequence = true)((x, ts), ps, st)
        lo, hi = min.(0, ps.A), max.(0, ps.A)
        @test all(h -> all(lo .- 1.0f-4 .<= h .<= hi .+ 1.0f-4), hs)
    end

    @testset "Closed form for a gate independent of h" begin
        ltc64 = LTC(ltc.model, hidden, Tsit5(); abstol = 1.0e-12, reltol = 1.0e-12)
        p, x64, ts64 = f64(ps_lin), Float64.(x), Float64.(ts)
        h = zeros(hidden, batch)
        for i in 1:seq_len
            f = Lux.softplus.(p.w_raw) .* Lux.sigmoid.(p.model.weight[:, (hidden + 1):end] * x64[:, i, :] .+ p.model.bias)
            λ = 1 ./ (Lux.softplus.(p.τ_raw) .+ eps()) .+ f
            h∞ = f .* p.A ./ λ
            h = h∞ .+ (h .- h∞) .* exp.(-λ .* (ts64[i + 1] - ts64[i]))
        end
        @test first(ltc64((x64, ts64), p, st)) ≈ h rtol = 1.0e-8
    end

    @testset "Gradients" begin
        gs = only(Zygote.gradient(p -> sum(abs2, first(ltc((x, ts), p, st))), ps))
        @test all(isfinite, gs)
        @test !iszero(gs.τ_raw)
        @test !iszero(gs.w_raw)
        @test !iszero(gs.A)
        @test !iszero(gs.model)

        ltc_seq = LTC(ltc.model, hidden, Tsit5(); return_sequence = true)
        gs_seq = only(Zygote.gradient(p -> sum(abs2, stack(first(ltc_seq((x, ts), p, st)))), ps))
        @test all(isfinite, gs_seq)
        gfd_seq = ForwardDiff.gradient(ps) do p
            hs, _ = ltc_seq((x, ts), p, st)
            @test isconcretetype(eltype(hs))
            return sum(abs2, stack(hs))
        end
        @test gfd_seq ≈ gs_seq rtol = 1.0e-4

        ltc64 = LTC(ltc.model, hidden, Tsit5(); abstol = 1.0e-10, reltol = 1.0e-10)
        ps64, x64, ts64 = f64(ps), Float64.(x), Float64.(ts)
        loss(p, x) = sum(abs2, first(ltc64((x, ts64), p, st)))
        gz_p, gz_x = Zygote.gradient(loss, ps64, x64)
        @test gz_p ≈ ForwardDiff.gradient(p -> loss(p, x64), ps64) rtol = 1.0e-6
        @test gz_x ≈ ForwardDiff.gradient(x -> loss(ps64, x), x64) rtol = 1.0e-6
    end
end

@testset "CfC" begin
    @test_throws ArgumentError CfC(Dense(hidden + in_dim => hidden), hidden; mode = :foo)

    # The gated mode needs 4 * hidden outputs from `model`.
    cfc_small = CfC(Dense(hidden + in_dim => hidden), hidden)
    @test_throws DimensionMismatch cfc_small((x, ts), Lux.setup(rng, cfc_small)...)

    cfc_bn = CfC(Chain(Dense(hidden + in_dim => 4hidden), BatchNorm(4hidden)), hidden)
    @test_throws ArgumentError cfc_bn((x, ts), Lux.setup(rng, cfc_bn)...)
    cfc_buf = CfC(BufferedDense(Dense(hidden + in_dim => 4hidden)), hidden)
    @test_throws ArgumentError cfc_buf((x, ts), Lux.setup(rng, cfc_buf)...)
    cfc_ok = CfC(Dense(hidden + in_dim => 4hidden), hidden)
    @test_throws ArgumentError cfc_ok((x[:, 1:0, :], ts[1:1]), Lux.setup(rng, cfc_ok)...)

    @testset "Linearized mode matches LTC when the gate is independent of h" begin
        cfc = CfC(ltc.model, hidden; mode = :linearized)
        @test keys(first(Lux.setup(rng, cfc))) == keys(ps)
        ltc_tight = LTC(ltc.model, hidden, Tsit5(); abstol = 1.0e-7, reltol = 1.0e-7)
        @test first(cfc((x, ts), ps_lin, st)) ≈ first(ltc_tight((x, ts), ps_lin, st)) rtol = 1.0e-4
        # Otherwise it only approximates the LTC.
        @test !(first(cfc((x, ts), ps, st)) ≈ first(ltc_tight((x, ts), ps, st)))
    end

    @testset "mode = $mode" for (mode, out_dim) in (
            (:gated, 4hidden), (:no_gate, 4hidden), (:pure, hidden), (:linearized, hidden),
        )
        cfc = CfC(Chain(Dense(hidden + in_dim => 8, tanh), Dense(8 => out_dim)), hidden; mode)
        p, st_c = Lux.setup(rng, cfc)
        p = ComponentArray(p)

        h, _ = cfc((x, ts), p, st_c)
        @test size(h) == (hidden, batch)
        @test eltype(first(cfc(x, p, st_c))) === Float32
        @test first(cfc(x, p, st_c)) ≈ first(cfc((x, 0.0f0:seq_len), p, st_c))
        @test first(cfc((x, ZeroBasedVector(ts)), p, st_c)) == h
        @test_throws ArgumentError cfc((x, reverse(ts)), p, st_c)

        cfc_seq = CfC(cfc.model, hidden; mode, return_sequence = true)
        hs, _ = cfc_seq((x, ts), p, st_c)
        @test hs isa Vector && length(hs) == seq_len
        @test isconcretetype(eltype(hs))
        @test last(hs) ≈ h

        hs_mixed, _ = cfc_seq((x, Float64.(ts)), p, st_c)
        @test isconcretetype(eltype(hs_mixed))
        @test eltype(eltype(hs_mixed)) === Float64
        @test last(hs_mixed) ≈ h

        p64, x64, ts64 = f64(p), Float64.(x), Float64.(ts)
        loss(p, x) = sum(abs2, stack(first(cfc_seq((x, ts64), p, st_c))))
        gz_p, gz_x = Zygote.gradient(loss, p64, x64)
        @test !iszero(gz_p)
        # `abs` has no derivative at zero, so `w_τ` must not start there.
        mode === :pure && @test !iszero(gz_p.w_τ)
        gfd_p = ForwardDiff.gradient(p64) do p_
            hs_d, _ = cfc_seq((x64, ts64), p_, st_c)
            @test isconcretetype(eltype(hs_d))
            return sum(abs2, stack(hs_d))
        end
        @test gz_p ≈ gfd_p rtol = 1.0e-8
        @test gz_x ≈ ForwardDiff.gradient(x -> loss(p64, x), x64) rtol = 1.0e-8
    end
end
