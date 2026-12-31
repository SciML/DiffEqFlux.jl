using Documenter
using SciMLBase
using OrdinaryDiffEqSDIRK: TRBDF2
using ADTypes: AutoFiniteDiff

const DOCS_ROOT = normpath(joinpath(@__DIR__, ".."))
const PAGE = joinpath(DOCS_ROOT, "src", "examples", "stiff_nn_bruss.md")
const PAGE_TEXT = read(PAGE, String)

# 1. Verify navigation registration in docs/pages.jl and block count.
include(joinpath(DOCS_ROOT, "pages.jl"))
const TUTORIALS = only([v for (k, v) in pages if k == "Differential Equation Machine Learning Tutorials"])
@assert count(==("examples/stiff_nn_bruss.md"), TUTORIALS) == 1
@assert count("```@example stiff_bruss", PAGE_TEXT) == 6
@assert !occursin("Zygote-safe constants", PAGE_TEXT)

function extract_example_code(md::AbstractString)
    blocks = String[]
    marker = "```@example stiff_bruss"
    pos = firstindex(md)
    while true
        start_range = findnext(marker, md, pos)
        start_range === nothing && break
        code_start = nextind(md, last(start_range))
        end_range = findnext("\n```", md, code_start)
        @assert end_range !== nothing
        push!(blocks, md[code_start:(first(end_range) - 1)])
        pos = nextind(md, last(end_range))
    end
    return blocks
end

function assert_throws(f)
    threw = false
    try
        f()
    catch
        threw = true
    end
    @assert threw
    return nothing
end

# 2. Build the tutorial page in a clean temporary Documenter root and verify
#    that the rendered page exists and is linked from the generated sidebar.
mktempdir() do root
    mkpath(joinpath(root, "src", "examples"))
    write(joinpath(root, "src", "index.md"), "# Tutorial smoke test\n")
    cp(PAGE, joinpath(root, "src", "examples", "stiff_nn_bruss.md"))
    ENV["GKSwstype"] = "100"
    started = time()
    makedocs(;
        root = root,
        source = "src",
        build = "build",
        sitename = "DiffEqFlux tutorial smoke test",
        modules = Module[],
        pages = [
            "Home" => "index.md",
            "Tutorials" => ["examples/stiff_nn_bruss.md"],
        ],
        format = Documenter.HTML(; repolink = "https://github.com/SciML/DiffEqFlux.jl"),
        remotes = nothing,
        version = "smoke",
    )
    elapsed = time() - started

    index_html = read(joinpath(root, "build", "index.html"), String)
    @assert occursin("stiff_nn_bruss", index_html)

    built_page = false
    for (dir, _, files) in walkdir(joinpath(root, "build"))
        if "stiff_nn_bruss.html" in files
            built_page = true
            break
        elseif basename(dir) == "stiff_nn_bruss" && "index.html" in files
            built_page = true
            break
        end
    end
    @assert built_page
    println("Docs smoke completed successfully in $(round(elapsed; digits = 2)) seconds")
end

# 3. Execute the extracted blocks in an isolated module to run regression checks
#    covering all round 2 review findings.
const tutorial_mod = Module(:StiffBrussSmoke)
Core.eval(tutorial_mod, :(ENV = Base.ENV))
for block in extract_example_code(PAGE_TEXT)
    Base.include_string(tutorial_mod, block)
end

Base.invokelatest() do
    # Regression 1: spurious [0.15, 0.12] residual improves held-out field error
    # yet fails per-species source recovery; exact [0.2, 0.0] passes both.
    θzero = zero.(tutorial_mod.θ0)
    θspurious = zero.(tutorial_mod.θ0)
    θspurious.U.layer_2.bias .= Float32[0.15, 0.12]
    θexact = zero.(tutorial_mod.θ0)
    θexact.U.layer_2.bias .= Float32[0.2, 0.0]

    eval_holdout(θ) = solve(
        remake(tutorial_mod.prob_ude_holdout; p = θ),
        tutorial_mod.ALG_FINAL;
        saveat = tutorial_mod.ts,
        tstops = (tutorial_mod.FORCE_TIME,),
        reltol = tutorial_mod.FINAL_RTOL,
        abstol = tutorial_mod.FINAL_ATOL,
        dtmax = tutorial_mod.FINAL_DTMAX,
    )
    err_zero = tutorial_mod.heldout_error(eval_holdout(θzero))
    err_spurious = tutorial_mod.heldout_error(eval_holdout(θspurious))
    err_exact = tutorial_mod.heldout_error(eval_holdout(θexact))
    ok_spurious, res_spurious = tutorial_mod.source_recovery_ok(θspurious)
    ok_exact, res_exact = tutorial_mod.source_recovery_ok(θexact)
    @assert err_spurious < err_zero
    @assert !ok_spurious
    @assert err_exact < err_zero
    @assert ok_exact
    println("Regression 1 passed: spurious err=$err_spurious < zero=$err_zero, ok=$ok_spurious $res_spurious; exact err=$err_exact, ok=$ok_exact $res_exact")

    # Regression 2: gradient budget accepts computed gradient and rejects a 15% scaled copy.
    @assert abs(Float64(tutorial_mod.grad_ad) - tutorial_mod.grad_ref) <= tutorial_mod.grad_tol
    @assert abs(0.85 * Float64(tutorial_mod.grad_ad) - tutorial_mod.grad_ref) > tutorial_mod.grad_tol
    println("Regression 2 passed: computed gradient accepted, 0.85x copy rejected under budget $(tutorial_mod.grad_tol)")

    # Regression 3: loss rejects a failed solve even when the saved array is complete,
    # and scores a successful solve on the requested training samples.
    ts_train = tutorial_mod.ts_train
    Yref_train = tutorial_mod.Yref_train
    u_series = [Yref_train[:, :, :, k] for k in eachindex(ts_train)]
    sol_failed_complete = SciMLBase.build_solution(
        remake(tutorial_mod.prob_ude; tspan = (first(ts_train), last(ts_train))),
        TRBDF2(autodiff = AutoFiniteDiff()),
        ts_train,
        u_series;
        retcode = ReturnCode.MaxIters,
    )
    @assert !SciMLBase.successful_retcode(sol_failed_complete)
    @assert size(Array(sol_failed_complete)) == size(Yref_train)
    @assert isinf(tutorial_mod.score_training_solution(sol_failed_complete, tutorial_mod.θ0))

    sol_ok_complete = SciMLBase.build_solution(
        remake(tutorial_mod.prob_ude; tspan = (first(ts_train), last(ts_train))),
        TRBDF2(autodiff = AutoFiniteDiff()),
        ts_train,
        u_series;
        retcode = ReturnCode.Success,
    )
    expected_reg = tutorial_mod.LAMBDA * sum(abs2, tutorial_mod.θ0)
    @assert isapprox(tutorial_mod.score_training_solution(sol_ok_complete, tutorial_mod.θ0), expected_reg)

    sol_bad_times = SciMLBase.build_solution(
        remake(tutorial_mod.prob_ude; tspan = (first(ts_train), last(ts_train))),
        TRBDF2(autodiff = AutoFiniteDiff()),
        ts_train .+ 0.01f0,
        u_series;
        retcode = ReturnCode.Success,
    )
    @assert isinf(tutorial_mod.score_training_solution(sol_bad_times, tutorial_mod.θ0))
    @assert isinf(tutorial_mod.loss(tutorial_mod.θ0; maxiters = 1))
    @assert isfinite(tutorial_mod.loss(tutorial_mod.θ0))
    @assert tutorial_mod.prob_ude_holdout.tspan == (0.0f0, tutorial_mod.TEND)
    println("Regression 3 passed: failed/mismatched solves rejected, valid training solve scored, holdout keeps full horizon")

    # Regression 4: removing x diffusion, removing y diffusion, or using
    # endpoint-inclusive spacing 1/(N-1) each fail check_diffusion_stencil.
    N = tutorial_mod.N
    limit = tutorial_mod.limit
    xyd = tutorial_mod.xyd
    p_ref = tutorial_mod.p_ref
    αdx2 = tutorial_mod.αdx2
    brusselator_f = tutorial_mod.brusselator_f

    function rhs_no_x!(du, u, p, t)
        A, B, αval = p
        c = αval / (tutorial_mod.dx * tutorial_mod.dx)
        for I in CartesianIndices((N, N))
            i, j = Tuple(I)
            lap_u = u[i, limit(j - 1, N), 1] + u[i, limit(j + 1, N), 1] - 2 * u[i, j, 1]
            lap_v = u[i, limit(j - 1, N), 2] + u[i, limit(j + 1, N), 2] - 2 * u[i, j, 2]
            u1 = u[i, j, 1]; v1 = u[i, j, 2]
            du[i, j, 1] = c * lap_u + B + u1^2 * v1 - (A + 1.0f0) * u1 + brusselator_f(xyd[i], xyd[j], t)
            du[i, j, 2] = c * lap_v + A * u1 - u1^2 * v1
        end
        return nothing
    end

    function rhs_no_y!(du, u, p, t)
        A, B, αval = p
        c = αval / (tutorial_mod.dx * tutorial_mod.dx)
        for I in CartesianIndices((N, N))
            i, j = Tuple(I)
            lap_u = u[limit(i - 1, N), j, 1] + u[limit(i + 1, N), j, 1] - 2 * u[i, j, 1]
            lap_v = u[limit(i - 1, N), j, 2] + u[limit(i + 1, N), j, 2] - 2 * u[i, j, 2]
            u1 = u[i, j, 1]; v1 = u[i, j, 2]
            du[i, j, 1] = c * lap_u + B + u1^2 * v1 - (A + 1.0f0) * u1 + brusselator_f(xyd[i], xyd[j], t)
            du[i, j, 2] = c * lap_v + A * u1 - u1^2 * v1
        end
        return nothing
    end

    function rhs_endpoint_spacing!(du, u, p, t)
        A, B, αval = p
        dx_bad = 1.0f0 / (N - 1)
        c = αval / (dx_bad * dx_bad)
        for I in CartesianIndices((N, N))
            i, j = Tuple(I)
            lap_u = tutorial_mod.periodic_laplacian(u, i, j, 1, N)
            lap_v = tutorial_mod.periodic_laplacian(u, i, j, 2, N)
            u1 = u[i, j, 1]; v1 = u[i, j, 2]
            du[i, j, 1] = c * lap_u + B + u1^2 * v1 - (A + 1.0f0) * u1 + brusselator_f(xyd[i], xyd[j], t)
            du[i, j, 2] = c * lap_v + A * u1 - u1^2 * v1
        end
        return nothing
    end

    assert_throws(() -> tutorial_mod.check_diffusion_stencil(rhs_no_x!, p_ref, tutorial_mod.reaction_ref_at, p_ref[3]))
    assert_throws(() -> tutorial_mod.check_diffusion_stencil(rhs_no_y!, p_ref, tutorial_mod.reaction_ref_at, p_ref[3]))
    assert_throws(() -> tutorial_mod.check_diffusion_stencil(rhs_endpoint_spacing!, p_ref, tutorial_mod.reaction_ref_at, p_ref[3]))
    println("Regression 4 passed: missing x/y diffusion and 1/(N-1) spacing each fail stencil check")
end
