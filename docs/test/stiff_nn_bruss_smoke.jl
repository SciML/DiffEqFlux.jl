using Documenter

const DOCS_ROOT = normpath(joinpath(@__DIR__, ".."))
const PAGE = joinpath(DOCS_ROOT, "src", "examples", "stiff_nn_bruss.md")
const NAVIGATION = read(joinpath(DOCS_ROOT, "pages.jl"), String)
const PAGE_TEXT = read(PAGE, String)

@assert occursin("\"examples/stiff_nn_bruss.md\"", NAVIGATION)
@assert count("```@example stiff_bruss", PAGE_TEXT) == 6

const REGRESSIONS = raw"""

```@example stiff_bruss
training_sol = solve_training(θ0)
@assert SciMLBase.successful_retcode(training_sol)
@assert training_sol.t == ts_train
@assert training_sol.prob.tspan[2] == last(ts_train) < last(ts)
@assert isfinite(training_score(training_sol, θ0))
failed_sol = SciMLBase.solution_new_retcode(training_sol, SciMLBase.ReturnCode.MaxIters)
@assert failed_sol.t == ts_train && size(Array(failed_sol)) == size(Yref_train)
@assert !SciMLBase.successful_retcode(failed_sol) && isinf(training_score(failed_sol, θ0))

@assert abs(grad_ad - grad_reference) <= grad_tol
@assert abs(0.85 * grad_ad - grad_reference) > grad_tol

for source in ((0.15f0, 0.12f0), expected_source)
    θ_constant = zero.(θ0)
    θ_constant.U.layer_2.bias .= source
    constant_sol = solve_heldout(θ_constant)
    @assert SciMLBase.successful_retcode(constant_sol) && constant_sol.t == ts
    @assert heldout_error(constant_sol) < zero_error
    corrections = [residual_source(state, θ_constant) for state in representative_states]
    @assert recovers_source(corrections) == (source == expected_source)
end
```
"""

mktempdir() do root
    mkpath(joinpath(root, "src"))
    write(joinpath(root, "src", "index.md"), "# Tutorial smoke test\n")
    write(joinpath(root, "src", "stiff_nn_bruss.md"), PAGE_TEXT, REGRESSIONS)
    ENV["GKSwstype"] = "100"
    started = time()
    makedocs(;
        root = root,
        source = "src",
        build = "build",
        sitename = "DiffEqFlux tutorial smoke test",
        modules = Module[],
        pages = ["Stiff Brusselator" => "stiff_nn_bruss.md"],
        format = Documenter.HTML(; repolink = "https://github.com/SciML/DiffEqFlux.jl"),
        remotes = nothing,
        version = "smoke"
    )
    elapsed = time() - started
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
