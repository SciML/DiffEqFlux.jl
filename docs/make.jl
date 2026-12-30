using Documenter, DiffEqFlux

# The downloadable project and manifest should work outside this repository, so they drop
# the local DiffEqFlux source and are resolved against the registry.
let assets = "./docs/src/assets"
    project = read("./docs/Project.toml", String)
    write(joinpath(assets, "Project.toml"), replace(project, r"\n\[sources\]\n[^\[]*"s => "\n"))
    rm(joinpath(assets, "Manifest.toml"); force = true)
    resolve = `$(Base.julia_cmd()) --startup-file=no --project=$assets -e "using Pkg; Pkg.resolve()"`
    run(addenv(resolve, "JULIA_PKG_PRECOMPILE_AUTO" => "0"))
end

ENV["GKSwstype"] = "100"
using Plots
ENV["DATADEPS_ALWAYS_ACCEPT"] = true

include("pages.jl")

makedocs(;
    sitename = "DiffEqFlux.jl",
    authors = "Chris Rackauckas et al.",
    clean = true,
    doctest = true,
    checkdocs = :exports,
    repo = "github.com/SciML/DiffEqFlux.jl",
    # linkcheck = true,
    modules = [DiffEqFlux],
    format = Documenter.HTML(;
        assets = ["assets/favicon.ico"],
        canonical = "https://docs.sciml.ai/DiffEqFlux/stable/"
    ),
    pages = pages
)

deploydocs(; repo = "github.com/SciML/DiffEqFlux.jl.git", push_preview = true)
