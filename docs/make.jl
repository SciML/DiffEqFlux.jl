using Documenter, DiffEqFlux

cp("./docs/Manifest.toml", "./docs/src/assets/Manifest.toml"; force = true)
# The downloadable project should resolve the registered DiffEqFlux, so drop the local source.
write(
    "./docs/src/assets/Project.toml",
    replace(read("./docs/Project.toml", String), r"\n\[sources\]\n[^\[]*"s => "\n")
)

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
