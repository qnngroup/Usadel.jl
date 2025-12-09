using Documenter, Usadel, LaTeXStrings, Plots, Literate

EXAMPLE = joinpath(@__DIR__, "..", "examples", "example.jl")
OUTPUT = joinpath(@__DIR__, "src", "generated")

Literate.markdown(EXAMPLE, OUTPUT)

makedocs(
    sitename = "Usadel.jl",
    pages = [
        "index.md",
        "Example" => "generated/example.md",
        "Reference" => "reference.md",
        "Plotting" => "usadelplot.md",
    ],
    modules = [
        Usadel,
        isdefined(Base, :get_extension) ? Base.get_extension(Usadel, :UsadelPlot) :
        Usadel.UsadelPlot,
    ],
    # https://discourse.julialang.org/t/basic-documenter-jl-pages-open-a-local-folder/125016/2
    format = Documenter.HTML(prettyurls = false),
    remotes = nothing,
)
