using Documenter, Usadel, LaTeXStrings, Plots, Literate

function replace_includes(str)
    included = ["util.jl", "equation.jl", "init.jl", "solver.jl"]
    path = joinpath(@__DIR__, "..", "paper", "vortex")
    joinpath_str = "joinpath(@__DIR__, \"..\", \"paper\", \"vortex\""

    for ex in included
        content = read(joinpath(path, ex), String)
        str = replace(str, "include($(joinpath_str), \"$(ex)\"))" => content)
    end
    return str
end

QUICKSTART = joinpath(@__DIR__, "..", "examples", "quickstart.jl")
VORTEX = joinpath(@__DIR__, "..", "examples", "vortex.jl")
OUTPUT = joinpath(@__DIR__, "src", "generated")

Literate.markdown(QUICKSTART, OUTPUT)
Literate.markdown(VORTEX, OUTPUT; preprocess = replace_includes)

makedocs(
    sitename = "Usadel.jl",
    pages = [
        "index.md",
        "Examples" => "examples.md",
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
