using Documenter, Usadel, LaTeXStrings, Plots

makedocs(
    sitename = "Usadel.jl",
    pages = [
        "index.md",
        "Reference" => "reference.md",
        "Example" => "example.md",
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

deploydocs(
    repo = "forgejo.bdgqp.com/reedf/Usadel.jl.git",
    devbranch = "main",
    push_preview = false,
)
