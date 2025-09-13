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
)
