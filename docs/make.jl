using Documenter, Usadel, LaTeXStrings, Plots

makedocs(
    sitename = "Usadel",
    pages = ["index.md", "Reference" => "reference.md", "Example" => "example.md"],
    modules = [
        Usadel,
        isdefined(Base, :get_extension) ? Base.get_extension(Usadel, :UsadelPlot) :
        Usadel.UsadelPlot,
    ],
)
