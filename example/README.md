# setup

```
] activate .
] dev ..
] add LaTeXStrings
] add Plots
> using Revise; include("example.jl")
> plot_dos(0.5, 0.0, 1, solve_equilibrium_theta)
```
