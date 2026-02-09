# Plotting

```@meta
CollapsedDocStrings = true
```

The extension `UsadelPlot.jl` is automatically loaded when `Plots`, `LaTeXStrings` and `Usadel` are loaded.
Below is the API listing of the methods made available by `UsadelPlot.jl`

```@contents
Pages = ["usadelplot.md"]
Depth = 2
```

## Plotting functions
```@docs
plot_jq!
plot_jdphi!
plot_f_uhat!
plot_theta_reax
```

## `f` functions for `plot_f_uhat!`
```@docs
plot_def_f_theta
plot_def_f_chi
plot_def_f_delta
plot_def_f_phi
plot_def_f_phase_diff
plot_def_f_dos
plot_def_f_pairpot
plot_def_f_matsubara_summand
plot_def_f_j_energy
plot_def_f_j_total
```

## Coloring
```@docs
color_energies
color_coordinates
```
