# Example

```@contents
Pages = ["example.md"]
Depth = 2:3
```

## Setup of example

First, in the package prompt (get here by pressing `]` after entering the Julia REPL), activate an environment:
```
] activate .
```
Now add the necessary packages for plotting
```
] add Plots
] add LaTeXStrings
```
Now either `add` or `dev` the `Usadel` package (if you intend to make changes to the `Usadel` package, it is recommended to `dev` it:
```
] add /path/to/clone/of/Usadel.jl
```

## Solving on the imaginary axis

Now, back in the Julia REPL (get here by pressing backspace), we can get started with an example.
Let's configure our solver parameters first
```julia
N_grid = 32
N_energy = 8
pJFNK = JFNKParameters(20, 50)
pSolver = SolverParameters(N_grid, N_energy, pJFNK, :ultraspherical, :monienfrac)
```
This will precompute an optimal in-place FFT for the ultraspherical spectral method and will set up weights and abscissae for the Monien quadrature.
This may take a few seconds to run the first time through.
See [`JFNKParameters`](@ref) and [`SolverParameters`](@ref) for more details.

Now, we will set up our stackup that we want to solve.
First we'll simulate an ``SS^{\prime}`` structure where current flows in-plane with or parallel to the interface bewteen the two materials.
We will define a bilayer where the second layer is much dirtier and lower ``T_c`` than the first layer.
```julia
s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
s1 = Material(s0.n, s0.rho, 2 * s0.xi, s0.Tc)
s2 = Material(0.5 * s0.n, 2 * s0.rho, 2 * s0.xi, 0.2 * s0.Tc)
gamma = [0.1] # >> 1 implies weak proximitzation, ~< 1 implies strong proximitization
Z = [1e6] # >> 1 implies a diffusive contact, ~< 1 implies specular contact
pStackup = StackupParameters([s1, s2], gamma, Z, :inplane)
```
See [`Material`](@ref) and [`StackupParameters`](@ref) for more details.

Next, we'll set up our environmental variables.
We'll define a range of superfluid momenta `qlist` to solve over. These are equivalent to the out-of-plane phase gradient for the bilayer device.
We'll also define a temperature list `tlist` to solve over. For now we'll just solve at one temperature.
```julia
qlist = collect(range(0.0,0.8,20))
tlist = [0.1]
```

Finally, we can solve the Usadel equations
```julia
max_q_step = 5
uhat, _, converged, _, _, _, _ = solve_usadel_matsubara(tlist, qlist, max_q_step, pSolver, pStackup, true);
```
See [`solve_usadel_matsubara`](@ref) for more details.

## Visualization

We can plot the current-phase relation:
```julia
p = plot()
plot_jq!(p, uhat, tlist, qlist, pSolver, pStackup)
```
See [`plot_jq!`](@ref) for more details.

Or we can plot the order parameter for the first (and in this case only) temperature and first superfluid momentum (in this case 0)
```julia
p = plot()
plot_f_uhat!(p, uhat, tlist, qlist, 1, 1, pSolver, pStackup, false, false, plot_def_f_delta)
```
See [`plot_f_uhat!`](@ref) and [`plot_def_f_delta`](@ref) for more details.
