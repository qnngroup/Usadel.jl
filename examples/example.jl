# First, some imports.
using Usadel
using Plots
using LaTeXStrings

# Now, basic solver setup
N_grid = 32
N_energy = 8
pJFNK = JFNKParameters(15, 200)
pSolver = SolverParameters(N_grid, N_energy, pJFNK, :ultraspherical, :monienfrac);

# Set up material system
s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
## define layers relative to base material
s1_layer = Material(s0.n, s0.rho, 5 * s0.xi, s0.Tc)
## normal metal layer
n_layer = Material(2 * s0.n, 0.125 * s0.rho, 1 * s0.xi, 0.0)
gamma = [0.1]
Z = [1e6]
pStackup = StackupParameters([s1_layer, n_layer], gamma, Z, :inplane);

# Solve
qlist = collect(range(0.0, 1.0, 51))
tlist = [0.1]
uhat, qtilde, converged, q_steps, gcr_iter, newton_err =
    solve_usadel_matsubara(tlist, qlist, 5, pSolver, pStackup, false;);

# Plot
p = plot()
plot_jq!(p, uhat, tlist, qlist, pSolver, pStackup)
plot!()

# Solve on real axis
pSolverReAx = SolverParameters(pSolver, collect(range(0.01, 3, 100)))
uhat_reax, converged_reax, ne_steps_reax, gcr_iter_reax, newton_err_reax =
    solve_usadel_realaxis(uhat, qtilde, tlist, qlist, 20, pSolverReAx, pStackup, false);

# Plot density of states
p = plot()
plot_f_uhat!(
    p,
    uhat_reax,
    qtilde,
    tlist,
    qlist,
    length(tlist),
    20,
    pSolverReAx,
    pStackup,
    true,
    false,
    plot_def_f_dos,
)
plot!(p, legend = false)
# Plot pair potential
p = plot()
plot_f_uhat!(
    p,
    uhat_reax,
    qtilde,
    tlist,
    qlist,
    length(tlist),
    20,
    pSolverReAx,
    pStackup,
    true,
    false,
    plot_def_f_pairpot,
)
plot!(p, legend = false)
