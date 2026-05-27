# # Modeling junctions
# First, import the necessary packages.
using Usadel
using Plots
using LaTeXStrings

# Basic solver setup
N_grid = 16
N_energy = 10
N_angle = 10
pJFNK = JFNKParameters(20, 200)
pSolver = SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monien);

# Set up junciton. We'll use infinite-length contacts for accurate forcing of phase gradient
s0 = Material(3e28, 1e-6, 30e-9, 12.0)
s1 = Material(s0.n, s0.rho, Inf * s0.xi, s0.Tc)
## energy barrier between layers, modeling e.g. insulator
## U_0 (J*m) >> 1e-19 * 1e-9 means a large energy barrier
U_0 = 1e-28
pStackup = StackupParameters([s1, s1], [U_0], :normal);

# Set up sweep conditions. We'll use a non-uniform sweep in ``q``
# to illustrate the depairing current of the junction.
qlist = 0.474 * (1 .- 0.1 .^ range(0, 4, 51))
tlist = [0.1];

# Run solver
uhat, qtilde, converged, q_steps, gcr_iter, newton_err =
    solve_usadel_matsubara(tlist, qlist, 5, pSolver, pStackup, false;);

# Plot current-momentum (phase gradient) relationship
p = plot()
plot_jq!(p, uhat, tlist, qlist, pSolver, pStackup)
plot!()

# Plot current-phase relationship, 
# where the phase is taken as the phase drop across the interface between
# the two S layers. Notice that the current does not change with respect to
# phase once the depairing current is reached.
p = plot()
plot_jdphi!(p, uhat, tlist, qlist, pSolver, pStackup)
plot!()
