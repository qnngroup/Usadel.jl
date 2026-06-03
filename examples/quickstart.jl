# # Quickstart
# First, we'll import the necessary packages.
# Importing [Plots.jl](https://docs.juliaplots.org/stable/) and
# [LaTeXStrings.jl](https://github.com/JuliaStrings/LaTeXStrings.jl)
# automatically loads the UsadelPlot.jl extension.
using Usadel
using Plots
using LaTeXStrings

# Now, basic solver setup.
# We'll use the ultraspherical spectral method and Monien quadrature with
# ``a = 2, b = 1``.
# ``N_{\rm grid} = 16`` and ``N_{\rm energy} = 10`` means that each layer will
# be discretized on a 16 point grid, and that we will use 10 quadrature points
# for approximation of the Matsubara sum.
N_grid = 16
N_energy = 10
N_angle = 10
pJFNK = JFNKParameters(15, 200)
pSolver = SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monien);

# Set up material system. In this example, we will solve for current flowing
# in-plane with the interface between two superconducting layers with different critical
# temperatures and electrical conductivities, like a current-biased kinetic inductance detector.
s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
## define layers relative to base material
s1_layer = Material(s0.n, s0.rho, 5 * s0.xi, s0.Tc)
## normal metal layer
s2_layer = Material(s0.n, 0.2 * s0.rho, 2 * s0.xi, 0.2 * s0.Tc)
## energy barrier between layers, modeling e.g. insulator
## in this case, we assume a perfect interface (no barrier)
## and only consider Andreev reflections at the interface or
## reflection due to Fermi velocity mismatch (which is zero in this
## case because the Fermi velocity of the two layers is the same)
U_0 = 0.0
pStackup = StackupParameters([s1_layer, s2_layer], [U_0], :inplane);

# Now we can solve over a variety of values of ``q``, the superfluid momentum.
# In the case of in-plane current flow, ``q`` is the component of the phase gradient normal
# to the simulation axis.
# For this example, we'll just solve for a single value of ``t``.
qlist = collect(range(0.0, 1.0, 51))
tlist = [0.1]
uhat, qtilde, converged, q_steps, gcr_iter, newton_err =
    solve_usadel_matsubara(tlist, qlist, 5, pSolver, pStackup, false;);

# Now, we can plot the results.
# First, let's plot the current density as a function of superfluid momentum.
# This is somewhat analogous to the current-phase relation of a JJ, however
# note that ``q`` is not the same as the phase difference between the leads of a JJ.
p = plot()
plot_jq!(p, uhat, tlist, qlist, pSolver, pStackup)
plot!()

# To obtain energy-dependent properties, such as the density of states, we'll now solve on the real axis.
# We can recycle the solver parameters we used previously, and configure a new `SolverParameters` struct
# with the real frequencies we'd like to solve over. The normalization of the frequencies is ``k_BT_{c0}``,
# which means that there will be a gap in the density of states deep in the high-``T_c`` layer
# at approximately 1.76 when ``q = 0``.
pSolverReAx = SolverParameters(pSolver, collect(range(0.01, 3, 100)))
uhat_reax, converged_reax, ne_steps_reax, gcr_iter_reax, newton_err_reax =
    solve_usadel_realaxis(uhat, qtilde, tlist, qlist, 20, pSolverReAx, pStackup, false);

# After solving, we can plot the density of states.
# [`plot_f_uhat!`](@ref) takes as an argument the index for the values of ``q`` and ``t`` at
# which the solution should be plotted. Here, we plot at the only temperature,
# and the 20th value of ``q``, which corresponds to ``q = 0.38``.
# The density of states is plotted for all values of ``z``, with dark values corresponding
# to positions deep in the low-``T_c`` layer, and lighter values corresponding to positions
# deep in the high-``T_c`` layer.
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
    plot_def_f_dos;
    colors = color_coordinates(:default, pSolver, pStackup),
)
plot!(p, legend = false)
# We can also plot the pair potential.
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
    plot_def_f_pairpot;
    colors = color_coordinates(:default, pSolver, pStackup),
)
plot!(p, legend = false)
