# # Modeling of vortices
# This example is a bit different, since we're going under the hood a bit to
# construct our own solver using some of the tools provided by this package.

# ## Background
# In order to model a vortex in one dimension, we will switch to cylindrical coordinates.
# The following equation for modeling the Usadel equation in cylindrical coordinates is reported in
# [Stolyarov et. al. Nat Comm 2018](https://doi.org/10.1038/s41467-018-04582-1) and
# [Golubov JLowTempPhys 1988](https://doi.org/10.1007/BF00683247)
# ```math
# \partial_r^2\Theta + \frac{1}{r}\partial_r\Theta - (\omega_n + Q^2(r)\cos\Theta)\sin\Theta + \Delta\cos\Theta = 0
# ```
# with
# ```math
# Q(r) = \frac{1}{r}\left(1 - r^2h\right)
# ```
# where
# ```math
# h = H\frac{\pi\xi_c^2}{\Phi_0}
# ```
# Note that the laplacian operator does not have a ``\partial_{\theta}`` term
# due to the rotational symmetry of the problem.
#
# We can treat the variable-coefficient term ``Q(r)`` by going back and forth
# between the Chebyshev coefficients and values and multiplying in the value
# domain (instead of coefficient).
#
# The boundary conditions are just
# ```math
# \Theta(r=0) = \partial_r\Theta(r\to\infty) = 0
# ```
#
# In order to discretize, we will use the domain remapping defined by the Chebyshev
# Rational functions (``x\in[-1,1] \to r\in[0,\infty)``):
#
# ```math
# r = \frac{1+x}{1-x}
# ```
#
# Our discretized equation is
#
# ```math
# \mathfrak{D}_2\hat\Theta + \mathcal{S}_1\mathcal{S}_0\mathcal{F}[r^{-1}\mathcal{F}^{-1}[\mathcal{S}_0^{-1}\mathfrak{D}_1\hat\Theta] + 2|\Delta|\cos\Theta - 2(\omega_n + Q^2(r)\cos\Theta)\sin\Theta)] = 0
# ```
# with coefficient(value) variables denoted by the presence(absence) of a hat.
# The differentiation operators are
#
# ```math
# \begin{aligned}
# \mathfrak{D}_2 & = \mathcal{M}_2\left[\frac{(x-1)^4}{4L^2}\right]\mathcal{D}_2+S_1\mathcal{M}_1\left[\frac{(x-1)^3}{2L^2}\right]\mathcal{D}_1 \\
# \mathfrak{D}_1 & = \mathcal{M}_1\left[\frac{(x-1)^2}{2L}\right]\mathcal{D}_1
# \end{aligned}
# ```
#
# and the differentiation, conversion, and multiplication operators ``\mathcal{D}, \mathcal{S}, \mathcal{M}`` are the same as in [Olver and Townsend SIAM Rev 2013](https://doi.org/10.1137/120865458)
#
# ## Setup
# First, imports

using Usadel
using Plots
using LaTeXStrings
using SparseArrays
using LinearAlgebra

# Now, we can set up the solver.

N_grid = 64
N_energy = 8
N_angle = 10
pJFNK = JFNKParameters(20, 100)
pSolver = SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monienfrac);

# Notice that since we are only modeling a single material, the choice of units means we don't actually
# need to define a material at all, and since we are using a semi-infinite interval for the radius,
# we also don't need to specify any details about the problem other than the (suitably-normalized)
# external magnetic field ``h`` and temperature ``t``.
#
# For simplicity, we'll redefine new slicing functions to access ``\Theta`` and ``\Delta`` within
# our unknown variable,
# as well as a function that returns a grid of sampling points for ``r``:

include(joinpath(@__DIR__, "..", "paper", "vortex", "util.jl"))

# Now we can define the function that solves the Usadel equation in cylindrical coordinates
# when its output is zero

include(joinpath(@__DIR__, "..", "paper", "vortex", "equation.jl"))

# In addition, we can generate an initial guess for a vortex solution.
# Here, we take the BCS relationship:
#
# ```math
# \sin\Theta = \frac{\Delta}{\sqrt{\Delta^2 + \omega_n^2}}
# ```
#
# to get the value of ``\Theta`` at ``r \to \infty``.
# We fit both ``\Theta`` and ``\Delta`` to a ``\tanh``
# with characteristic radius of ``1.6\xi_c``.

include(joinpath(@__DIR__, "..", "paper", "vortex", "init.jl"))

# Now, we can define our solver, which will take in a list of temperatures `tlist`
# and fields `hlist` to solve over.
#
# Ideally, one would define a function to generate a preconditioner, however
# here we can get by with just approximating using a finite difference Jacobian.
# Note that this will give us a huge runtime hit for very large systems, but
# as long as we keep ``N_{\rm grid}`` and ``N_{\rm energy}`` relatively small,
# we should be okay.

include(joinpath(@__DIR__, "..", "paper", "vortex", "solver.jl"))

# Now let's solve for an infinitessimal field over a range of temperatures:

tlist = [0.01, 0.1, 0.2, 0.5, 0.9]
hlist = [0.0]
u, converged, gcr_iter, newton_err = solve_usadel_vortex(tlist, hlist, pSolver);

# Plotting the order parameter normalized to its value at ``r \to \infty``

r = chebyshev_rational_nodes(pSolver.N_grid)
p = plot()
colors = palette(cgrad(:default), length(tlist) + 2)[2:(end-1)]
for (ti, t) in enumerate(tlist)
    plot!(
        p,
        r,
        u[slice_delta(pSolver), ti, 1] ./ u[slice_delta(pSolver)[end], ti, 1],
        markershape = :circ,
        markersize = 2,
        xlim = (-1, 11),
        palette = colors,
        label = L"t = %$t",
    )
end
plot!(ylabel = L"\Delta(r)/\Delta_{\infty}")
plot!(xlabel = L"r/\xi_c")
