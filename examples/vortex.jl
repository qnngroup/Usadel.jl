# # Modeling of vortices
# This example is a bit different, since we're going under the hood a bit to
# construct our own solver using some of the tools provided by this package.

# ## Background
# In order to model a vortex in one dimension, we will switch to cylindrical coordinates.
# The following equation for modeling the Usadel equation in cylindrical coordinates is reported in
# [Stolyarov et. al. Nat Comm 2018](https://doi.org/10.1038/s41467-018-04582-1) and
# [Golubov JLowTempPhys 1988](https://doi.org/10.1007/BF00683247)
# ```math
# \partial_r^2\Theta + \frac{1}{r}\partial_r\Theta - 2(\omega_n + Q^2(r)\cos\Theta)\sin\Theta + 2\Delta\cos\Theta = 0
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
# We could do the same for the nonlinear differential operator ``r^{-1}\partial_r``,
# however in this case the nonlinear coefficient does not change between iterations,
# so we can precompute a multiplication operator ``M_{\lambda}[r^{-1}]``.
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
# \mathfrak{D}_2\hat\Theta + \mathcal{S}_1\mathcal{M}_1[r^{-1}]\mathfrak{D}_1\hat\Theta + \mathcal{S}_1\mathcal{S}_0\mathcal{F}[2|\Delta|\cos\Theta - 2(\omega_n + Q^2(r)\cos\Theta)\sin\Theta)] = 0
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

# Now, we can set up the solver.

N_grid = 32
N_energy = 6
pJFNK = JFNKParameters(20, 50)
pSolver = SolverParameters(N_grid, N_energy, pJFNK, :ultraspherical, :monienfrac);

# Notice that since we are only modeling a single material, the choice of units means we don't actually
# need to define a material at all, and since we are using a semi-infinite interval for the radius,
# we also don't need to specify any details about the problem other than the (suitably-normalized)
# external magnetic field ``h`` and temperature ``t``.
#
# For simplicity, we'll redefine new slicing functions to access ``\Theta`` and ``\Delta`` within
# our unknown variable:

function size_delta(pSolver::SolverParameters)::Int
    return pSolver.N_grid
end

function size_theta(pSolver::SolverParameters)::Int
    return pSolver.N_energy * pSolver.N_grid
end

function size_u(pSolver::SolverParameters)::Int
    return size_delta(pSolver) + size_theta(pSolver)
end

function slice_delta(pSolver::SolverParameters)::UnitRange{Int64}
    return 1:size_delta(pSolver)
end

function slice_theta(pSolver::SolverParameters)::UnitRange{Int64}
    return (size_delta(pSolver)+1):size_u(pSolver)
end

function slice_theta_energy(pSolver::SolverParameters, ne::Int64)::UnitRange{Int64}
    offset = (ne - 1) * pSolver.N_grid + 1
    return offset:(offset-1+pSolver.N_grid)
end;

# Now we can define the function that solves the Usadel equation in cylindrical coordinates
# when its output is zero
function f_usadel(
    uhat::Vector{Float64},
    t::Float64,
    h::Float64,
    pSolver::SolverParameters,
)::Nothing
    f = zeros(size(uhat))
    s_delta = slice_delta(pSolver)
    s_theta = slice_theta(pSolver)
    temp_theta = Vector{Float64}(undef, pSolver.N_grid)
    temp = Vector{Float64}(undef, pSolver.N_grid)
    x = chebyshev_nodes(pSolver.N_grid)
    r = (1 .+ x) ./ (1 .- x)
    D2 = laplacian_cylindrical(pSolver)
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_theta_energy(pSolver, ne)]
        temp_theta = uhat[s_theta_energy]
        chebyshev_values!(temp_theta, pSolver.dct_c2g)
        for nx = 1:(pSolver.N_grid)
            qr = 1/r[nx] * (1 - r[nx]^2 * h)
            temp[nx] = uhat[s_delta[nx]] * cos(temp_theta[nx])
            temp[nx] -= (omega_n + qr^2 * cos(temp_theta[nx])) * sin(temp_theta[nx])
            temp[nx] *= 2
        end
        chebyshev_coeffs!(temp, pSolver.dct_g2c)
        f[s_theta_energy] = pSolver.S1S0 * temp
        f[s_theta_energy] += D2 * uhat[s_theta_energy]
        f[s_theta_energy[end-1]] = pSolver.dirichlet[1]' * uhat[s_theta_energy]
        f[s_theta_energy[end]] = pSolver.neumann[2]' * uhat[s_theta_energy]
    end
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_theta_energy(pSolver, ne)]
        temp_theta = uhat[s_theta_energy]
        chebyshev_values!(temp_theta, pSolver.dct_c2g)
        for nx = 1:(pSolver.N_grid)
            f[s_delta[nx]] +=
                pSolver.matsubara_weights[ne] *
                (uhat[s_delta[nx]] / omega_n - sin(temp[nx]))
        end
    end
    for nx = 1:(pSolver.N_grid)
        f[s_delta[nx]] *= 2 * pi * t
        f[s_delta[nx]] += uhat[s_delta[nx]] * log(t)
    end
end

function laplacian_cylindrical(pSolver::SolverParameters)::SparseMatrixCSC{Float64,Int}
    x = chebyshev_nodes(pSolver.N_grid)
    rinv = (1 .- x) ./ (1 .+ x)
    chebyshev_coeffs!(rinv, pSolver.dct_g2c)
    return pSolver.D2rc + pSolver.S1 * mult(rinv, pSolver.N_grid, 1) * pSolver.D1rc
end;
