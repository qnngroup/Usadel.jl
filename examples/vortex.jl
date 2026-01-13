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
using LinearAlgebra

# Now, we can set up the solver.

N_grid = 64
N_energy = 8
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

# We'll also define a function which returns the values of r that are a
# remapping of the roots grid for the Chebyshev polynomial (i.e. roots of the Tn).

function chebyshev_rational_nodes(N::Int64)::Vector{Float64}
    x = chebyshev_nodes(pSolver.N_grid)
    r = (1 .+ x) ./ (1 .- x)
    return r
end;

# Now we can define the function that solves the Usadel equation in cylindrical coordinates
# when its output is zero

function f_usadel_vortex(
    uhat::Vector{Float64},
    t::Float64,
    h::Float64,
    pSolver::SolverParameters,
)::Vector{Float64}
    f = zeros(size(uhat))
    s_delta = slice_delta(pSolver)
    s_theta = slice_theta(pSolver)
    temp_theta = Vector{Float64}(undef, pSolver.N_grid)
    temp = Vector{Float64}(undef, pSolver.N_grid)
    r = chebyshev_rational_nodes(pSolver.N_grid)
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_theta_energy(pSolver, ne)]
        temp_theta = uhat[s_theta_energy]
        chebyshev_values!(temp_theta, pSolver.dct_c2g)
        for nx = 1:(pSolver.N_grid)
            qr = 1/r[nx] - r[nx] * h
            temp[nx] = uhat[s_delta[nx]] * cos(temp_theta[nx])
            temp[nx] -= (omega_n + qr^2 * cos(temp_theta[nx])) * sin(temp_theta[nx])
        end
        chebyshev_coeffs!(temp, pSolver.dct_g2c)
        f[s_theta_energy] = pSolver.S1S0 * temp
        temp = (pSolver.D1rc) * uhat[s_theta_energy]
        temp = pSolver.luS0 \ temp
        Usadel.chebyshev_values!(temp, pSolver.dct_c2g)
        for nx = 1:(pSolver.N_grid)
            temp[nx] = temp[nx]/r[nx]
        end
        chebyshev_coeffs!(temp, pSolver.dct_g2c)
        f[s_theta_energy] += pSolver.S1S0 * temp
        f[s_theta_energy] += (pSolver.D2rc) * uhat[s_theta_energy]
        f[s_theta_energy[end]] = pSolver.dirichlet[1]' * uhat[s_theta_energy]
        f[s_theta_energy] .*= omega_n
    end
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_theta_energy(pSolver, ne)]
        temp_theta = uhat[s_theta_energy]
        chebyshev_values!(temp_theta, pSolver.dct_c2g)
        for nx = 1:(pSolver.N_grid)
            f[s_delta[nx]] +=
                pSolver.matsubara_weights[ne] *
                (uhat[s_delta[nx]] / omega_n - sin(temp_theta[nx]))
        end
    end
    for nx = 1:(pSolver.N_grid)
        f[s_delta[nx]] *= 2 * pi * t
        f[s_delta[nx]] += uhat[s_delta[nx]] * log(t)
    end
    return f
end;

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

function generate_uinit_vortex(t::Float64, pSolver::SolverParameters)::Vector{Float64}
    uinit = zeros(size_u(pSolver))
    s_delta = slice_delta(pSolver)
    s_theta = slice_theta(pSolver)
    theta_temp = zeros(pSolver.N_grid)
    theta_approx(delta, omega) = asin(delta / sqrt(delta^2 + omega^2))
    r = chebyshev_rational_nodes(pSolver.N_grid)
    uinit[s_delta] = 1.764 * tanh(1.74 * sqrt(1/t - 1)) * tanh.(r ./ 1.6)
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_theta_energy(pSolver, ne)]
        for nx = 1:(pSolver.N_grid)
            theta_temp[nx] = theta_approx(uinit[s_delta[end]], omega_n) * tanh(r[nx]/1.6)
        end
        chebyshev_coeffs!(theta_temp, pSolver.dct_g2c)
        uinit[s_theta_energy] = theta_temp
    end
    return uinit
end;

# Now, we can define our solver, which will take in a list of temperatures `tlist`
# and fields `hlist` to solve over.
#
# Ideally, one would define a function to generate a preconditioner, however
# here we can get by with just approximating using a finite difference Jacobian.
# Note that this will give us a huge runtime hit for very large systems, but
# as long as we keep ``N_{\rm grid}`` and ``N_{\rm energy}`` relatively small,
# we should be okay.

function solve_usadel_vortex(
    tlist::AbstractArray{Float64},
    hlist::AbstractArray{Float64},
    pSolver::SolverParameters,
)::Tuple{Array{Float64},Bool,Array{Array{Int}},Array{Array{Float64}}}
    u = zeros(Float64, size_u(pSolver), length(tlist), length(hlist))
    gcr_iter = Array{Array{Int}}(undef, length(tlist), length(hlist))
    newton_err = Array{Array{Float64}}(undef, length(tlist), length(hlist))
    converged_list = Array{Bool}(undef, length(tlist))
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local converged
        uinit = generate_uinit_vortex(t, pSolver)
        if pSolver.pJFNK.matrix_free
            Jf_fd = sparse(
                Usadel.Jacobian_FD(
                    (uh_t) -> f_usadel_vortex(uh_t, t, hlist[1], pSolver),
                    uinit,
                    1e-6,
                ),
            )
            N_order_param = size_delta(pSolver)
            Jf_fd_upper = Jf_fd[:, :]
            Jf_fd_upper[(N_order_param+1):end, 1:N_order_param] .= 0
            droptol!(Jf_fd_upper, 0)
            Jf_fd_upper = sparse(Jf_fd_upper)
            Tinv_usadel = lu(Jf_fd_upper)
        else
            Tinv_usadel = lu(sparse(1.0I, 2, 2))
        end
        for (hi, h) in enumerate(hlist)
            if (hi == 1)
                uguess = uinit
            else
                uguess = u[:, ti, hi-1]
            end
            converged, gcr_iter[ti, hi], newton_err[ti, hi], u[:, ti, hi] = Usadel.newton(
                (uh_t) -> f_usadel_vortex(uh_t, t, h, pSolver),
                Tinv_usadel,
                uguess,
                pSolver.pJFNK,
            )
            if (!converged)
                error_msg = "did not converge for t = $(t), h = $(h), "
                error_msg *= "gcr iter = $(gcr_iter[ti, hi]), "
                error_msg *= "newton err = $(newton_err[ti, hi])"
                println(error_msg)
                return u, false, gcr_iter, newton_err
            end
        end
        converged_list[ti] = converged
    end
    return u, reduce(&, converged_list), gcr_iter, newton_err
end

# Now let's solve for an infinitessimal field over a range of temperatures:

tlist = [0.01, 0.1, 0.2, 0.5, 0.9]
hlist = [0.0]
u, converged, gcr_iter, newton_err = solve_usadel_vortex(tlist, hlist, pSolver)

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
