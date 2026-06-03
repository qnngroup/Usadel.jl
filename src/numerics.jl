# Usadel.jl
# Copyright (C) 2025  Reed Foster
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# numerical methods:
# options for iterative solvers
# sparse ultraspherical matrices
# grid<->coefficient Chebyshev transforms

"""
Struct for configuring iterative solver.

Criteria for convergence is `du < max(err_abs, norm(u0) * err_rel)`
where `u0` is the initial guess and `du` is the change in the
solution between iterations.

# Fields

  - `err_rel::Float64` - relative change in solution
  - `err_abs::Float64` - absolute change in solution
  - `max_iter::Int` - maximum number of iterations
"""
struct IterativeParameters
    err_rel::Float64
    err_abs::Float64
    max_iter::Int
end

"""
Struct for configuring Newton-Krylov method.

# Fields

  - `pNewton::IterativeParameters` - configuration for Newton method
  - `pGCR::IterativeParameters` - configuration for Krylov linear solve.
  - `matrix_free::Bool` - if `true`, use Newton-Krylov with finite-difference
    jacobian-vector product, otherwise use exact Newton.
"""
struct JFNKParameters
    pNewton::IterativeParameters
    pGCR::IterativeParameters
    matrix_free::Bool
    @doc """
        function JFNKParameters(
            newton_iter::Int,
            krylov_iter::Int;
            rel_tol::Float64 = 1e-9,
        )::JFNKParameters

    Construct convergence parameters for matrix-free
    Newton-Krylov solver with `newton_iter` max Newton
    iterations and `krylov_iter` max GCR iterations for
    Krylov linear solve step. `rel_tol` convergence
    criteria for relative change in solution is
    set to default of `1e-9`.
    """
    function JFNKParameters(
        newton_iter::Int,
        krylov_iter::Int;
        rel_tol::Float64 = 1e-9,
    )::JFNKParameters
        return new(
            IterativeParameters(rel_tol, 0, newton_iter),
            IterativeParameters(rel_tol, 0, krylov_iter),
            true,
        )
    end
    @doc """
        function JFNKParameters(; rel_tol::Float64 = 1e-9)::JFNKParameters

    Construct convergence parameters for matrix-free
    Newton-Krylov solver. `rel_tol` is convergence
    criteria for relative change in solution is
    set to default of `1e-9`. `pNewton.max_iter` is set
    to 20 and `pGCR.max_iter` is set to 100.
    """
    function JFNKParameters(; rel_tol::Float64 = 1e-9)::JFNKParameters
        return new(
            IterativeParameters(rel_tol, 0, 20),
            IterativeParameters(rel_tol, 0, 100),
            true,
        )
    end
    @doc """
        function JFNKParameters(
            newton_iter::Int;
            rel_tol::Float64 = 1e-9,
        )::JFNKParameters

    Construct convergence parameters for exact Newton
    solver. `newton_iter` sets maximum number of Newton
    iterations. `rel_tol` is convergence criteria for
    relative change in solution is set to default of `1e-9`.
    """
    function JFNKParameters(newton_iter::Int; rel_tol::Float64 = 1e-9)::JFNKParameters
        return new(
            IterativeParameters(rel_tol, 0, newton_iter),
            IterativeParameters(rel_tol, 0, 1),
            false,
        )
    end
    @doc """
        function JFNKParameters(
            pNewton::IterativeParameters,
            pGCR::IterativeParameters,
            matrix_free::Bool,
        )

    Basic constructor, most flexible.
    """
    function JFNKParameters(
        pNewton::IterativeParameters,
        pGCR::IterativeParameters,
        matrix_free::Bool,
    )
        return new(pNewton, pGCR, matrix_free)
    end
end

"""
    function diff(N::Int64, lambda::Int64)::SparseMatrixCSC{Float64,Int}

Ultraspherical differentiation matrix ``D_{\\lambda}`` of size ``N \\times N`` and order `lambda`.
"""
function diff(N::Int64, lambda::Int64)::SparseMatrixCSC{Float64,Int}
    return (2^(lambda - 1) * factorial(lambda - 1)) .* spdiagm(lambda => lambda:(N-1))
end

"""
    function sconv(N::Int64, lambda::Int64)::SparseMatrixCSC{Float64,Int}

Ultraspherical conversion matrix ``S_{\\lambda}`` of size ``N \\times N``.
``S_0`` converts Chebyshev T coefficients to the first ultraspherical basis.
"""
function sconv(N::Int64, lambda::Int64)::SparseMatrixCSC{Float64,Int}
    if lambda >= 1
        return spdiagm(
            0 => lambda ./ (lambda .+ collect(0:(N-1))),
            2 => -lambda ./ (lambda .+ collect(2:(N-1))),
        )
    end
    S0 = spdiagm(0 => ones(N), 2 => -ones(N - 2))
    S0[1, 1] = 2
    return S0 ./ 2
end

"""
    function mult(ahat::Vector{<:Number}, m::Int64, lambda::Int64)::SparseMatrixCSC{<:Number,Int}

Multiplication matrix ``M_{\\lambda}[a]`` of size ``N \\times N`` and order ``\\lambda`` using
Chebyshev ``T`` coefficients given by `ahat` where ``N`` is the number of elements in `ahat`.
`m` allows the user to bandlimit the coefficients of `ahat`.
"""
function mult(
    ahat::Vector{<:Number},
    m::Int64,
    lambda::Int64,
)::SparseMatrixCSC{<:Number,Int}
    N = length(ahat)
    M = spzeros(eltype(ahat), N, N)
    m = min(m, N)
    a = ahat[:]
    for k = 0:(lambda-1)
        a = sconv(N, k) * a
    end
    if lambda == 0
        # unlabeled eqn. after 2.7
        # Toeplitz part
        for k = 0:(m-1)
            M += 1 / 2 * spdiagm(N, N, k => a[k+1] * ones(N - k))
            M += 1 / 2 * spdiagm(N, N, -k => a[k+1] * ones(N - k))
        end
        # almost Hankel part
        for r = 2:m
            for j = 0:(r-2)
                M[r-j, j+1] += 1 / 2 * a[r]
            end
        end
        return M
    end
    for j = 0:(N-1)
        for k = 0:(N-1)
            M[j+1, k+1] = 0
            s0 = max(0, k - j)
            # construct linearization coefficients from 3.9 in Olver/Townsend
            cjk = _c(lambda, s0, k, 2 * s0 + j - k)
            for s = s0:k
                # bounds check for a
                if (2 * s + j - k > min(m, N) - 1)
                    break
                end
                # bounds check for a
                if (2 * s + j - k >= 0)
                    M[j+1, k+1] += a[2*s+j-k+1] * cjk
                end
                cjk = _cnext(cjk, lambda, s, k, 2s + j - k)
            end
        end
    end
    droptol!(M, 1e-15)
    return sparse(M)
end

"""
    function _c(lambda::Int64, s::Int64, j::Int64, k::Int64)::Float64

Helper function for [`mult`](@ref), generates linearization coefficients from eq 3.9
in [Olver/Townsend 2013](https://doi.org/10.1137/120865458).
Outputs ``c_s^{\\lambda}(j, k)``
"""
function _c(lambda::Int64, s::Int64, j::Int64, k::Int64)::Float64
    c = (j + k + lambda - 2 * s) / (j + k + lambda - s)
    for t = 0:(s-1)
        c *= (lambda + t) / (1 + t)
        c *= (2 * lambda + j + k - 2s + t) / (lambda + j + k - 2 * s + t)
    end
    for t = 0:(j-s-1)
        c *= (lambda + t) / (1 + t)
        c *= (k - s + 1 + t) / (k - s + lambda + t)
    end
    return c
end

"""
    function _cnext(c::Float64, lambda::Int64, s::Int64, j::Int64, k::Int64)::Float64

Helper function for [`mult`](@ref), generates linearization coefficients from eq 3.9
in [Olver/Townsend 2013](https://doi.org/10.1137/120865458).
Unlike [`_c`](@ref), outputs ``c_{s+1}^{\\lambda}(j, k+2)`` using recurrence relation
with previous input ``c_s^{\\lambda}(j, k)``.
"""
function _cnext(c::Float64, lambda::Int64, s::Int64, j::Int64, k::Int64)::Float64
    cn = c * (j + k + lambda - s) / (j + k + lambda - s + 1)
    cn *= (lambda + s) / (1 + s)
    cn *= (j - s) / (lambda + j - s - 1)
    cn *= (2lambda + j + k - s) / (lambda + j + k - s)
    cn *= (k - s + lambda) / (k - s + 1)
    return cn
end

"""
    function chebyshev_nodes(N_grid::Int64)::Vector{Float64}

Get the points on the interval ``(-1, 1)`` for the Chebyshev roots grid.
Points are ordered increasing from ``-1`` to ``1``.
"""
function chebyshev_nodes(N_grid::Int64)::Vector{Float64}
    x_n = cos.((pi / N_grid) .* ((0:(N_grid-1)) .+ 0.5))
    reverse!(x_n)
    return x_n
end

"""
    function chebyshev_coeffs!(u_n::Vector{<:Number}, pDCT2::FFTW.Plan)

Compute the Chebyshev T coefficients for the values `u_n` of a function
``u`` evaluated on the Chebyshev roots grid, using an FFTW DCT-II plan `pDCT2`.
"""
function chebyshev_coeffs!(u_n::Vector{<:Number}, pDCT2::FFTW.Plan)
    # pDCT2 = FFTW.r2r(u_n, FFTW.REDFT10, 1)
    reverse!(u_n)
    pDCT2 * u_n # in place
    u_n ./= length(u_n)
    # c_0 = 1/2, c_k = 1 otherwise
    u_n[1] /= 2.0
    return nothing
end

"""
    function chebyshev_values!(uhat_k::Vector{<:Number}, pDCT3::FFTW.Plan)

Compute the values `u_n` of a function ``u`` approximated by the Chebyshev T
coefficients `uhat_k`, using an FFTW DCT-III plan `pDCT3`.
"""
function chebyshev_values!(uhat_k::Vector{<:Number}, pDCT3::FFTW.Plan)
    uhat_k[1] *= 2.0
    # pDCT3 = FFTW.r2r(uhat_k, FFTW.REDFT01, 1)
    pDCT3 * uhat_k
    uhat_k ./= 2.0
    reverse!(uhat_k)
    return nothing
end

"""
    function chebyshev_coeffs!(u_n::Vector{<:Number}, scale::SparseMatrixCSC{<:Number, Int})

Overloaded definition of [`chebyshev_coeffs!`](@ref) for use with finite difference
solver. Does nothing since there's no transform for finite difference.
"""
function chebyshev_coeffs!(u_n::Vector{<:Number}, scale::Int)
    return nothing
end

"""
    function chebyshev_values!(uhat_k::Vector{<:Number}, scale::SparseMatrixCSC{<:Number, Int})

Overloaded definition of [`chebyshev_values!`](@ref) for use with finite difference
solver. Does nothing since there's no transform for finite difference.
"""
function chebyshev_values!(uhat_k::Vector{<:Number}, scale::Int)
    return nothing
end

"""
    function mfgcr(
        feval::Function,
        preconditioner!::Function,
        u0::Vector{<:Number},
        p::Array{<:Number},
        Ap::Array{<:Number},
        pGCR::IterativeParameters,
    )::Tuple{Vector{Float64},Vector{<:Number}}

Use matrix-free generalized conjugate residuals method to solve the linearized
equation `Jf\\dx = -f0`. Uses function `preconditioner!` that approximates the
inverse of `Jf` to improve condition number of problem.

The Jacobian `Jf` is not actually computed, instead the Jacobian-vector product
is estimated with a first-order finite difference along each search direction in
the Krylov subspace. This is computed with `feval`, the system function.
The point to linearize/solve at is specified by `u0`, and the linear solve is
left-preconditioned with `preconditioner`.

`pGCR` configures the maximum number of iterations and convergence tolerance of
the solver.

Returns the relative error in x-space `rnorms` and the solution `dx`.
"""
function mfgcr(
    feval::Function,
    preconditioner!::Function,
    u0::Vector{<:Number},
    p::Array{<:Number},
    Ap::Array{<:Number},
    pGCR::IterativeParameters,
)::Tuple{Vector{Float64},Vector{<:Number}}
    r0 = -feval(u0)
    r = similar(r0)
    preconditioner!(r, r0)
    rnorms = Array{Float64}(undef, pGCR.max_iter)
    rnorms[1] = norm(r0, 2)
    du = zeros(eltype(u0), length(u0)) # does actually need to be initialized to zero
    temp1 = similar(du)
    temp2 = similar(du)
    j = 1
    eps_x = 1e-9 * norm(u0, 2)
    local beta = 0.0
    while (j < pGCR.max_iter)
        eps = eps_x / rnorms[j]
        if (rnorms[j] < max(pGCR.err_abs, rnorms[1] * pGCR.err_rel))
            return rnorms[1:j], du
        end
        p[:, j] = r
        temp1 = eps .* r
        temp2 = u0 + temp1
        temp1 = feval(temp2)
        temp2 = temp1 + r0
        #temp1 <- (Tinv \ (feval(u0 + (eps .* r)) + r0))
        preconditioner!(temp1, temp2)
        Ap[:, j] = temp1
        @views Ap[:, j] .*= (1.0 / eps)
        if (j > 1)
            for i = 1:(j-1)
                @views beta = Ap[:, j]' * Ap[:, i]
                for k = 1:length(u0)
                    dp = beta * p[k, i]
                    dAp = beta * Ap[k, i]
                    p[k, j] = p[k, j] - dp
                    Ap[k, j] = Ap[k, j] - dAp
                end
            end
        end
        @views norm_Ap = norm(Ap[:, j], 2)
        for i = 1:length(u0)
            Ap[i, j] /= norm_Ap
            p[i, j] /= norm_Ap
        end
        @views alpha = r' * Ap[:, j]
        for i = 1:length(u0)
            du[i] += alpha * p[i, j]
            r[i] -= alpha * Ap[i, j]
        end
        rnorms[j+1] = norm(r, 2)
        j = j + 1
    end
    return rnorms[1:j], du
end

"""
    function newton(
        feval::Function,
        preconditioner!::Function,
        uprev::Vector{<:Number},
        pSolver::JFNKParameters,
    )::Tuple{Bool,Vector{Int},Vector{Float64},Vector{<:Number}}

Uses Newton method to solve the nonlinear equation ``f(x) = 0`` for ``x``. The
system function ``f`` is specified by `feval`. If `pSolver.matrix_free`, then
uses a function `preconditioner!` that approximate the inverse of `Jf` to improve
condition number of problem.

If `psolver.matrix_free` is `false`, then approximates Jacobian with a
finite-difference calculation at each iteration and uses an exact-LU solver
to determine the update.

`pSolver` configures the maximum number of iterations and convergence tolerance
of the solver, as well as the finite difference step size and tolerance for the
LU solve method.

Returns whether or not the solver converged, the number of iterations taken by
the matrix-free Krylov solver, the relative error in ``x`` after each iteration,
and the solution ``x``.
"""
function newton(
    feval::Function,
    preconditioner!::Function,
    uprev::Vector{<:Number},
    pSolver::JFNKParameters,
)::Tuple{Bool,Vector{Int},Vector{Float64},Vector{<:Number}}
    unext = uprev[:]
    unorm = norm(uprev, Inf)
    gcr_iter = Array{Int}(undef, pSolver.pNewton.max_iter + 1)
    newton_err = Array{Float64}(undef, pSolver.pNewton.max_iter + 1)
    newton_err[1] = unorm
    k = 1
    dk = similar(unext)
    # pre-allocate GCR table
    if (pSolver.matrix_free)
        p = Array{eltype(uprev)}(undef, length(uprev), pSolver.pGCR.max_iter)
    else
        p = Array{Float64}(undef, 1, 1)
    end
    Ap = similar(p)
    while (k <= pSolver.pNewton.max_iter)
        if (newton_err[k] <= max(pSolver.pNewton.err_abs, pSolver.pNewton.err_rel * unorm))
            return true, gcr_iter[1:(k-1)], newton_err[1:k], unext
        end
        if (pSolver.matrix_free)
            rGCR, dk = mfgcr(feval, preconditioner!, unext, p, Ap, pSolver.pGCR)
            gcr_iter[k] = length(rGCR)
        else
            Jf = Jacobian_FD(feval, unext, pSolver.pNewton.err_rel * 1e3)
            droptol!(sparse(Jf), pSolver.pNewton.err_rel * 1e3)
            dk = Jf \ (-feval(unext))
        end
        unext = unext + dk
        newton_err[k+1] = norm(dk, Inf)
        k = k + 1
    end
    converged =
        (newton_err[k] <= max(pSolver.pNewton.err_abs, pSolver.pNewton.err_rel * unorm))
    return converged, gcr_iter[1:(k-1)], newton_err[1:k], unext
end

"""
    function Jacobian_FD(feval::Function, u0::Vector{<:Number}, eps::Float64)::Array{<:Number}

Approximates the Jacobian of a function `feval` at a point `u0` using a finite
difference method with a relative step size for each element of `u0` configured
by `eps`. If `u0` has elements equal to zero, a step size of ``10^{-12}`` is
used.
"""
function Jacobian_FD(feval::Function, u0::Vector{<:Number}, eps::Float64)::Array{<:Number}
    Jf = Array{eltype(u0)}(undef, length(u0), length(u0))
    for i = 1:length(u0)
        eps_x = max(abs(u0[i] * eps), 1e-12)
        evet = zeros(length(u0))
        evet[i] = 1
        Jf[:, i] = sparse((1 / eps_x) .* (feval(u0 + evet .* eps_x) - feval(u0)))
    end
    return Jf
end

"""
    function int_ChebyTn(N::Int)::Array{Float64}

Coefficients of integrals of first `N` Chebyshev polynomials
over the interval ``[-1,1]``.
"""
function int_ChebyTn(N::Int)::Array{Float64}
    int_Tn = (1 .+ (-1) .^ (0:(N-1))) ./ (1 .- (0:(N-1)) .^ 2)
    if N >= 2
        int_Tn[2] = 0
    end
    return int_Tn
end

"""
    function chebyshev_interp(uhat_k::Vector{<:Number}, grid::Vector{Float64})

Compute values on arbitrary gridpoints `grid` of Chebyshev series given by `uhat_k`.
"""
function chebyshev_interp(uhat_k::Vector{<:Number}, grid::Vector{Float64})
    u_n = Array{eltype(uhat_k)}(undef, length(grid))
    for (n, x) in enumerate(grid)
        u_n[n] = 0
        for (k, uhk) in enumerate(uhat_k)
            u_n[n] += uhk * cos((k - 1) * acos(x))
        end
    end
    return u_n
end

"""
    function clenshaw_curtis(N::Int)::Tuple{Vector{Float64}, Vector{Float64}}

Computes weights ``w`` and abscissae ``x`` for ``N``-point Clenshaw-Curtis quadrature
using interior Chebyshev "roots" grid.
"""
function clenshaw_curtis(N::Int, grid::Symbol)::Tuple{Vector{Float64},Vector{Float64}}
    if grid == :interior
        m = (1 .- (-1) .^ (1:N)) ./ (1:N)
        t = pi/(N+1) .* (1:N)
        w = sin.(t)/(N+1) .* FFTW.r2r(m, FFTW.RODFT00)
    else
        m = int_ChebyTn(N)
        t = pi/(N-1) .* (0:(N-1))
        w = 1/(N-1) * FFTW.r2r(m, FFTW.REDFT00)
        w[1] /= 2.0
        w[end] /= 2.0
    end
    x = cos.(t)
    return x, w
end
