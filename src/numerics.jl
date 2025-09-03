# numerical methods:
# options for iterative solvers
# sparse ultraspherical matrices
# grid<->coefficient Chebyshev transforms

"""
Struct for configuring iterative solver.
Specify convergence tolerance with `err_rel` and `err_abs`.
Maximum iterations are set with `max_iter`.
"""
struct IterativeParameters
    err_rel::Float64
    err_abs::Float64
    max_iter::Int
end

"""
Struct for configuring Newton-Krylov method.
`pNewton` and `pGCR` are `IterativeParameters` structs.
`Jf_fd` and `Jf_threshold` are used for constructing a sparse Jacobian used by
the preconditioning scheme. See [theta_jacobian](@ref) for more details. If
`matrix_free` then use Newton-Krylov method, otherwise use Newton-LU (i.e. for
Newton linear subsolve step, use an exact method).
"""
struct JFNKParameters
    pNewton::IterativeParameters
    pGCR::IterativeParameters
    Jf_fd::Float64
    Jf_threshold::Float64
    matrix_free::Bool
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
    function mult(ahat::Vector{Float64}, m::Int64, lambda::Int64)::SparseMatrixCSC{Float64,Int}

Multiplication matrix ``M_{\\lambda}[a]`` of size ``N \\times N`` and order `lambda` using
Chebyshev ``T`` coefficients given by `ahat` where ``N`` is the number of elements in `ahat`.
`m` allows the user to bandlimit the coefficients of `ahat`.
"""
function mult(ahat::Vector{Float64}, m::Int64, lambda::Int64)::SparseMatrixCSC{Float64,Int}
    N = length(ahat)
    # example usage
    #   N = 16
    #   x_n = Usadel.chebyshev_nodes(N)
    #   pDCTg2c = FFTW.plan_r2r!(x_n, FFTW.REDFT10, 1)
    #   pDCTc2g = FFTW.plan_r2r!(x_n, FFTW.REDFT01, 1)
    #   L = 1
    #   z_n = L * (1 .+ x_n) ./ (1 .- x_n)
    #   d = tanh.(z_n)
    #   ahat = (x_n .- 1).^2 / (2 * L)
    #   Usadel.chebyshev_coeffs!(d, pDCTg2c)
    #   Usadel.chebyshev_coeffs!(ahat, pDCTg2c)
    #   d = Usadel.sconv(N, 0) \ (Usadel.mult(ahat, 3, 1) * Usadel.diff(N, 1) * d)
    #   Usadel.chebyshev_values!(d, pDCTc2g)
    #   plot(z_n, d, xaxis=:log)
    #   plot!(z_n, sech.(z_n).^2, xaxis=:log)
    # compare errors with:
    #   d = tanh.(z_n)
    #   Usadel.chebyshev_coeffs!(d, pDCTg2c)
    #   s = sech.(z_n).^2
    #   Usadel.chebyshev_coeffs!(s, pDCTg2c)
    #   diff = Usadel.mult(ahat, 3, 1) * Usadel.diff(N, 1) * d .- Usadel.sconv(N, 0) * s
    #   plot(abs.(diff) .+ 1e-60, yaxis=:log, ylim=(1e-20, 1e0))
    M = spzeros(N, N)
    if lambda > 0
        a = sconv(N, lambda - 1) * ahat
    else
        a = ahat[:]
    end
    #M0 = sparse(1.0I, N, N)
    #lower = vcat([1], 2 * ones(N-2)) ./ (2 * collect(lambda:(lambda+N-2)))
    #upper = (2*lambda .+ collect(0:(N-2))) ./ (2 * collect((lambda+1):(lambda+N-1)))
    #M1 = 2 * lambda * spdiagm(-1 => lower, 1 => upper)
    #Mj = M0
    #Mjj = M0
    #for j = 0:(N-1)
    #    M += a[j + 1] * Mj
    #    if j == 0
    #        Mj = M1
    #        Mjj = M0
    #    else
    #        Mt = Mj
    #        Mj = 2 * (j + lambda) / (j + 1) * M1 * Mj - (j + 2 * lambda - 1)/(j + 1) * Mjj
    #        Mjj = Mt
    #    end
    #end
    for j = 0:(N-1)
        for k = 0:(N-1)
            M[j+1, k+1] = 0
            s0 = max(0, k-j)
            # construct linearlization coefficients from 3.9 in Olver/Townsend
            cjk = _c(lambda, s0, k, 2*s0 + j - k)
            for s = s0:k
                if (2 * s + j - k > m - 1)
                    break
                end
                if (2 * s + j - k >= 0)
                    #println(cjk)
                    M[j+1, k+1] += a[2*s+j-k+1]*cjk
                end
                cjk = _cnext(cjk, lambda, s, k, 2s + j - k)
            end
        end
    end
    droptol!(M, 1e-15)
    #M[abs.(M) .< 1e-12] .= 0
    return sparse(M)
end

function _c(lambda::Int64, s::Int64, j::Int64, k::Int64)::Float64
    c = (j + k + lambda - 2 * s)/(j + k + lambda - s)
    for t = 0:(s-1)
        c *= (lambda + t)/(1 + t)
        c *= (2 * lambda + j + k - 2s + t)/(lambda + j + k - 2*s + t)
    end
    for t = 0:(j-s-1)
        c *= (lambda + t)/(1 + t)
        c *= (k - s + 1 + t)/(k - s + lambda + t)
    end
    return c
end

function _MC(N::Int64, lambda::Int64, j::Int64)::SparseMatrixCSC{Float64,Int}
    if j == 0
        return sparse(1.0I, N, N)
    elseif j == 1
        lower = vcat([1], 2 * ones(N-2)) ./ (2 * collect(lambda:(lambda+N-2)))
        upper = (2*lambda .+ collect(0:(N-2))) ./ (2 * collect((lambda+1):(lambda+N-1)))
        println(lower)
        println(upper)
        return (2 * lambda) .* spdiagm(-1 => lower, 1 => upper)
    else
        return 2 * (j - 1 + lambda) / j * _MC(N, lambda, 1) * _MC(N, lambda, j - 1) -
               (j + 2 * lambda - 2) / j * _MC(N, lambda, j - 2)
    end
end

function _cnext(c::Float64, lambda::Int64, s::Int64, j::Int64, k::Int64)::Float64
    cn = c * (j + k + lambda - s)/(j + k + lambda - s + 1)
    cn *= (lambda + s) / (1 + s)
    cn *= (j - s) / (lambda + j - s - 1)
    cn *= (2lambda + j + k - s)/(lambda + j + k - s)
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
    nothing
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
    nothing
end

"""
    function mfgcr(
        feval::Function,
        Tinv::SparseArrays.UMFPACK.UmfpackLU{<:Number,Int64},
        u0::Vector{<:Number},
        pGCR::IterativeParameters,
    )::Tuple{Vector{Float64},Vector{<:Number}}

Use matrix-free generalized conjugate residuals method to solve the linearized
equation `Jf\\dx = -f0`. Uses sparse LU factors `Tinv` that approximate the
inverse of `Jf` to improve condition number of problem.

The Jacobian `Jf` is not actually computed, instead the Jacobian-vector product
is estimated with a first-order finite difference along each search direction in
the Krylov subspace. This is computed with `feval`, the system function.
The point to linearize/solve at is specified by `u0`, and the linear solve is
left-preconditioned with `Tinv`.

`pGCR` configures the maximum number of iterations and convergence tolerance of
the solver.

Returns the relative error in x-space `rnorms` and the solution `dx`.
"""
function mfgcr(
    feval::Function,
    Tinv::SparseArrays.UMFPACK.UmfpackLU{<:Number,Int64},
    u0::Vector{<:Number},
    p::Array{<:Number},
    Ap::Array{<:Number},
    pGCR::IterativeParameters,
)::Tuple{Vector{Float64},Vector{<:Number}}
    r0 = -feval(u0)
    r = Tinv \ r0[:]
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
        temp1 = Tinv \ temp2
        Ap[:, j] = temp1 #(Tinv \ (feval(u0 + (eps .* r)) + r0))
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
        Tinv::SparseArrays.UMFPACK.UmfpackLU{<:Number,Int64},
        uprev::Vector{<:Number},
        pSolver::JFNKParameters,
    )::Tuple{Bool,Vector{Int},Vector{Float64},Vector{<:Number}}

Uses Newton method to solve the nonlinear equation ``f(x) = 0`` for ``x``. The
system function ``f`` is specified by `feval`. If `pSolver.matrix_free`, then
uses sparse LU factors `Tinv` that approximate the inverse of `Jf` to improve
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
    Tinv::SparseArrays.UMFPACK.UmfpackLU{<:Number,Int64},
    uprev::Vector{<:Number},
    pSolver::JFNKParameters,
)::Tuple{Bool,Vector{Int},Vector{Float64},Vector{<:Number}}
    unext = uprev[:]
    unorm = norm(uprev, Inf)
    gcr_iter = Array{Int}(undef, pSolver.pNewton.max_iter + 1)
    error = Array{Float64}(undef, pSolver.pNewton.max_iter + 1)
    error[1] = unorm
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
        if (error[k] <= max(pSolver.pNewton.err_abs, pSolver.pNewton.err_rel * unorm))
            return true, gcr_iter[1:(k-1)], error[1:k], unext
        end
        if (pSolver.matrix_free)
            rGCR, dk = mfgcr(feval, Tinv, unext, p, Ap, pSolver.pGCR)
            gcr_iter[k] = length(rGCR)
        else
            Jf = Jacobian_FD(feval, unext, pSolver.Jf_fd)
            droptol!(sparse(Jf), pSolver.Jf_threshold)
            dk = Jf \ (-feval(unext))
        end
        unext = unext + dk
        error[k+1] = norm(dk, Inf)
        k = k + 1
    end
    converged = (error[k] <= max(pSolver.pNewton.err_abs, pSolver.pNewton.err_rel * unorm))
    return converged, gcr_iter[1:(k-1)], error[1:k], unext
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
