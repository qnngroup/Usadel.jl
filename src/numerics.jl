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
    return (2^(lambda - 1) * factorial(lambda - 1)) .* spdiagm(lambda => lambda:N-1)
end

"""
    function sconv(N::Int64, lambda::Int64)::SparseMatrixCSC{Float64,Int}

Ultraspherical conversion matrix ``S_{\\lambda}`` of size ``N \\times N``.
``S_0`` converts Chebyshev T coefficients to the first ultraspherical basis.
"""
function sconv(N::Int64, lambda::Int64)::SparseMatrixCSC{Float64,Int}
    if lambda >= 1
        return spdiagm(
            0 => lambda ./ (lambda .+ collect(0:N-1)),
            2 => -lambda ./ (lambda .+ collect(2:N-1)),
        )
    end
    S0 = spdiagm(0 => ones(N), 2 => -ones(N - 2))
    S0[1, 1] = 2
    return S0 ./ 2
end

"""
    function chebyshev_extrema(N_grid::Int64)::Vector{Float64}

Get the points on the interval ``[-1, 1]`` for the Chebyshev extrema grid.
Points are ordered increasing from ``-1`` to ``1``.
"""
function chebyshev_extrema(N_grid::Int64)::Vector{Float64}
    x_n = cos.(pi / (N_grid - 1) .* (0:N_grid-1))
    reverse!(x_n)
    return x_n
end

"""
    function chebyshev_roots(N_grid::Int64)::Vector{Float64}

Get the points on the interval ``(-1, 1)`` for the Chebyshev roots grid.
Points are ordered increasing from ``-1`` to ``1``.
"""
function chebyshev_roots(N_grid::Int64)::Vector{Float64}
    x_n = cos.((pi / N_grid) .* ((0:N_grid-1) .+ 0.5))
    reverse!(x_n)
    return x_n
end

"""
    function chebyshev_coeffs!(u_n::Vector{<:Number}, pDCT1::FFTW.Plan)

Compute the Chebyshev T coefficients for the values `u_n` of a function
``u`` evaluated on the Chebyshev extrema grid, using an FFTW DCT-I plan `pDCT1`.
"""
function chebyshev_coeffs!(u_n::Vector{<:Number}, pDCT1::FFTW.Plan)
    # pDCT1 = FFTW.r2r(u_n, FFTW.REDFT00, 1)
    pDCT1 * u_n # in place
    u_n ./= length(u_n) - 1.0
    # c_0, c_(N-1) = 2, c_k = 1 otherwise
    u_n[1] /= 2.0
    u_n[end] /= 2.0
    nothing
end

"""
    function chebyshev_values!(uhat_k::Vector{<:Number}, pDCT1::FFTW.Plan)

Compute the values `u_n` of a function ``u`` approximated by the Chebyshev T
coefficients `uhat_k`, using an FFTW DCT-I plan `pDCT1`.
"""
function chebyshev_values!(uhat_k::Vector{<:Number}, pDCT1::FFTW.Plan)
    # DCT is its own inverse, so undo division by c_k
    uhat_k[1] *= 2.0
    uhat_k[end] *= 2.0
    # pDCT1 = FFTW.r2r(uhat_k, FFTW.REDFT00, 1)
    pDCT1 * uhat_k
    uhat_k ./= 2.0
    nothing
end


"""
    function chebyshev_roots_coeffs!(u_n::Vector{<:Number}, pDCT2::FFTW.Plan)

Compute the Chebyshev T coefficients for the values `u_n` of a function
``u`` evaluated on the Chebyshev roots grid, using an FFTW DCT-II plan `pDCT2`.
"""
function chebyshev_roots_coeffs!(u_n::Vector{<:Number}, pDCT2::FFTW.Plan)
    # pDCT2 = FFTW.r2r(u_n, FFTW.REDFT10, 1)
    pDCT2 * u_n # in place
    u_n ./= length(u_n)
    # c_0 = 1/2, c_k = 1 otherwise
    u_n[1] /= 2.0
    nothing
end

"""
    function chebyshev_roots_values!(uhat_k::Vector{<:Number}, pDCT3::FFTW.Plan)

Compute the values `u_n` of a function ``u`` approximated by the Chebyshev T
coefficients `uhat_k`, using an FFTW DCT-III plan `pDCT3`.
"""
function chebyshev_roots_values!(uhat_k::Vector{<:Number}, pDCT3::FFTW.Plan)
    uhat_k[1] *= 2.0
    # pDCT3 = FFTW.r2r(uhat_k, FFTW.REDFT01, 1)
    pDCT3 * uhat_k
    uhat_k ./= 2.0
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
    pGCR::IterativeParameters,
)::Tuple{Vector{Float64},Vector{<:Number}}
    r0 = -feval(u0)
    r = Tinv \ r0[:]
    rnorms = Array{Float64}(undef, pGCR.max_iter)
    rnorms[1] = norm(r0, 2)
    p = Array{eltype(u0)}(undef, length(u0), pGCR.max_iter)
    Ap = similar(p)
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
            for i = 1:j-1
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
    while (k <= pSolver.pNewton.max_iter)
        if (error[k] <= max(pSolver.pNewton.err_abs, pSolver.pNewton.err_rel * unorm))
            return true, gcr_iter[1:k-1], error[1:k], unext
        end
        if (pSolver.matrix_free)
            rGCR, dk = mfgcr(feval, Tinv, unext, pSolver.pGCR)
            gcr_iter[k] = length(rGCR)
        else
            Jf = Jacobian_FD(feval, unext, 1e-6)
            droptol!(sparse(Jf), 1e-6)
            dk = Jf \ (-feval(unext))
        end
        unext = unext + dk
        error[k+1] = norm(dk, Inf)
        k = k + 1
    end
    converged = (error[k] <= max(pSolver.pNewton.err_abs, pSolver.pNewton.err_rel * unorm))
    return converged, gcr_iter[1:k-1], error[1:k], unext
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
    int_Tn = (1 .+ (-1) .^ (0:N-1)) ./ (1 .- (0:N-1) .^ 2)
    if N >= 2
        int_Tn[2] = 0
    end
    return int_Tn
end

"""
    function discrete_gauss_quadrature(N::Int64)::Tuple{Vector{Float64},Vector{Float64}}

Returns ``w_k``, ``x_k``, the weights and abscissae that approximate the
infinite series:

``\\sum_{n=1}^{\\infty}f(n) = \\sum_{k=1}^{N}w_kf(x_k) + \\epsilon_N``

for ``f(z)`` with asymptotic expansion in powers of ``z^{-2}``. Note that this
is not optimal for the Matsubara sums in the Usadel equation and will likely
require many terms at lower temperatures. However, it is still better than
a direct sum and has better numerical stability than Euler-Maclaurin.

Ideally, one would construct a quadrature rule that well-approximates summands
with both odd and even symmetry (since the equilibrium solution to the Usadel
equations has summand with a 1/n^3 dependence)
"""
function discrete_gauss_quadrature(N::Int64)::Tuple{Vector{Float64},Vector{Float64}}

    mu_0 = (pi^2) / 6

    # construct Jacobi matrix
    a_n = (2 * pi^2) ./ ((1:4:(4*N-3)) .* (5:4:(4*N+1)))
    a_n[1] = pi^2 / 15
    b_n = (pi^4) ./ ((3:4:(4*N-5)) .* ((5:4:(4*N-3)) .^ 2) .* (7:4:(4*N-1)))
    J = spdiagm(-1 => sqrt.(b_n), 0 => a_n, 1 => sqrt.(b_n))

    # get eigenvalues and QR factorization with ArnoldiMethod.jl
    # use BigFloat to get sufficient precision for Krylov method
    # the decomposition seems nondeterministic
    decomp, history = partialschur(BigFloat.(J), nev = N, tol = 1e-30, which = :LM)
    # LinearAlgebra's eigen doesn't like DoubleFloat
    lambda, v = eigen(Float64.(decomp.R))
    v = decomp.Q * v

    # can also just do this with LinearAlgebra.jl:
    # lambda, v = eigen(Array(J))

    # normal Golub-Welsh:
    # x_k = lambda
    # w_k = mu_0 .* (v[1, :]) .^ 2
    #
    # however, because p_n(z) are orthogonal polynomials in z = 1/k^2,
    # x_k = 1/sqrt(lambda)
    # w_k are scaled as well by 1/lambda (1/sqrt(lambda)^2)

    x_k = 1 ./ sqrt.(lambda)
    w_k = (mu_0 ./ lambda) .* (v[1, :]) .^ 2
    # abscissae in increasing order
    reverse!(x_k)
    reverse!(w_k)
    return w_k, x_k
end


"""
    function bernoulli_over_factorial(N_max)::Array{BigFloat}

Calculates ``\\frac{B_n}{n!}`` for ``n < N_{\\rm max}``.
"""
function bernoulli_over_factorial(N_max)::Array{BigFloat}
    Bn = Array{BigFloat}(undef, N_max + 1)
    for n = 0:N_max
        krange = 0:n-1
        if (n > 1) & (n % 2 == 1)
            Bn[n+1] = 0
        else
            Bn[n+1] =
                (n == 0 ? 1 : 0) / factorial(big(n)) -
                sum(Bn[1:n] ./ BigFloat.(n .- krange .+ 1) ./ factorial.(big.(n .- krange)))
        end
    end
    return Bn
end

"""
    function riemann_zeta(N_max::Int64)::Vector{BigFloat}
Computes a lookup table of ``\\zeta(n)`` evaluated at integer `n` up to `N_max`.
For even `n = 2m`, uses closed form:
``\\zeta(2m) = \\frac{|B_{2m}|(2\\pi)^{2m}}{2(2m)!}``
For odd `n = 2m + 1`, uses precomputed lookup table for small `n`.
Approximates series with a truncated sum of 1000 elements for `n > 9`.
"""
function riemann_zeta(N_max::Int64)::Vector{BigFloat}
    zeta = zeros(BigFloat, N_max - 1)
    B2n_2n! = bernoulli_over_factorial(2 * N_max)
    for n = 1:N_max-1
        if (n + 1) % 2 == 0
            zeta[n] = abs(B2n_2n![n+2]) * (2 * BigFloat(pi))^(n + 1) / 2
        else
            if n + 1 == 3
                zeta[n] = big"1.20205690315959428539973816151"
            elseif n + 1 == 5
                zeta[n] = big"1.03692775514336992633136548645"
            elseif n + 1 == 7
                zeta[n] = big"1.00834927738192282683979754984"
            elseif n + 1 == 9
                zeta[n] = big"1.00200839282608221441785276923"
            elseif n + 1 == 11
                zeta[n] = big"1.00049418860411946455870228252"
            elseif n + 1 == 13
                zeta[n] = big"1.00012271334757848914675183652"
            else
                zeta[n] = sum(BigFloat.((1:100000)) .^ (-1.0 * (n + 1)))
            end
        end
    end
    return zeta
end

function monien_odd(N::Int64)::Tuple{Vector{Float64},Vector{Float64}}
    a_n = zeros(N)
    b_n = zeros(N - 1)
    M = riemann_zeta(2 * N + 2)[3:end]
    #for n = 2:N
    #end
end

# ported from PARI/GP
function qd(M::Vector{BigFloat}, n::Int64)::Vector{BigFloat}
    n2 = Int(floor(n / 2))
    q = zeros(BigFloat, n + 1)
    e = zeros(BigFloat, n)
    c = zeros(BigFloat, n + 1)
    c[1] = M[1]
    for k = 1:n
        # should check if M[k] is zero
        q[k] = M[k+1] / M[k]
    end
    for j = 1:Int(floor(n / 2))
        c[2*j] = -q[1]
        for k = 0:(n-2*j)
            e[k+1] = (e[k+2] + q[k+2]) - q[k+1]
        end
        for k = 0:(n-2*j)
            q[k+1] = (q[k+2] * e[k+2]) / e[k+1]
        end
        c[2*j+1] = -e[1]
    end
    if (n % 2) == 1
        c[n+1] = -q[1]
    end
    return c
end

# ported from PARI/GP
# see https://arxiv.org/pdf/1309.2877
function veczeta(a::Int64, b::Int64, N::Int64)::Vector{BigFloat}
    # number of iterations
    n = 128
    # PARI actually does some calculation for how many iterations are needed to
    # reach desired precision. 128 seems to work reasonably well (and is the
    # value for the default when prec=320).
    c = BigInt(2)^(2 * n - 1)
    d = BigFloat(c)
    z = zeros(BigFloat, N)
    for k = n:-1:2
        # dvii(x,y) = dvmdii(x,y,NULL) -> floor(x/y)
        t = floor(d / (BigInt(k)^b))
        if (k % 2 == 0)
            t = -t
        end
        z[1] += t
        u = BigInt(k)^a
        for j = 1:N-1
            t /= u
            if t == 0
                # no point in continuing to add if t = 0
                break
            end
            z[j+1] += t
        end
        c = k * (2 * k - 1) * c
        # this is exact; there is no remainder
        # should probably check
        c = c / (2 * (n - k + 1) * (n + k - 1))
        d += c
    end
    # k = 1
    for j = 1:N
        z[j] += d
    end
    d += 1
    k = b - 1
    for j = 0:N-1
        z[j+1] = (z[j+1] * BigInt(2)^k) / (d * (BigInt(2)^k - 1))
        k += a
    end
    return z
end

# ported from PARI/GP
function pade(M::Vector{BigFloat})::Tuple{Vector{BigFloat},Vector{BigFloat}}
    n = size(M, 1) - 2
    v = qd(M, n)
    size_P = Int(floor(size(M, 1) / 2))
    P = zeros(BigFloat, size_P)
    Q = zeros(BigFloat, size_P)
    R = similar(P)
    Q[1] = 1
    for i = n-1:-1:1
        println("Q$(i) = $(Float64.(Q[1:min(n-1-i+3, size_P)]))")
        println("P$(i) = $(Float64.(P[1:min(n-1-i+2, size_P)]))")
        R[1] = 0
        for j = 1:size_P-1
            R[j+1] = Q[j] * v[i]
        end
        println("R$(i) = $(Float64.(R[1:min(n-1-i+4,size_P)]))")
        println("=====================================================================")
        for j = 1:size_P
            Q[j] += P[j]
            P[j] = R[j]
        end
    end
    P += Q
    return P, Q
end
