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
    function partial_int_ChebyTn(x_alpha::Float64, N::Int)::Array{Float64}

Coefficients of integrals of first `N` Chebyshev polynomials
over the interval ``[x_{\\alpha},1]``.
"""
function partial_int_ChebyTn(x_alpha::Float64, N::Int)::Array{Float64}
    # integral of Chebyshev T polynomials over [x_alpha,1]
    n = 0:N-1
    theta = n .* acos(x_alpha)
    int =
        (1 .- x_alpha .* cos.(theta) .- n .* sqrt(1 - x_alpha^2) .* sin.(theta)) ./
        (1 .- n .^ 2)
    if N > 1
        int[2] = 0.5 - x_alpha^2 / 2
    end
    return int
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
                sum(Bn[1:n] ./ (n .- krange .+ 1) ./ factorial.(big.(n .- krange)))
        end
    end
    return Bn
end

"""
    function bell_terms(Jx_y::Function, K::BigInt, P::BigInt)::Array{BigFloat}

Calculates incomplete Bell polynomial for chain rule calculation of derivatives
of coordinate-transformed Chebyshev T polynomials (e.g. Chebyshev rational
functions).

`Jx_y` is the derivative of the coordinate transformation.
"""
function bell_terms(Jx_y::Function, K::BigInt, P::BigInt)::Array{BigFloat}
    # incomplete Bell polynomial for chain rule calculation of derivatives of
    # coordinate-transformed Chebyshev T polynomials
    B = zeros(BigFloat, K, P)
    B[1, 1] = 1
    for p = 1:P-1
        for k = 1:K-1
            for i = max(k - p, 0):-1:0
                B[k+1, p+1] += binomial(k - 1, i) * Jx_y(i + 1) * B[k-1-i+1, p-1+1]
            end
        end
    end
    return B
end

"""
    function gegenbauer_C(n_max::Int, m_families::Array{Int}, x::BigFloat)::Array{BigFloat}

Evaluates the Gegenbauer polynomial familes specified by `m_families` at `x` up to `n_max`.
"""
function gegenbauer_C(n_max::Int, m_families::Array{Int}, x::BigFloat)::Array{BigFloat}
    # don't really need big float, but might as well do full-precision since
    # it will get promoted in dyk_Tn
    C = zeros(BigFloat, n_max + 1, length(m_families))
    C[1, :] .= 1
    for (mi, m) in enumerate(m_families)
        C[2, mi] = 2 * m * x
        for n = 2:n_max
            C[n+1, mi] =
                2 * x * (n - 1 + m) / n * C[n, mi] - (n + 2 * (m - 1)) / n * C[n-1, mi]
        end
    end
    return C
end

"""
    function chebyshev_T(n_max::Int, x::BigFloat)::Array{BigFloat}

Evaluates Chebyshev T polynomials up to `n_max` at `x`.
"""
function chebyshev_T(n_max::Int, x::BigFloat)::Array{BigFloat}
    Tn = zeros(BigFloat, n_max + 1)
    Tn[1] = 1
    Tn[2] = x
    for n = 2:n_max
        Tn[n+1] = 2 * x * Tn[n] - Tn[n-1]
    end
    return Tn
end

"""
    function dyk_Tn(alpha::BigFloat, Jx_y::Function, N::BigInt, K::BigInt)::Array{BigFloat}

Evaluates up to `K`th y derivative of Chebyshev T polynomials (up to `N`) under
the coordinate transformation ``x(y)`` whose derivative is specified by `Jx_y`.
Evaluation is performed at ``x(y) = \\alpha``.
"""
function dyk_Tn(alpha::BigFloat, Jx_y::Function, N::BigInt, K::BigInt)::Array{BigFloat}
    # kth y derivative of Tn(x(y)) with the y-derivative of the
    # coordinate transformation x(y) determined by Jx_y
    derivatives = zeros(BigFloat, N, K)
    Bkp = bell_terms(Jx_y, K, K)
    Tn = chebyshev_T(Int(N - 1), alpha)
    Cnm = gegenbauer_C(Int(N - 1), collect(0:Int(K)-1), alpha)
    derivatives[:, 1] = Tn
    for n = 1:N-1
        for k = 1:K-1
            for p = 0:min(n, k) # derivatives of Tn(x) of order n or higher are zero
                dxp_Tn =
                    p == 0 ? Tn[n+1] : 2^(p - 1) * n * factorial(p - 1) * Cnm[n-p+1, p+1]
                derivatives[n+1, k+1] += dxp_Tn * Bkp[k+1, p+1]
            end
        end
    end
    return derivatives
end

"""
    function euler_maclaurin_derivatives(
        alpha::BigFloat,
        L::Float64,
        N::BigInt,
        K::BigInt,
    )::Array{Float64}

Evaluates derivative terms in Euler Maclaurin formula at ``x(y) = \\alpha`` using
the Chebyshev rational functions with parameter ``L``, considering up to `N` polynomials
and `K` derivatives.
"""
function euler_maclaurin_derivatives(
    alpha::BigFloat,
    L::Float64,
    N::BigInt,
    K::BigInt,
)::Array{Float64}
    # Matrix which evaluates nonzero derivatives up to order K of
    # Chebyshev T polynomials under the transformation x(y) = (y - L)/(y + L)
    # derivatives are evaluated at the endpoint y = L (x = 0)
    if N == 0
        return [0]
    end
    rational_jacobian = k -> k == 0 ? alpha : factorial(k) * (alpha - 1)^(k + 1) / (2 * L)^k
    derivatives = dyk_Tn(alpha, rational_jacobian, N, K)
    bernoulli = bernoulli_over_factorial(K)
    mat = derivatives .* bernoulli[2:end]'
    nonzero_bernoulli = [1; 2:2:K]
    return Float64.(mat[:, nonzero_bernoulli])
end

"""
    function discrete_measure_gauss_quadrature(N::Int64)::Tuple{Vector{Int64}, Vector{Int64}}

Determines the weights ``w_k`` and abscissae ``x_k`` that approximate the infinite series:

``\\sum_{n=1}^{\\infty}f(n) = \\sum_{k=1}^{N}w_kf(x_k) + \\epsilon_N``

for ``f(z)`` with asymptotic expansion in powers of ``z^{-2}``.
"""
function discrete_measure_gauss_quadrature(N::Int64)::Tuple{Vector{Float64},Vector{Float64}}

    mu_0 = (pi^2) / 6

    #if N == 1
    #    return [mu_0], [1.0]
    #end

    # construct Jacobi matrix
    a_n = (2 * pi^2) ./ ((1:4:(4*N-3)) .* (5:4:(4*N+1)))
    a_n[1] = pi^2 / 15
    b_n = (pi^4) ./ ((3:4:(4*N-5)) .* ((5:4:(4*N-3)) .^ 2) .* (7:4:(4*N-1)))
    J = spdiagm(-1 => sqrt.(b_n), 0 => a_n, 1 => sqrt.(b_n))

    display(J)

    # get eigenvalues and eigenvectors with ArnoldiMethod.jl
    decomp, history = partialschur(J, nev = N, tol = 1e-15, which = :LM)
    lambda, v = partialeigen(decomp)

    # normal Golub-Welsh:
    # x_k = lambda
    # w_k = mu_0 .* (v[1, :]) .^ 2
    #
    # however, because p_n(z) are orthogonal polynomials in z = 1/k^2,
    # x_k = 1/sqrt(lambda)
    # w_k are scaled as well by 1/lambda (1/sqrt(lambda)^2)

    x_k = 1 ./ sqrt.(lambda)
    w_k = (mu_0 ./ lambda) .* (v[1, :]) .^ 2
    return w_k, x_k
end

"""
    function multiply_poly(p::Vector{Float64}, q::Vector{Float64})::Vector{Float64}

Multiplies two polynomials represented by vectors of coefficients
"""
function multiply_poly(p::Vector{Float64}, q::Vector{Float64})::Vector{Float64}
    # multiply polynomials
    N = size(p, 1)
    M = size(q, 1)
    pq = zeros(N + M)
    for n = 1:N
        for m = 1:M
            pq[(n-1)+(m-1)+1] += p[n] * q[m]
        end
    end
    # trim excess zero terms
    max_nz = 1
    for nm = (N+M):-1:1
        if pq[nm] != 0
            max_nz = nm
            break
        end
    end
    #return pq[1:max_nz+1]
    return pq
end

"""
    function riemann_zeta(N_max::Int64)::Vector{Float64}

Computes a lookup table of ``\\zeta(n)`` evaluated at integer `n` up to `N_max`.
For even `n = 2m`, uses closed form:

``\\zeta(2m) = \\frac{|B_{2m}|(2\\pi)^{2m}}{2(2m)!}``

For odd `n = 2m + 1`, uses precomputed lookup table for small `n`.
Approximates series with a truncated sum of 1000 elements for `n > 9`.
"""
function riemann_zeta(N_max::Int64)::Vector{Float64}
    zeta = zeros(N_max + 1)
    B2n_2n! = bernoulli_over_factorial(2 * N_max)
    for n = 2:N_max
        if n % 2 == 0
            zeta[n+1] = abs(B2n_2n![n+1]) * (2 * pi)^n / 2
        else
            if n == 3
                zeta[n+1] = 1.2020569031595942854
            elseif n == 5
                zeta[n+1] = 1.0369277551433699263
            elseif n == 7
                zeta[n+1] = 1.0083492773819228268
            elseif n == 9
                zeta[n+1] = 1.0020083928260822144
            else
                zeta[n+1] = sum((1:1000) .^ (-1.0 * n))
            end
        end
    end
    return zeta
end

"""
    function scalar_product(p::Vector{Float64}, q::Vector{Float64}, w::Vector{Float64}, zeta::Vector{Float64})::Float64

Perform discrete scalar product between two polynomials `p` and `q` using weight polynomial `w`.
Takes argument `zeta` which should be constructed by calling [riemann_zeta](@ref)
"""
function scalar_product(
    p::Vector{Float64},
    q::Vector{Float64},
    w::Vector{Float64},
    zeta::Vector{Float64},
)::Float64
    pq = multiply_poly(multiply_poly(p, q), w)
    return zeta[1:size(pq, 1)]' * pq
end

function norm_p(p_n::Vector{Float64}, zeta::Vector{Float64})::Float64
    return scalar_product(p_n, p_n, [0.0; 0.0; 1.0], zeta)
end

function norm_xp(p_n::Vector{Float64}, zeta::Vector{Float64})::Float64
    #return scalar_product(p_n, p_n, [0.0; 0.0; 0.0; 1.0], zeta)
    return scalar_product(p_n, p_n, [0.0; 0.0; 0.0; 0.0; 1.0], zeta)
end

function p_n(
    p_n_1::Vector{Float64},
    p_n_2::Vector{Float64},
    zeta::Vector{Float64},
    n::Int,
)::Vector{Float64}
    #p_n = multiply_poly([0.0; 1.0], p_n_1)
    p_n = multiply_poly([0.0; 0.0; 1.0], p_n_1)
    a_n_1 = norm_xp(p_n_1, zeta) / norm_p(p_n_1, zeta)
    b_n_1 = norm_p(p_n_1, zeta) / norm_p(p_n_2, zeta)

    #if n > 0
    #    a_n_1 = (2 * pi^2) / ((4*n + 1) * (4*n + 5))
    #    b_n_1 = (pi^4) / ((4*(n - 1) + 3) * ((4*(n - 1) + 5) ^ 2) * (4*(n - 1) + 7))
    #else
    #    a_n_1 = pi^2 / 15
    #    b_n_1 = 0
    #end
    for i = 1:size(p_n_1, 1)
        if p_n_1[i] != 0
            p_n[i] -= a_n_1 * p_n_1[i]
        end
    end
    for i = 1:size(p_n_2, 1)
        if p_n_2[i] != 0
            p_n[i] -= b_n_1 * p_n_2[i]
        end
    end
    return p_n
end

function construct_Jacobi(N_max::Int64)
    zeta = riemann_zeta(N_max^2)
    p = Array{Vector{Float64}}(undef, N_max)
    p[1] = [1.0]
    a_n = zeros(N_max)
    b_n = zeros(N_max - 1)
    for n = 1:N_max
        if n > 2
            p[n] = p_n(p[n-1], p[n-2], zeta, n - 1)
        elseif n == 2
            p[n] = p_n(p[n-1], [0.0], zeta, n - 1)
        end
        #p[n] ./= sqrt(norm_p(p[n], zeta))
        a_n[n] = norm_xp(p[n], zeta) / norm_p(p[n], zeta)
        if n > 1
            b_n[n-1] = norm_p(p[n], zeta) / norm_p(p[n-1], zeta)
        end
        #if n > 1
        #    b_n[n-1] = (pi^4) / ((4*(n - 2) + 3) * ((4*(n - 2) + 5) ^ 2) * (4*(n - 2) + 7))
        #    a_n[n] = (2 * pi^2) / ((4*(n - 1) + 1) * (4*(n - 1) + 5))
        #else
        #    a_n[n] = pi^2 / 15
        #end
    end
    display(p)
    J = spdiagm(-1 => sqrt.(b_n), 0 => a_n, 1 => sqrt.(b_n))
    display(J)
    mu_0 = norm_p(p[1], zeta)
    return J, mu_0
end

function custom_gauss(N_max::Int64)
    J, mu_0 = construct_Jacobi(N_max)

    decomp, history = partialschur(J, nev = N_max, tol = 1e-15, which = :LM)
    lambda, v = partialeigen(decomp)

    # normal Golub-Welsh:
    # x_k = lambda
    # w_k = mu_0 .* (v[1, :]) .^ 2
    #
    # however, because p_n(z) are orthogonal polynomials in z = 1/k^2,
    # x_k = 1/sqrt(lambda)
    # w_k are scaled as well by 1/lambda (1/sqrt(lambda)^2)

    x_k = 1 ./ sqrt.(lambda)
    w_k = (mu_0 ./ lambda) .* (v[1, :]) .^ 2
    return w_k, x_k
end
