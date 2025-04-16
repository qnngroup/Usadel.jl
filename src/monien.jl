# monien quadrature methods

"""
    function qd(moments::Vector{BigFloat})::Vector{BigFloat}

Computes continued fraction expansion of Pade approximant of moment-generating
function which produces the moments given by `moments`.
Uses quotient-difference algorithm. See equations (3)-(5) of
doi.org/10.1090/S0025-5718-1983-0701633-3
"""
function qd(moments::Vector{BigFloat})::Vector{BigFloat}
    n = size(moments, 1) - 2
    q = zeros(BigFloat, n + 1)
    e = zeros(BigFloat, n)
    c = zeros(BigFloat, n + 1)
    e[1] = -moments[1]
    for j = 1:n
        # q^j_1 <- c_(j+1)/c_j
        q[j] = moments[j+1] / moments[j]
    end
    for i = 1:Int(floor(n / 2))
        c[2*i-1] = -e[1]
        c[2*i] = -q[1]
        for j = 1:(n-2*i-1)
            # e^j_i = e^(j+1)_(i-1) + q^(j+1)_i - q^j_i
            e[j] = (e[j+1] + q[j+1]) - q[j]
        end
        for j = 1:(n-2*i-1)
            # q^j_(i+1) = q^(j+1)_i * e^(j+1)_i / e^j_i
            q[j] = (q[j+1] * e[j+1]) / e[j]
        end
    end
    if (n % 2) == 1
        c[n+1] = -q[1]
    end
    return c[1:n-1]
end

"""
    function veczeta(a::Int64, b::Int64, N::Int64)::Vector{BigFloat}

Computes zeta function up to ``N`` using `zeta!` from `MPFR_call.jl`
"""
function veczeta(a::Int64, b::Int64, N::Int64)::Vector{BigFloat}
    z = Vector{BigFloat}(undef, N)
    for i = 2:N+1
        n = BigFloat(i)
        z[i-1] = zeta!(n, n)
    end
    return z
end

"""
    function pade(moments::Vector{BigFloat})::Tuple{Vector{BigFloat},Vector{BigFloat}}

Computes polynomials ``P(z)`` and ``Q(z)`` of Pade rational approximation ``[M-1/M]`` of
a moment-generating function with moments given by `moments`. Calls [`qd`](@ref) to
first determine continued fraction expansion, then builds Pade approximant from that.
"""
function pade(moments::Vector{BigFloat})::Tuple{Polynomial{BigFloat},Polynomial{BigFloat}}
    # need 2*N terms in continued fraction
    continued_fraction = qd(moments)
    # work from the end of the continued fraction to the beginning
    reverse!(continued_fraction)
    size_P = Int(floor(size(moments, 1) / 2))
    P = zeros(BigFloat, size_P)
    Q = zeros(BigFloat, size_P)
    R = similar(P)
    Q[1] = 1
    for ci in continued_fraction
        # expand term q*x or e*x
        R[1] = 0
        for j = 1:size_P-1
            R[j+1] = Q[j] * ci
        end
        # expand term q*x or e*x
        for j = 1:size_P
            Q[j] += P[j]
            P[j] = R[j]
        end
    end
    P += Q
    return Polynomial(P), Polynomial(Q)
end

"""
    function monien_general(N::Int64)::Tuple{Vector{Float64}, Vector{Float64}}

Using Monien's method (2016: https://ems.press/doi/10.4171/owr/2015/32),
returns vectors ``x_k``, ``w_k`` (of length `N`),
the abscissae and weights that approximate the infinite series:

``\\sum_{n=1}^{\\infty}f(n) = \\sum_{k=1}^{N}w_kf(x_k) + \\epsilon_N``

for ``f(z) = \\frac{a_2}{z^2} + \\frac{a_3}{z^3} + \\frac{a_4}{z^4} + \\ldots``.

Computes abscissae by finding zeros of denominator ``Q(z)`` of Pade approximant of
continued fraction expansion of moment generating function for the scalar product

``\\sum_{k=1}^{\\infty}\\frac{1}{k^2}p_n(1/k)p_m(1/k)``

The weights are calculated as ``P(z)/Q'(z)`` at the abscissae.
Root-finding of denominator ``Q(z)`` is done with a Newton method.
"""
function monien_general(N::Int64)::Tuple{Vector{Float64},Vector{Float64}}
    # just a rough heuristic for the Newton termination condition on dz/z
    err_tol = max(N, 20)
    # set precision high enough
    prec = Int(round(log(2 * N) * err_tol * log(10) / log(2)))
    setprecision(prec)
    # need 3 extra moments to generate continued fraction expansion with
    # 2N terms, which can be used to generate [N - 1/N] Pade approximant
    P, Q = pade(veczeta(1, 2, 3 + 2 * N))
    Qp = derivative(Q)
    Qp0 = Qp
    # find roots with Newton method
    # first half of roots are close to 1, 2, ... N/2
    half_N = Int(floor(N / 2)) - 1
    max_iter = 20
    x_k = zeros(BigFloat, size(Q.coeffs, 1) - 1)
    # keep track of initial roots in Qr and divide them out of Q once
    # halfway point is reached
    Qr = Polynomial([big"1.0"])
    for k = 1:size(x_k, 1)
        # first roots close to 1 ... half_N
        # for additional roots, we've divided first half_N roots out
        # of polynomial, so just take previous root as an initial guess
        z = (k <= half_N || half_N < 1) ? BigFloat(k) : x_k[k-1]
        local dz
        for _ = 1:max_iter
            dz = Q(z) / Qp(z)
            z -= dz
            if abs(dz / z) < (big"10.0"^(-err_tol))
                break
            end
        end
        if abs(dz / z) > (big"10.0"^(-err_tol))
            println("ERROR: Monien convergence failure. increase precision")
        end
        x_k[k] = z
        Qr *= Polynomial([-z, 1])
        if k == half_N
            # when k == half_N, divide out all previous roots from polynomial
            Q = div(Q, Qr)
            Qp = derivative(Q)
        elseif k > half_N
            # for each additional root, divide it out of the polynomial
            Q = div(Q, Polynomial([-z, 1]))
            Qp = derivative(Q)
        end
    end
    # verify that the abscissae are valid
    for k = 2:size(x_k, 1)
        if (x_k[k-1] > x_k[k]) || (x_k[k] < 1)
            println("ERROR: invalid weight. try increase precision")
        end
    end
    w_k = -P.(x_k) ./ Qp0.(x_k)
    return x_k, w_k
end


"""
    function monien_even(N::Int64)::Tuple{Vector{Float64}, Vector{Float64}}

Returns vectors ``x_k``, ``w_k`` (of length `N`), the abscissae and weights
that approximate the infinite series:

``\\sum_{n=1}^{\\infty}f(n) = \\sum_{k=1}^{N}w_kf(x_k) + \\epsilon_N``

for ``f(z) = \\frac{a_2}{z^2} + \\frac{a_4}{z^4} + \\frac{a_6}{z^6} + \\ldots``.

Computes abscissae and weights using Gauss method with Jacobi matrix from Monien
(2009: https://arxiv.org/abs/math/0611057).
"""
function monien_even(N::Int64)::Tuple{Vector{Float64},Vector{Float64}}
    mu_0 = (pi^2) / 6

    # construct Jacobi matrix
    a_n = (2 * pi^2) ./ ((1:4:(4*N-3)) .* (5:4:(4*N+1)))
    a_n[1] = pi^2 / 15
    b_n = (pi^4) ./ ((3:4:(4*N-5)) .* ((5:4:(4*N-3)) .^ 2) .* (7:4:(4*N-1)))
    J = spdiagm(-1 => sqrt.(b_n), 0 => a_n, 1 => sqrt.(b_n))

    # not necessarily the fastest way, but it gets the job done
    lambda, v = eigen(Array(J))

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
    return x_k, w_k
end
