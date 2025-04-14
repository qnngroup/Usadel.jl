# monien quadrature methods
# ported from PARI/GP. Root-finding method is slightly modified

"""
    function qd(M::Vector{BigFloat}, n::Int64)::Vector{BigFloat}

Computes continued fraction expansion using quotient-difference
algorithm. Ported from PARI/GP.
"""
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

"""
    function veczeta(a::Int64, b::Int64, N::Int64)::Vector{BigFloat}

Computes zeta function up to ``N`` Ported from PARI/GP. See also
https://arxiv.org/pdf/1309.2877
"""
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

"""
    function pade(M::Vector{BigFloat})::Tuple{Vector{BigFloat},Vector{BigFloat}}

Computes polynomials P and Q of Pade rational approximation P/Q of a
moment-generating function with moments given by M. Ported from PARI/GP
"""
function pade(M::Vector{BigFloat})::Tuple{Polynomial{BigFloat},Polynomial{BigFloat}}
    n = size(M, 1) - 2
    v = qd(M, n)
    size_P = Int(floor(size(M, 1) / 2))
    P = zeros(BigFloat, size_P)
    Q = zeros(BigFloat, size_P)
    R = similar(P)
    Q[1] = 1
    for i = n-1:-1:1
        R[1] = 0
        for j = 1:size_P-1
            R[j+1] = Q[j] * v[i]
        end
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

Computes abscissae by finding zeros of denominator Q(z) of Pade approximant of
continued fraction expansion of moment generating function for the scalar product

``\\sum_{k=1}^{\\infty}\\frac{1}{k^2}p_n(1/k)p_m(1/k)``

Mostly uses functions ported from PARI/GP, however root-finding step is modified
to be quasi-linear time, using Newton method for all roots instead of just the
first m = deg(Q)/2 - 1 roots.
"""
function monien_general(N::Int64)::Tuple{Vector{Float64},Vector{Float64}}
    # just a rough heuristic for the Newton termination condition on dz/z
    err_tol = max(N, 20)
    prec = Int(round(log(2 * N) * err_tol * log(10) / log(2)))
    setprecision(prec)
    # what is the right size for the moments M ???
    P, Q = pade(veczeta(1, 2, 3 + 2 * N))
    Qp = derivative(Q)
    Qp0 = Qp
    x_k = zeros(BigFloat, size(Q.coeffs, 1) - 1)
    # find roots with exact Newton method
    # first m roots are close to 1, 2, ... m
    m = Int(floor(size(Q.coeffs, 1) / 2)) - 1
    max_iter = 20
    # keep track of initial m roots and divide them out of Q
    Qr = Polynomial([big"1.0"])
    for j = 1:size(x_k, 1)
        # first roots close to 1 ... m
        # for additional roots, we've divided first m roots out
        # of polynomial, so just take previous root as an initial guess
        z = (j <= m || m < 1) ? BigFloat(j) : x_k[j-1]
        local dz
        for k = 1:max_iter
            dz = Q(z) / Qp(z)
            z -= dz
            if abs(dz / z) < (big"10.0"^(-err_tol))
                break
            end
        end
        if abs(dz / z) > (big"10.0"^(-err_tol))
            println("ERROR: Monien convergence failure. increase precision")
        end
        x_k[j] = z
        Qr *= Polynomial([-z, 1])
        if j == m
            # when j == m, divide out all previous roots from polynomial
            Q = div(Q, Qr)
            Qp = derivative(Q)
        elseif j > m
            # for each additional root, divide it out of the polynomial
            Q = div(Q, Polynomial([-z, 1]))
            Qp = derivative(Q)
        end
    end
    # verify that the abscissae are valid
    for j = 2:size(x_k, 1)
        if (x_k[j-1] > x_k[j]) || (x_k[j] < 1)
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
