# monien quadrature methods

"""
    function pade(moments::Vector{BigFloat})::Tuple{Vector{BigFloat},Vector{BigFloat}}

Computes polynomials ``P(z)`` and ``Q(z)`` of Pade rational approximation ``[M-1/M]`` of
a moment-generating function with moments given by `moments`. First computes
continued fraction expansion with quotient-difference algorithm, then builds Pade rational
approximation by evaluating the truncated fraction expansion. See equations (3)-(5)
of [McCabe 1983](https://doi.org/10.1090/S0025-5718-1983-0701633-3) for details on
quotient-difference algorithm.
"""
function pade(moments::Vector{BigFloat})::Tuple{Polynomial{BigFloat},Polynomial{BigFloat}}
    # first apply q-d algorithm to get continued fraction
    n = size(moments, 1) - 2
    q = zeros(BigFloat, n + 1)
    e = zeros(BigFloat, n)
    c = zeros(BigFloat, n + 1)
    # initialize first column of q-d array
    for j = 1:n
        # q^j_1 <- c_(j+1)/c_j
        q[j] = moments[j+1] / moments[j]
    end
    for i = 1:Int(floor(n/2))
        # save diagonal of q-d array into continued fraction c
        # this is just the top element of each column for the
        # current loop iteration with vectors q^j_i and e^j_(i-1)
        # q column: q^0_i
        c[2*i] = -q[1]
        # e column: e^0_(i-1)
        c[2*i-1] = i == 1 ? moments[1] : -e[1]
        # update columns of q-d array using recurrence relations
        for j = 1:(n-2*i-1)
            # e^j_i = e^(j+1)_(i-1) + q^(j+1)_i - q^j_i
            e[j] = (e[j+1] + q[j+1]) - q[j]
        end
        for j = 1:(n-2*i-1)
            # q^j_(i+1) = q^(j+1)_i * e^(j+1)_i / e^j_i
            q[j] = (q[j+1] * e[j+1]) / e[j]
        end
    end
    # reverse the continued fraction
    c = c[(n-1):-1:1]
    # construct rational function P/Q from continued fraction c
    P = Polynomial(BigFloat(0))
    Q = Polynomial(BigFloat(1))
    x = Polynomial([0, 1])
    # start from the most-nested term in the continued fraction and build upwards
    for ci in c
        # terms in ci are alternating -q and -e
        # create new rational approximation of x*ci/(1 + P/Q) by multiplying through
        # by Q/Q to get Q*x*ci/(Q + P). 
        # New denominator (Q) <- Q + P and new numerator (P) <- Q*x*ci.
        Q, P = Q + P, Q * x * ci
    end
    P += Q
    return P, Q
end

"""
    function monien_general(N::Int64, a::Float64, b::Float64)::Tuple{Vector{Float64},Vector{Float64}}

Using [Monien 2016](https://ems.press/doi/10.4171/owr/2015/32),
returns vectors ``x_k``, ``w_k`` (of length `N`),
the abscissae and weights that approximate the infinite series:

``\\sum_{n=1}^{\\infty}f(n) = \\sum_{k=1}^{N}w_kf(x_k) + \\epsilon_N``

for ``f(z) = \\sum_{m=0}\\frac{a_m}{z^{b*m+a}}``

Computes abscissae by finding zeros of denominator ``Q(z)`` of Pade approximant of
continued fraction expansion of moment generating function for the scalar product

``\\sum_{k=1}^{\\infty}\\frac{1}{k^a}p_n(1/k^b)p_m(1/k^b)``

The weights are calculated as ``P(z)/Q'(z)`` at the abscissae.
Root-finding of denominator ``Q(z)`` is done with `GenericLinearAlgebra`+`Polynomials`.
Use `b=1`, `a=2` for Monien 2016, `b=2`, `a=2` for
[Monien 2009](https://arxiv.org/abs/math/0611057).
"""
function monien_general(
    N::Int64,
    a::Float64,
    b::Float64,
)::Tuple{Vector{Float64},Vector{Float64}}
    # just a rough heuristic, seems to work okay
    prec = Int(round(log(2 * N) * max(N, 20) * log(10) / log(2)))
    prec = max(128, 2 * prec)
    setprecision(prec)
    # need 3 extra moments to generate continued fraction expansion with
    # 2N terms, which can be used to generate [N - 1/N] Pade approximant
    # this is by far the slowest part, a faster implementation of zeta
    # would be nice
    N_moments = 3 + 2 * N
    moments = Vector{BigFloat}(undef, N_moments)
    for i = 1:N_moments
        n = BigFloat(b) * BigFloat(i - 1) + BigFloat(a)
        moments[i] = zeta(n)
    end
    P, Q = pade(moments)
    Qp = derivative(Q)
    Qp0 = Qp
    # use GenericLinearAlgebra and Polynomials to get the real roots
    x_k = real.(roots(Q))
    # verify that there are enough abscissae and that they are increasing
    if size(x_k, 1) != N
        error("didn't find enough real roots; try increasing precision")
    end
    for k = 2:size(x_k, 1)
        if (x_k[k-1] > x_k[k]) || (x_k[k] < 1)
            error("invalid roots. check moments and/or try increasing precision")
        end
    end
    w_k = -P.(x_k) ./ Qp0.(x_k)
    # rescale abscissae/weights based on 1/n^(bk+a) -> z mapping used to generate moments
    return x_k .^ (1 / b), w_k .* x_k .^ (a / b - 2)
end
