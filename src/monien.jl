# Usadel.jl
# Copyright (C) 2025  Reed Foster
#
# The following is a derivative work of the code PARI/GP from the PARI Group
# (https://pari.math.u-bordeaux.fr), which is licensed GPLv2. This code is
# licensed under the GNU Public License v3.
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
#
# monien quadrature methods

"""
    function zeta_fast(s::Float64, h::Float64, N::Int, p::Int)::Vector{BigFloat}

Computes vector of ``\\zeta(s + h\\cdot j)`` for ``j = 0\\dots N-1`` with accuracy of
~``p`` bits.  See algorithm 4.7.1 of Fredrik Johansson's PhD Thesis
["Fast and rigorous computation of special functions to high precision"]
(https://research.jku.at/en/publications/fast-and-rigorous-computation-of-special-functions-to-high-precis/),
PhD Thesis, Johannes Kepler Univeritat Linz (2014) [alt link](https://fredrikj.net/thesis/thesis.pdf).

Here we violate the assumption that `h` is a natural number, but
it seems to work okay. The correct approach would be to implement
Euler Maclaurin as discussed in section 4.8 of Johansson's thesis.
"""
function zeta_fast(s::Float64, h::Float64, N::Int, p::Int)::Vector{BigFloat}
    n = BigInt(ceil(2 + p * log(2) / log(3 + sqrt(8)))) # approx p bits of accuracy
    # c, d, z_i, t are all integers
    c = 2^(2 * n - 1)
    d = BigInt(c)
    z = zeros(BigInt, N)
    for k = n:-1:1
        # approximate division
        t = (-1)^(k + 1) * BigInt(floor(d / BigInt(k)^s))
        z[1] += t
        u = BigInt(k)^h
        for j = 2:N
            t = BigInt(floor(t / u))
            if t == 0
                break
            end
            z[j] += t
        end
        # exact integer division
        c = c * k * (2 * k - 1)
        c = c / (2 * (n - k + 1) * (n + k - 1))
        d += c
    end
    # approximate division
    w = zeros(BigFloat, N)
    for j = 1:N
        w[j] = z[j] / (d * (1 - 2^(1 - (BigFloat(s) + BigFloat(h) * (BigFloat(j) - 1)))))
    end
    return w
end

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
Root-finding of denominator ``Q(z)`` is done with a Newton method.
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
    moments = zeta_fast(a, b, N_moments, prec)
    P, Q = pade(moments)
    Qp = derivative(Q)
    Qp0 = Qp
    # use Newton method to get roots
    x_k = zeros(BigFloat, size(Q.coeffs, 1) - 1)
    # newton gets ~2 digits / 6 bits per iteration. bits / 6
    # should give more than enough iterations to converge
    max_iter = 20 + Int(round(prec / 6))
    for j = 1:size(x_k, 1)
        z = (j == 1) ? BigFloat(1) : x_k[j-1]
        local dz
        for k = 1:max_iter
            dz = Q(z) / Qp(z)
            z -= dz
            if abs(dz / z) < BigFloat(2)^(-prec * 0.95 + 20)
                break
            end
        end
        if abs(dz / z) > BigFloat(2)^(-prec * 0.95 + 20)
            println("z = $(z)")
            println("dz = $(dz)")
            println("ERROR: Monien convergence failure. increase precision")
        end
        x_k[j] = z
        Q = div(Q, Polynomial([-z, 1]))
        Qp = derivative(Q)
    end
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
