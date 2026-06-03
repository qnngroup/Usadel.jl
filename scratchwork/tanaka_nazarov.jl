using Revise
using Usadel
using QuadGK
using FastGaussQuadrature, LinearAlgebra
using Plots
using LaTeXStrings
using FFTW

function iavg_integrand(phi, beta, r, Z)
    if (abs(cos(phi)) < 1e-15)
        return 0
    end
    t1 = r * cos(phi)
    t2 = sqrt(1 - r^2 * sin(phi)^2)
    T = 4 * t1 * t2/(4*r*Z^2 + (t1 + t2)^2)
    return cos(phi) * T/(4 + T * (beta - 2))
end

function iavg_trapezoidal(beta, r, Z, N)
    # numerically integrate from [0, pi]
    phi_vec = (1:(N)) .* (pi / N) .- pi/2
    f = phi -> iavg_integrand(phi, beta, r, Z)
    f_vec = f.(phi_vec)
    return pi/N * sum(f_vec)
end

function iavg_clenshaw(beta, r, Z, N)
    x, w = Usadel.clenshaw_curtis(N, :interior)
    return iavg_quad_fast(beta, r, Z, x, w)
end

function iavg_kronrod(beta, r, Z, N)
    x, w, _ = kronrod(max(div(N, 2), 1), -1, 1)
    return iavg_quad_fast(beta, r, Z, x, w)
end

function iavg_gauss(beta, r, Z, N)
    x, w = gausslegendre(N)
    return iavg_quad_fast(beta, r, Z, x, w)
end

function iavg_quad_fast(beta, r, Z, x, w)
    # numerically integrate from [0, pi/2] and double result
    s = 0
    for (xi, wi) in zip(x, w)
        s += 2 * (pi / 4) * wi * iavg_integrand((xi + 1) * (pi/4), beta, r, Z)
    end
    return s
end

function iavg_gauss_half(beta, r, Z, N)
    x, w = gausslegendre(2*N+1)
    x_half = x[(N+1):end]
    w_half = w[(N+1):end]
    w_half[1] /= 2
    s = 0
    for (xi, wi) in zip(x_half, w_half)
        s += 2 * (pi / 2) * wi * iavg_integrand(xi * (pi/2), beta, r, Z)
    end
    return s
end

function iavg_quadgk(beta, r, Z)
    return quadgk(phi -> iavg_integrand(phi, beta, r, Z), -pi/2, pi/2, rtol = 1e-15)
end
