using Usadel
using QuadGK
using Plots
using FFTW

function iavg_integrand(phi, beta, r, Z)
    t1 = r * cos(phi)
    t2 = sqrt(1 - r^2 * sin(phi)^2)
    T = 4 * t1 * t2/(4*r*Z^2 + (t1 + t2)^2)
    return cos(phi) * T/(4 + T * (beta - 2))
end

function iavg_trapezoidal(beta, r, Z, N)
    # numerically integrate from [0, pi/2], and double
    phi_vec = (0:(N-1)) .* (pi / (2 * N))
    f = phi -> iavg_integrand(phi, beta, r, Z)
    f_vec = f.(phi_vec)
    f_vec[1, end] /= 2
    return pi/N * sum(f_vec)
end

function iavg_clenshaw(beta, r, Z, N)
    x, w = Usadel.clenshaw_curtis(N, :interior)
    return iavg_clenshaw_fast(beta, r, Z, x, w)
end

function iavg_clenshaw_fast(beta, r, Z, x, w)
    # numerically integrate from [0, pi/2] and double result
    s = 0
    for (xi, wi) in zip(x, w)
        s += 2 * (pi / 4) * wi * iavg_integrand((xi + 1) * (pi/4), beta, r, Z)
    end
    return s
end

function iavg_quadgk(beta, r, Z)
    return quadgk(phi -> iavg_integrand(phi, beta, r, Z), -pi/2, pi/2, rtol = 1e-15)
end
