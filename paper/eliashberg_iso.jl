using Revise
using Usadel
using Plots, LaTeXStrings
using LinearAlgebra, SparseArrays

pNewton = IterativeParameters(1e-9, 0, 30)
pGCR = IterativeParameters(1e-9, 0, 1000)
exact_newton = true
pJFNK = JFNKParameters(pNewton, pGCR, 1e-6, ~exact_newton)

function f_eliashberg(
    z_delta::Vector{Float64},
    t::Float64,
    omega_n::Vector{Float64},
    weight_n::Vector{Float64},
    lambda0::Float64,
)::Vector{Float64}
    N_offset = size(omega_n, 1)
    f = similar(z_delta)
    for (ne, omega_ne) in enumerate(omega_n)
        z_sum = 0
        delta_sum = 0
        for (me, omega_me) in enumerate(omega_n)
            lambda = lambda0 / (1 + lambda0 * (omega_ne - omega_me)^2)
            delta = z_delta[me+N_offset]
            z = z_delta[me]
            denominator = sqrt(omega_me^2 + delta^2)
            z_sum += weight_n[me] * lambda * omega_me / denominator
            delta_sum += weight_n[me] * (lambda) * delta / denominator
        end
        f[ne] = z_delta[ne] - 1 - (pi * t / omega_ne) * z_sum
        f[ne+N_offset] = z_delta[ne+N_offset] * z_delta[ne] - pi * t * delta_sum
    end
    return f
end

t = 0.01
N_matsubara = 100
indices, weights = collect(1:N_matsubara), ones(N_matsubara)
#N_matsubara = 20
#setprecision(1024)
#indices, weights = Usadel.monien_general(N_matsubara)
omega_n = pi * t .* (2 .* indices .- 1)
omega_n = [-reverse(omega_n); omega_n]
N_matsubara *= 2
weight_n = [reverse(weights); weights]

lambda0 = 1.0

omega_E = 5

z_delta_0 = ones(2 * N_matsubara)
for ne = 1:N_matsubara
    z_delta_0[ne] = lambda0 * (omega_E^2 / (omega_E^2 + omega_n[ne]^2) + 1)
    #z_delta_0[N_matsubara+ne] = ne < Int(floor(N_matsubara/2)) ? 1 : 0
end

converged, gcr_iter, newton_err, solution = Usadel.newton(
    (u) -> f_eliashberg(u, t, omega_n, weight_n, lambda0),
    lu(sparse(I, 1, 1)),
    z_delta_0,
    pJFNK,
)

println(converged)
println(newton_err)
plot(solution)
