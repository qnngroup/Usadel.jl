using Revise
using Usadel
using Plots, LaTeXStrings
using LinearAlgebra, SparseArrays

pNewton = IterativeParameters(1e-6, 0, 30)
pGCR = IterativeParameters(1e-6, 0, 1000)
exact_newton = true
pJFNK = JFNKParameters(pNewton, pGCR, 1e-6, ~exact_newton)

function f_eliashberg(
    z_phi::Vector{Float64},
    t::Float64,
    omega_n::Vector{Float64},
    weight_n::Vector{Float64},
    lambda0::Float64,
)::Vector{Float64}
    N_offset = size(omega_n, 1)
    f = similar(z_phi)
    for (ne, omega_ne) in enumerate(omega_n)
        z_sum = 0
        phi_sum = 0
        for (me, omega_me) in enumerate(omega_n)
            lambda = lambda0 / (1 + lambda0 * (omega_ne - omega_me)^2)
            phi = z_phi[ne+N_offset]
            z = z_phi[ne]
            denominator = sqrt(z^2 * omega_me^2 + phi^2)
            z_sum += weight_n[me] * lambda * z * omega_me / denominator
            phi_sum += weight_n[me] * (lambda) * phi / denominator
        end
        f[ne] = z_phi[ne] - 1 - (2 * pi * t / omega_ne) * z_sum
        f[ne+N_offset] = z_phi[ne+N_offset] - 2 * pi * t * phi_sum
    end
    return f
end

t = 0.1
N_matsubara = 20
omega_n = pi * t .* (2 .* collect(1:N_matsubara) .- 1)
weight_n = ones(N_matsubara)

lambda0 = 1.0

z_phi_0 = 2 .* ones(2 * N_matsubara)

converged, gcr_iter, newton_err, solution = Usadel.newton(
    (u) -> f_eliashberg(u, t, omega_n, weight_n, lambda0),
    lu(sparse(I, 1, 1)),
    z_phi_0,
    pJFNK,
)

println(converged)
println(newton_err)
plot(solution)
