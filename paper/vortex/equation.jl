function f_usadel_vortex(
    uhat::Vector{Float64},
    t::Float64,
    h::Float64,
    pSolver::SolverParameters,
)::Vector{Float64}
    f = zeros(size(uhat))
    s_delta = slice_delta(pSolver)
    s_theta = slice_theta(pSolver)
    temp_theta = Vector{Float64}(undef, pSolver.N_grid)
    temp = Vector{Float64}(undef, pSolver.N_grid)
    r = chebyshev_rational_nodes(pSolver.N_grid)
    ## First, apply diffusion equation and boundary conditions
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_theta_energy(pSolver, ne)]
        ## Nonlinear terms
        temp_theta = uhat[s_theta_energy]
        chebyshev_values!(temp_theta, pSolver.dct_c2g)
        for nx = 1:(pSolver.N_grid)
            qr = 1/r[nx] - r[nx] * h
            temp[nx] = uhat[s_delta[nx]] * cos(temp_theta[nx])
            temp[nx] -= (omega_n + qr^2 * cos(temp_theta[nx])) * sin(temp_theta[nx])
        end
        chebyshev_coeffs!(temp, pSolver.dct_g2c)
        f[s_theta_energy] = pSolver.S1S0 * temp
        ## 1/r * partial_r term
        temp = (pSolver.D1rc) * uhat[s_theta_energy]
        temp = pSolver.luS0 \ temp
        Usadel.chebyshev_values!(temp, pSolver.dct_c2g)
        for nx = 1:(pSolver.N_grid)
            temp[nx] = temp[nx]/r[nx]
        end
        chebyshev_coeffs!(temp, pSolver.dct_g2c)
        f[s_theta_energy] += pSolver.S1S0 * temp
        ## partial^2_r term
        f[s_theta_energy] += (pSolver.D2rc) * uhat[s_theta_energy]
        ## Dirichlet boundary condition
        f[s_theta_energy[end]] = pSolver.dirichlet[1]' * uhat[s_theta_energy]
        ## Improve conditioning
        f[s_theta_energy] .*= omega_n
    end
    ## Now apply self-consistency equation
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_theta_energy(pSolver, ne)]
        temp_theta = uhat[s_theta_energy]
        chebyshev_values!(temp_theta, pSolver.dct_c2g)
        for nx = 1:(pSolver.N_grid)
            f[s_delta[nx]] +=
                pSolver.matsubara_weights[ne] *
                (uhat[s_delta[nx]] / omega_n - sin(temp_theta[nx]))
        end
    end
    for nx = 1:(pSolver.N_grid)
        f[s_delta[nx]] *= 2 * pi * t
        f[s_delta[nx]] += uhat[s_delta[nx]] * log(t)
    end
    return f
end;
