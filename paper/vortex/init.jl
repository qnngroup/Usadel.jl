function generate_uinit_vortex(t::Float64, pSolver::SolverParameters)::Vector{Float64}
    uinit = zeros(size_u(pSolver))
    s_delta = slice_delta(pSolver)
    s_theta = slice_theta(pSolver)
    theta_temp = zeros(pSolver.N_grid)
    theta_approx(delta, omega) = asin(delta / sqrt(delta^2 + omega^2))
    r = chebyshev_rational_nodes(pSolver.N_grid)
    ## Use BCS temperature fit for gap at r = infinity,
    ## then fit to tanh for the spatial dependence
    uinit[s_delta] = 1.764 * tanh(1.74 * sqrt(1/t - 1)) * tanh.(r ./ 1.6)
    ## Initialize theta
    for ne = 1:(pSolver.N_energy)
        omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
        s_theta_energy = s_theta[slice_theta_energy(pSolver, ne)]
        theta_inf = theta_approx(uinit[s_delta[end]], omega_n)
        for nx = 1:(pSolver.N_grid)
            theta_temp[nx] = theta_inf * tanh(r[nx]/1.6)
        end
        chebyshev_coeffs!(theta_temp, pSolver.dct_g2c)
        uinit[s_theta_energy] = theta_temp
    end
    return uinit
end;
