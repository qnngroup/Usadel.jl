function plot_chebyshev_convergence()
    # stackup config
    pStackup = make_stackups()[4]
    # solver config
    N_grid = 256
    pJFNK = JFNKParameters(20, 100, rel_tol = 1e-9)
    p = plot()
    for (N_energy, colorscheme) in zip([20, 10, 4], [:OrRd, :GnBu, :BuPu, :RdPu])
        pSolver = SolverParameters(N_grid, N_energy, pJFNK, :ultraspherical, :monienfrac)
        # solve
        u, converged, _, _, _ =
            solve_usadel_matsubara([0.1], [0.0], 1, pSolver, pStackup, false)
        theta = u[Usadel.slice_theta(pSolver, pStackup)]
        N = Int(ceil(pSolver.N_energy * 1.2))
        colors = palette(cgrad(colorscheme), N, rev = true)[1:pSolver.N_energy]#(end-pSolver.N_energy):end]
        for ne = pSolver.N_energy:-1:1
            s_theta_energy = Usadel.slice_greens_func_energy(pSolver, pStackup, ne)
            s_theta_layer = s_theta_energy[Usadel.slice_greens_func_layer(pSolver, 2)]
            # just do first layer
            thetahat = theta[s_theta_layer]
            plot!(
                p,
                abs.(thetahat ./ thetahat[1]),
                color = ne,
                palette = colors,
                yaxis = :log,
            )
        end
    end
    xlabel!(p, L"k")
    ylabel!(p, L"\hat\Theta_k(\omega_n)/\hat\Theta_k(\omega_0)")
    plot!(p, legend = false, yticks = 10.0 .^ (-20:4:0), ylim = (1e-21, 1e1))
    return p
end
