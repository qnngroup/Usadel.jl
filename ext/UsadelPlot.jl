module UsadelPlot

using UsadelBilayer
using Plots
using LaTeXStrings

function UsadelBilayer.plot_theta!(
    p::Plots.Plot,
    u::Array{Float64},
    t_plot::Int,
    q_plot::Int,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Nothing
    sol_theta_bot, sol_theta_top, sol_delta_bot, sol_delta_top =
        split_uhat!(u[:, t_plot, q_plot], pSolver, pBilayer)
    x_n =
        pSolver.use_spectral ? chebyshev_extrema(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    xlist = [(pBilayer.ls / 2) .* (x_n .- 1); (pBilayer.ln / 2) .* (x_n .+ 1)]
    for ie = 1:pSolver.N_energy
        label = ie < 7 ? L"\Theta(x,\omega_{%$(ie)})" : ""
        plot!(
            p,
            xlist,
            [sol_theta_bot[:, ie]; sol_theta_top[:, ie]] .% (2 * pi),
            markershape = :circle,
            markersize = 2,
            label = label,
            legend = :bottomleft,
            ylim = (-0.1, 0.1 + pi / 2),
        )
    end
    xlabel!(p, L"x/\xi_c")
    ylabel!(p, L"\Theta")
    nothing
end

function UsadelBilayer.plot_dos!(
    p::Plots.Plot,
    u::Array{ComplexF64},
    t_plot::Int,
    q_plot::Int,
    x_plot::Int,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Nothing
    theta_bot, theta_top = split_thetahat!(u[:, t_plot, 1], pSolver)
    if (x_plot > pSolver.N_grid)
        dos = real.(cos.(theta_top[x_plot-pSolver.N_grid, :]))
    else
        dos = real.(cos.(theta_bot[x_plot, :]))
    end
    plot!(p, pSolver.energies, dos, markershape = :circle, markersize = 2, legend = false)
    xlabel!(p, L"E/k_BT_{c0}")
    ylabel!(p, L"N(E)/N(0)")
    nothing
end

function UsadelBilayer.plot_dos!(
    p::Plots.Plot,
    u::Array{ComplexF64},
    t_plot::Int,
    q_plot::Int,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Nothing
    theta_bot, theta_top = split_thetahat!(u[:, t_plot, 1], pSolver)
    x_n =
        pSolver.use_spectral ? chebyshev_extrema(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    xlist = [(pBilayer.ls / 2) .* (x_n .- 1); (pBilayer.ln / 2) .* (x_n .+ 1)]
    heatmap!(p, xlist, pSolver.energies, real.(cos.([theta_bot; theta_top]))')
    xlabel!(p, L"x/\xi_c")
    ylabel!(p, L"E/k_BT_{c0}")
    title!(L"N_{\rm qp}(E)/N_{\rm qp}(0)")
    nothing
end

end
