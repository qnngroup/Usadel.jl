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
    sol_theta, sol_delta = split_uhat(u[:, t_plot, q_plot], pSolver, pBilayer, true)
    x_n =
        pSolver.use_spectral ? chebyshev_extrema(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    xlist = [(pBilayer.ls / 2) .* (x_n .- 1); (pBilayer.ln / 2) .* (x_n .+ 1)]
    for ie = 1:pSolver.N_energy
        label = ie < 7 ? L"\Theta(x,\omega_{%$(ie)})" : ""
        plot!(
            p,
            xlist,
            [sol_theta[:, ie, 1]; sol_theta[:, ie, 2]] .% (2 * pi),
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
    theta = split_thetahat(u[:, t_plot, q_plot], pSolver, true)
    if (x_plot > pSolver.N_grid)
        dos = real.(cos.(theta[x_plot-pSolver.N_grid, :, 2]))
    else
        dos = real.(cos.(theta[x_plot, :, 1]))
    end
    plot!(p, pSolver.energies, dos, markershape = :circle, markersize = 2, label = "")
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
    theta = split_thetahat(u[:, t_plot, 1], pSolver, true)
    x_n =
        pSolver.use_spectral ? chebyshev_extrema(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    xlist = [(pBilayer.ls / 2) .* (x_n .- 1); (pBilayer.ln / 2) .* (x_n .+ 1)]
    heatmap!(p, xlist, pSolver.energies, real.(cos.([theta[:, :, 1]; theta[:, :, 2]]))')
    xlabel!(p, L"x/\xi_c")
    ylabel!(p, L"E/k_BT_{c0}")
    title!(L"N_{\rm qp}(E)/N_{\rm qp}(0)")
    nothing
end

end
