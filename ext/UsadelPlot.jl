module UsadelPlot

using UsadelBilayer
using Plots
using LaTeXStrings

function UsadelBilayer.plot_theta!(
    p::Plots.Plot,
    u::Array{Float64,3},
    q_plot::Int,
    t_plot::Int,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Nothing
    sol_theta_bot, sol_theta_top, sol_delta_bot, sol_delta_top =
        split_uhat!(u[:, t_plot, q_plot], pSolver, pBilayer)
    x_n =
        pSolver.use_spectral ? chebyshev_extrema(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    for ie = 1:pSolver.N_energy
        label = ie < 7 ? L"\Theta(x,\omega_{%$(ie)})" : ""
        plot!(
            p,
            [(x_n .- 1) .* (pBilayer.ls / 2); (x_n .+ 1) .* (pBilayer.ln / 2)],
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

end
