using Usadel
using Plots
using LaTeXStrings

function solve_matsubara(
    t::Float64,
    q::Vector{Float64},
    pBilayer::BilayerParameters,
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters}
    # solver options
    pNewton = IterativeParameters(1e-8, 0, 10)
    pGCR = IterativeParameters(1e-8, 0, 300)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-6, 1e-9, true)
    # simulation parameters
    N_grid = 32
    N_energy = 32
    pSolver = SolverParameters(N_grid, N_energy, pJFNK, true, use_quadrature)
    u, _, gcr_iter, newton_err =
        solve_usadel_simultaneous([t], q, 20, pSolver, pBilayer, false)
    return u, pSolver
end

# solve BCS case
function solve_equilibrium_theta(
    t::Float64,
    q::Vector{Float64},
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters,BilayerParameters}
    # material setup
    layer = Material(6.5e28, 4.0e-6, 20e-9, 9.0)
    gamma = 0.0
    pBilayer = BilayerParameters(layer, layer, gamma)
    u, pSolver = solve_matsubara(t, q, pBilayer, use_quadrature)
    return u, pSolver, pBilayer
end

# solve SN case
function solve_sn_theta(
    t::Float64,
    q::Vector{Float64},
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters,BilayerParameters}
    # material setup
    s_layer = Material(6.5e28, 4.0e-6, 20e-9, 9.0)
    n_layer = Material(1.4e29, 8.0e-7, 10e-9, 0.0)
    gamma = 0.1
    pBilayer = BilayerParameters(s_layer, n_layer, gamma)
    u, pSolver = solve_matsubara(t, q, pBilayer, use_quadrature)
    return u, pSolver, pBilayer
end

function plot_theta(
    t::Float64,
    q::Vector{Float64},
    q_plot::Int,
    solver::Function,
    use_quadrature::Bool,
)::Plots.Plot
    u, pSolver, pBilayer = solver(t, q, use_quadrature)
    display(pSolver.energies)
    display(pSolver.matsubara_weights)
    p = plot()
    plot_theta!(p, u, 1, q_plot, pSolver, pBilayer)
    return p
end

function plot_dos(
    t::Float64,
    q::Vector{Float64},
    Elist::Vector{Float64},
    x_plot::Int,
    solver::Function,
    use_quadrature::Bool,
)::Plots.Plot
    u, pSolver, pBilayer = solver(t, q, use_quadrature)
    pSolverQE = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, gcr_iter, newton_err = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, pBilayer), :, :],
        [t],
        q,
        pSolverQE,
        pBilayer,
        false,
    )
    p = plot()
    for (qi, q) in enumerate(q)
        plot_dos!(p, theta, 1, qi, x_plot, pSolverQE, pBilayer)
    end
    cur_ylim = ylims(p)
    cur_ylim = (-0.1, cur_ylim[2])
    cur_xlim = xlims(p)
    for (qi, q) in enumerate(q)
        plot!(
            p,
            -20 .+ zeros(2),
            ylims = cur_ylim,
            xlims = cur_xlim,
            color = qi,
            markershape = :circle,
            markersize = 2,
            label = L"q = %$(round(q, sigdigits=2))",
            legend = true,
        )
    end
    return p
end

function plot_dos(
    t::Float64,
    q::Float64,
    Elist::Vector{Float64},
    solver::Function,
    use_quadrature::Bool,
)::Plots.Plot
    u, pSolver, pBilayer = solver(t, [q], use_quadrature)
    pSolverQE = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, gcr_iter, newton_err = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, pBilayer), :, :],
        [t],
        [q],
        pSolverQE,
        pBilayer,
        false,
    )
    p = plot()
    plot_dos!(p, theta, 1, 1, pSolverQE, pBilayer)
    plot!(legend = false)
    return p
end
