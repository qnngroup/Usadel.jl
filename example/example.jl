using Revise
using Usadel
using Plots
using LaTeXStrings

function solve_matsubara(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pBilayer::BilayerParameters,
    N_grid::Int,
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters}
    # solver options
    pNewton = IterativeParameters(1e-8, 0, 10)
    pGCR = IterativeParameters(1e-8, 0, 300)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-6, 1e-9, true)
    # simulation parameters
    N_energy = 4
    pSolver = SolverParameters(N_grid, N_energy, pJFNK, true, use_quadrature)
    u, _, gcr_iter, newton_err =
        solve_usadel_simultaneous(tlist, qlist, 20, pSolver, pBilayer, true)
    return u, pSolver
end

# solve BCS case
function solve_equilibrium_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters,BilayerParameters}
    # material setup
    layer = Material(6.5e28, 4.0e-6, 100e-9, 9.0)
    gamma = 0.1
    N_grid = 8
    pBilayer = BilayerParameters(layer, layer, gamma)
    u, pSolver = solve_matsubara(tlist, qlist, pBilayer, N_grid, use_quadrature)
    return u, pSolver, pBilayer
end

# solve SN case
function solve_sn_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters,BilayerParameters}
    # material setup
    s_layer = Material(6.5e28, 4.0e-6, 100e-9, 9.0)
    n_layer = Material(1.4e29, 8.0e-7, 10e-9, 0.0)
    gamma = 0.1
    N_grid = 32
    pBilayer = BilayerParameters(s_layer, n_layer, gamma)
    u, pSolver = solve_matsubara(tlist, qlist, pBilayer, N_grid, use_quadrature)
    return u, pSolver, pBilayer
end

function plot_theta(
    t::Float64,
    q::Float64,
    solver::Function,
    use_quadrature::Bool,
)::Plots.Plot
    N_q = 5
    qlist = collect(range(0, q, Int(N_q * q)))
    u, pSolver, pBilayer = solver([t], qlist, use_quadrature)
    p = plot()
    plot_theta!(p, u, 1, N_q, pSolver, pBilayer)
    return p
end

function plot_dos_vs_E(
    t::Float64,
    qlist::Vector{Float64},
    Elist::Vector{Float64},
    x_plot::Int,
    solver::Function,
    use_quadrature::Bool,
)::Plots.Plot
    u, pSolver, pBilayer = solver([t], qlist, use_quadrature)
    pSolverQE = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, gcr_iter, newton_err = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, pBilayer), :, :],
        [t],
        qlist,
        pSolverQE,
        pBilayer,
        true,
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

function plot_dos_vs_x_E(
    t::Float64,
    q::Float64,
    Elist::Vector{Float64},
    solver::Function,
    use_quadrature::Bool,
)::Plots.Plot
    N_q = 5
    qlist = collect(range(0, q, Int(round(N_q * q + 1))))
    u, pSolver, pBilayer = solver([t], qlist, use_quadrature)
    pSolverQE = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, gcr_iter, newton_err = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, pBilayer), :, :],
        [t],
        [q],
        pSolverQE,
        pBilayer,
        true,
    )
    p = plot()
    plot_dos!(p, theta, 1, 1, pSolverQE, pBilayer)
    plot!(legend = false)
    return p
end

function get_qend(qlist::Vector{Float64}, current::Vector{Float64})
    qend = length(qlist)
    while current[qend] < current[qend-1]
        qend -= 1
    end
    return qend
end

function plot_dos_vs_i_E(
    t::Float64,
    qlist::Vector{Float64},
    Elist::Vector{Float64},
    solver::Function,
    use_quadrature::Bool,
)::Plots.Plot
    u, pSolver, pBilayer = solver([t], qlist, use_quadrature)
    current = calculate_current(u, [t], qlist, pSolver, pBilayer)
    qend = get_qend(qlist, current[:, 1])
    pSolverQE = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, gcr_iter, newton_err = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, pBilayer), :, :],
        [t],
        qlist[1:qend],
        pSolverQE,
        pBilayer,
        true,
    )
    p = plot()
    plot_dos!(p, theta, 1, current[1:qend, 1], 1, pSolverQE, pBilayer)
    return p
end

function plot_iq(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    solver::Function,
    use_quadrature::Bool,
)::Plots.Plot
    u, pSolver, pBilayer = solver(tlist, qlist, use_quadrature)
    p = plot()
    plot_iq!(p, u, tlist, qlist, pSolver, pBilayer)
    return p
end
