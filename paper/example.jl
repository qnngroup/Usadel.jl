using Revise
using Usadel
using Plots
using LaTeXStrings
using JLD2
using LinearAlgebra


function color_energies(gradient::Symbol, pSolver::SolverParameters)
    return palette(cgrad(gradient), Int(ceil(pSolver.N_energy * 1.3)), rev = true)[Int(
        ceil(pSolver.N_energy * 1.3),
    )-pSolver.N_energy:end]
end

function color_coordinates(gradient::Symbol, pSolver::SolverParameters)
    return palette(cgrad(gradient), Int(ceil(pSolver.N_grid * 1.3)), rev = true)[Int(
        ceil(pSolver.N_grid * 1.3),
    )-pSolver.N_grid:end]
end

function solve_matsubara(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pStackup::StackupParameters,
    N_grid::Int,
    use_spectral::Bool,
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters}
    # solver options
    pNewton = IterativeParameters(1e-9, 0, 15)
    pGCR = IterativeParameters(1e-9, 0, 300)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-9, true)
    # simulation parameters
    setprecision(4096)
    #N_energy = use_quadrature ? 16 : 64
    N_energy = 20
    pSolver = SolverParameters(N_grid, N_energy, pJFNK, use_spectral, use_quadrature)
    u, _, gcr_iter, newton_err =
        solve_usadel_matsubara(tlist, qlist, 20, pSolver, pStackup, true)
    return u, pSolver
end

# solve BCS case
function solve_equilibrium_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    use_spectral::Bool,
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters,StackupParameters}
    # material setup
    layer = Material(6.5e28, 4.0e-6, 7e-9, 9.0)
    N_grid = 64
    pStackup = StackupParameters([layer], [0.0])
    u, pSolver =
        solve_matsubara(tlist, qlist, pStackup, N_grid, use_spectral, use_quadrature)
    return u, pSolver, pStackup
end

# solve SN case
function solve_sn_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    use_spectral::Bool,
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters,StackupParameters}
    # material setup
    #s_layer = Material(6.5e28, 4.0e-6, 40e-9, 9.0)
    #n_layer = Material(1.4e29, 8.0e-7, 10e-9, 0.0)
    s_layer = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    #n_layer = Material(6.5e28, 4.0e-6, 30e-9, 9.0*(1-10.0^(-0.00001)))
    n_layer = Material(6.5e28, 4.0e-6, 30e-9, 0.0)
    #gamma = 0.1
    gamma = 0.1
    N_grid = 128
    pStackup = StackupParameters([s_layer, n_layer], [gamma])
    u, pSolver =
        solve_matsubara(tlist, qlist, pStackup, N_grid, use_spectral, use_quadrature)
    println(cond(Array(pSolver.S1S0), 2))
    return u, pSolver, pStackup
end

# solve SNS case
function solve_sns_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    use_spectral::Bool,
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters,StackupParameters}
    # material setup
    s1_layer = Material(6.5e28, 4.0e-6, 100e-9, 9.0)
    n_layer = Material(5.4e29, 2.0e-6, 10e-9, 0.0)
    #s2_layer = Material(2.5e28, 8.0e-6, 100e-9, 7.0)
    s2_layer = Material(6.5e28, 4.0e-6, 100e-9, 9.0 / 1.76)
    gamma = [10.0, 1.0]
    pStackup = StackupParameters([s1_layer, n_layer, s2_layer], gamma)
    N_grid = 32
    u, pSolver =
        solve_matsubara(tlist, qlist, pStackup, N_grid, use_spectral, use_quadrature)
    return u, pSolver, pStackup
end

# solve SNSNSSNS case
function solve_heterojunction_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    use_spectral::Bool,
    use_quadrature::Bool,
)::Tuple{Array{Float64},SolverParameters,StackupParameters}
    # material setup
    s1 = Material(6.5e28, 4.0e-6, 20e-9, 5.0)
    s2 = Material(2.5e28, 8.0e-6, 10e-9, 2.0)
    s3 = Material(2.5e28, 8.0e-6, 20e-9, 1.0)
    n1 = Material(1.4e30, 1.0e-8, 5e-9, 0.0)
    n2 = Material(1.4e29, 2.0e-6, 10e-9, 0.0)
    gamma = [0.2, 0.1, 0.0, 0.1, 0.2, 0.8, 0.0, 0.1, 0.3, 0.1, 0.1, 0.0, 0.4, 0.3]
    layers = [s1, n1, s1, s2, n2, n1, s3, s1, n2, s3, n1, s2, s1, s1, s3]
    pStackup = StackupParameters(layers, gamma)
    N_grid = 32
    u, pSolver =
        solve_matsubara(tlist, qlist, pStackup, N_grid, use_spectral, use_quadrature)
    return u, pSolver, pStackup
end

function save_matsubara(
    u::Array{Float64},
    t::Float64,
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    omega_n = pi * t .* (2 * pSolver.energies .- 1)
    theta_q = zeros(pSolver.N_energy, size(qlist, 1))
    for qi = 1:size(qlist, 1)
        sol_theta, _ = split_uhat(u[:, 1, qi], pSolver, pStackup, true)
        theta_q[:, qi] = sol_theta[1, :, 1]
    end
    jldsave("matsubara.jld2"; qlist, omega_n, theta_q)
end

function save_realaxis(
    u::Array{ComplexF64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    Elist = pSolver.energies
    theta_q = zeros(ComplexF64, pSolver.N_energy, size(qlist, 1))
    for qi = 1:size(qlist, 1)
        theta = split_thetahat(u[:, 1, qi], pSolver, pStackup, true)
        theta_q[:, qi] = theta[1, :, 1]
    end
    jldsave("realaxis.jld2"; qlist, Elist, theta_q)
end


function plot_theta(
    t::Float64,
    q::Float64,
    solver::Function,
    use_spectral::Bool,
    use_quadrature::Bool,
    plot_fn::Function,
)::Plots.Plot
    N_q = 5
    qlist = collect(range(0, q, Int(round(N_q * q + 1))))
    u, pSolver, pStackup = solver([t], qlist, use_spectral, use_quadrature)
    p = plot()
    plot_fn(p, u, 1, size(qlist, 1), pSolver, pStackup)
    return p
end

function plot_dos_vs_E(
    t::Float64,
    qlist::Vector{Float64},
    Elist::Vector{Float64},
    x_plot::Int,
    solver::Function,
    use_spectral::Bool,
    use_quadrature::Bool,
)::Plots.Plot
    u, pSolver, pStackup = solver([t], qlist, use_spectral, use_quadrature)
    pSolverQE = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, gcr_iter, newton_err = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, pStackup), :, :],
        [t],
        qlist,
        pSolverQE,
        pStackup,
        true,
    )
    p = plot()
    for (qi, q) in enumerate(qlist)
        plot_dos!(p, theta, 1, qi, x_plot, pSolverQE, pStackup)
    end
    cur_ylim = ylims(p)
    cur_ylim = (-0.1, cur_ylim[2])
    cur_xlim = xlims(p)
    for (qi, q) in enumerate(qlist)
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
    use_spectral::Bool,
    use_quadrature::Bool,
)::Plots.Plot
    N_q = 5
    qlist = collect(range(0, q, Int(round(N_q * q + 1))))
    u, pSolver, pStackup = solver([t], qlist, use_spectral, use_quadrature)
    pSolverQE = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, gcr_iter, newton_err = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, pStackup), :, :],
        [t],
        [q],
        pSolverQE,
        pStackup,
        true,
    )
    p = plot()
    plot_dos!(p, theta, 1, size(qlist, 1), pSolverQE, pStackup)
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
    use_spectral::Bool,
    use_quadrature::Bool,
)::Plots.Plot
    u, pSolver, pStackup = solver([t], qlist, use_spectral, use_quadrature)
    current = calculate_current(u, [t], qlist, pSolver, pStackup)
    qend = get_qend(qlist, current[:, 1])
    pSolverQE = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, gcr_iter, newton_err = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, pStackup), :, :],
        [t],
        qlist[1:qend],
        pSolverQE,
        pStackup,
        true,
    )
    p = plot()
    plot_dos!(p, theta, 1, current[1:qend, 1], 1, pSolverQE, pStackup)
    return p
end

function plot_iq(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    solver::Function,
    use_spectral::Bool,
    use_quadrature::Bool,
)::Plots.Plot
    u, pSolver, pStackup = solver(tlist, qlist, use_spectral, use_quadrature)
    p = plot()
    plot_iq!(p, u, tlist, qlist, pSolver, pStackup)
    return p
end
