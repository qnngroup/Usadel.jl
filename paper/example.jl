using Revise
using Usadel
using Plots
using LaTeXStrings
using JLD2


function color_energies(gradient::Symbol, pSolver::SolverParameters)
    N = Int(ceil(pSolver.N_energy * 1.3))
    return palette(cgrad(gradient), N, rev = true)[N-pSolver.N_energy:end]
end

function color_q(gradient::Symbol, N_q::Int)
    N = Int(ceil(N_q * 1.3))
    return palette(cgrad(gradient), N, rev = true)[N-N_q:end]
end

function color_coordinates(
    gradient::Symbol,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    N = Int(ceil(pSolver.N_grid * pStackup.num_layer * 1.1))
    return palette(cgrad(gradient), N, rev = true)[N-pSolver.N_grid*pStackup.num_layer:end]
end

function solve_matsubara(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pStackup::StackupParameters,
    N_grid::Int,
    discretization::Symbol,
    quadrature::Symbol,
)::Tuple{Array{Float64},SolverParameters}
    # solver options
    pNewton = IterativeParameters(1e-9, 0, 15)
    pGCR = IterativeParameters(1e-9, 0, 300)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-9, true)
    # simulation parameters
    setprecision(4096)
    #N_energy = use_quadrature ? 16 : 64
    #N_energy = 220
    N_energy = 40
    pSolver = SolverParameters(N_grid, N_energy, pJFNK, discretization, quadrature)
    u, _, gcr_iter, newton_err =
        solve_usadel_matsubara(tlist, qlist, 20, pSolver, pStackup, true)
    return u, pSolver
end

function solve_realaxis(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    Elist::Vector{Float64},
    solver::Function,
    discretization::Symbol,
    quadrature::Symbol,
)::Tuple{Array{ComplexF64},Array{Float64},SolverParameters,StackupParameters}
    u, pSolver, pStackup = solver(tlist, qlist, discretization, quadrature)
    current = calculate_current(u, tlist, qlist, pSolver, pStackup)
    pSolverReAx = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, discretization)
    theta, _, _ = solve_theta_realaxis(
        u[Usadel.slice_delta(pSolver, pStackup), :, :],
        tlist,
        qlist,
        pSolverReAx,
        pStackup,
        true,
    )
    return theta, current, pSolverReAx, pStackup
end

# solve BCS case
function solve_equilibrium_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    discretization::Symbol,
    quadrature::Symbol,
)::Tuple{Array{Float64},SolverParameters,StackupParameters}
    # material setup
    layer = Material(6.5e28, 4.0e-6, 7e-9, 9.0)
    N_grid = 8
    pStackup = StackupParameters([layer], [0.0])
    u, pSolver = solve_matsubara(tlist, qlist, pStackup, N_grid, discretization, quadrature)
    return u, pSolver, pStackup
end

# solve SN case
function solve_sn_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    discretization::Symbol,
    quadrature::Symbol,
)::Tuple{Array{Float64},SolverParameters,StackupParameters}
    # material setup
    s_layer = Material(6.5e28, 4.0e-6, 10e-9, 10.0)
    n_layer = Material(1.4e29, 2.0e-7, 7e-9, 0.0)
    gamma = 0.1
    N_grid = 64
    pStackup = StackupParameters([s_layer, n_layer], [gamma])
    u, pSolver = solve_matsubara(tlist, qlist, pStackup, N_grid, discretization, quadrature)
    return u, pSolver, pStackup
end

# solve SNS case
function solve_sns_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    discretization::Symbol,
    quadrature::Symbol,
)::Tuple{Array{Float64},SolverParameters,StackupParameters}
    # material setup
    s1_layer = Material(6.5e28, 4.0e-6, 10e-9, 9.0)
    n_layer = Material(5.4e29, 2.0e-6, 5e-9, 0.0)
    s2_layer = Material(6.5e28, 4.0e-6, 10e-9, 9.0 / 1.76)
    gamma = [1.0, 0.1]
    pStackup = StackupParameters([s1_layer, n_layer, s2_layer], gamma)
    N_grid = 64
    u, pSolver = solve_matsubara(tlist, qlist, pStackup, N_grid, discretization, quadrature)
    return u, pSolver, pStackup
end

# solve SNSNSSNS case
function solve_heterojunction_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    discretization::Symbol,
    quadrature::Symbol,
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
    u, pSolver = solve_matsubara(tlist, qlist, pStackup, N_grid, discretization, quadrature)
    return u, pSolver, pStackup
end

function plot_theta(
    t::Float64,
    q::Float64,
    solver::Function,
    discretization::Symbol,
    quadrature::Symbol,
    plot_fn::Function,
)::Plots.Plot
    N_q = 5
    qlist = collect(range(0, q, Int(round(N_q * q + 1))))
    u, pSolver, pStackup = solver([t], qlist, discretization, quadrature)
    p = plot()
    plot_fn(p, u, [t], qlist, pSolver, pStackup)
    return p
end

function plot_dos(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    Elist::Vector{Float64},
    solver::Function,
    discretization::Symbol,
    quadrature::Symbol,
    plot_fn::Function,
)::Plots.Plot
    theta, current, pSolver, pStackup =
        solve_realaxis(tlist, qlist, Elist, solver, discretization, quadrature)
    p = plot()
    plot_fn(p, theta, current, tlist, qlist, pSolver, pStackup)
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
    pSolverReAx =
        SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, gcr_iter, newton_err = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, pStackup), :, :],
        [t],
        [q],
        pSolverReAx,
        pStackup,
        true,
    )
    p = plot()
    plot_dos!(p, theta, 1, size(qlist, 1), pSolverReAx, pStackup)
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
    discretization::Symbol,
    quadrature::Symbol,
)::Plots.Plot
    u, pSolver, pStackup = solver(tlist, qlist, discretization, quadrature)
    p = plot()
    plot_iq!(p, u, tlist, qlist, pSolver, pStackup)
    return p
end

function example_theta()
    p = plot_theta(
        0.1,
        0.0,
        solve_sn_theta,
        :ultraspherical,
        :monien,
        (p, u, t, q, pSolver, pStackup) -> plot_f_theta!(
            p,
            u,
            t,
            q,
            pSolver,
            pStackup,
            false,
            false,
            plot_def_f_theta,
            L"\Theta",
            colors = color_energies(:default, pSolver),
        ),
    )
    plot!(p, legend = false, size = (500, 300))
    return p
end

function example_summand_convergence()
    p = plot_theta(
        0.1,
        0.0,
        solve_sn_theta,
        :ultraspherical,
        :monien,
        (p, u, t, q, pSolver, pStackup) -> plot_f_theta!(
            p,
            u,
            t,
            q,
            pSolver,
            pStackup,
            true,
            true,
            plot_def_f_sc_summand,
            L"\Delta-\omega_n\sin\Theta",
            colors = color_coordinates(:default, pSolver, pStackup),
        ),
    )
    plot!(
        p,
        legend = false,
        size = (300, 500),
        yticks = 10.0 .^ (-15:1:1),
        xticks = 10.0 .^ (0:1:6),
    )
end

function example_dos_vs_current()
    plot_dos(
        [0.1],
        collect(range(0.0, 1.2, 101)),
        collect(range(0.001, 3, 31)),
        solve_equilibrium_theta,
        :ultraspherical,
        :monien,
        (p, u, current, tlist, qlist, pSolver, pStackup) -> plot_dos!(
            p,
            u,
            current,
            tlist,
            qlist,
            [1],
            [1],
            :all,
            pSolver,
            pStackup,
            colors = color_energies(:default, pSolver),
        ),
    )
end

function example_dos_vs_position()
    plot_dos(
        [0.1],
        [0.0],
        collect(range(0.001, 3, 101)),
        solve_sns_theta,
        :ultraspherical,
        :monien,
        (p, u, current, tlist, qlist, pSolver, pStackup) -> plot_dos!(
            p,
            u,
            current,
            tlist,
            qlist,
            :all,
            [1],
            [1],
            pSolver,
            pStackup,
            colors = color_energies(:default, pSolver),
        ),
    )
end

function example_dos_vs_temperature()
    plot_dos(
        collect(range(0.001, 0.9, 51)),
        [0.0, 0.2],
        collect(range(0.001, 3, 51)),
        solve_equilibrium_theta,
        :ultraspherical,
        :monien,
        (p, u, current, tlist, qlist, pSolver, pStackup) -> plot_dos!(
            p,
            u,
            current,
            tlist,
            qlist,
            [1],
            :all,
            [2],
            pSolver,
            pStackup,
            colors = color_energies(:default, pSolver),
        ),
    )
end
