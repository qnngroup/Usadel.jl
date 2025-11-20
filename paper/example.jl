using Revise
using Usadel
using Plots
using LaTeXStrings
using JLD2

"""
    function color_energies(gradient::Symbol, pSolver::SolverParameters)

Generate a color palette for coloring over energies/Matsubara frequencies.
"""
function color_energies(gradient::Symbol, pSolver::SolverParameters)
    N = Int(ceil(pSolver.N_energy * 1.3))
    return palette(cgrad(gradient), N, rev = true)[(end-pSolver.N_energy):end]
end

"""
    function color_coordinates(
        gradient::Symbol,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )

Generate a color palette for coloring over coordinates.
"""
function color_coordinates(
    gradient::Symbol,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    N = Int(ceil(pSolver.N_grid * pStackup.num_layer * 1.1))
    return palette(cgrad(gradient), N, rev = true)[(end-pSolver.N_grid*pStackup.num_layer):end]
end

"""
    function color_q(gradient::Symbol, N_q::Int)

Generate a color palette for coloring over `N_q` momenta
"""
function color_q(gradient::Symbol, N_q::Int)
    N = Int(ceil(N_q * 1.3))
    return palette(cgrad(gradient), N, rev = false)[1:N_q]
end

"""
    function solve_matsubara(
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        pStackup::StackupParameters,
        N_grid::Int,
        discretization::Symbol,
        quadrature::Symbol,
    )::Tuple{Array{Float64},SolverParameters}

Given a stackup `pStackup`, configure a solver with `N_grid`
and solve on the imaginary frequency axis over temperatures given
by `tlist` and momenta given by `qlist`. Configures solver
parameters based on `discretization` (`:ultraspherical` or `:finitedifference`)
and `quadrature` (`:unitspace`, `:monieneven`, `:monien`).
Returns solution `u` and `pSolver` solver parameters.
"""
function solve_matsubara(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pStackup::StackupParameters,
    N_grid::Int,
    discretization::Symbol,
    quadrature::Symbol,
)::Tuple{Array{Float64},SolverParameters}
    # solver options
    pNewton = IterativeParameters(1e-8, 0, 20)
    pGCR = IterativeParameters(1e-8, 0, 300)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-8, true)
    # simulation parameters
    N_energy = 15
    N_angle = 10
    pSolver = SolverParameters(N_grid, N_energy, N_angle, pJFNK, discretization, quadrature)
    u, _, _, gcr_iter, newton_err =
        solve_usadel_matsubara(tlist, qlist, 20, pSolver, pStackup, true)
    println("gcr_iter = ", gcr_iter)
    println("newton_err = ", newton_err)
    return u, pSolver
end

"""
    function solve_realaxis(
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        Elist::Vector{Float64},
        solver::Function,
        discretization::Symbol,
        quadrature::Symbol,
    )::Tuple{Array{ComplexF64},Array{Float64},SolverParameters,StackupParameters}

Solves Usadel equation on the real frequency axis.
Requires a specific solver (e.g. [solve\\_sn\\_theta](@ref)) `solver`, lists
of temperatures and momenta `tlist` and `qlist`, a list of real frequencies/energies
`Elist` normalized to ``k\\_BT\\_{c0}``.
Also requires choice of `discretization` (`:ultraspherical` or `:finitedifference`)
and `quadrature` (`:unitspace`, `:monieneven`, `:monien`).
"""
function solve_realaxis(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    Elist::Vector{Float64},
    solver::Function,
    discretization::Symbol,
    quadrature::Symbol,
)::Tuple{Array{ComplexF64},Array{Float64},SolverParameters,StackupParameters}
    # first solve on imaginary axis
    u, pSolver, pStackup = solver(tlist, qlist, discretization, quadrature)
    current = calculate_current(u, tlist, qlist, pSolver, pStackup)
    pSolverReAx = SolverParameters(
        pSolver.N_grid,
        pSolver.N_angle,
        pSolver.pJFNK,
        Elist,
        discretization,
    )
    # solve analytically-continued Usadel equation on the real axis
    # use self-consistent result for Delta from imaginary axis solution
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

"""
    function solve_equilibrium_theta(
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        discretization::Symbol,
        quadrature::Symbol,
    )::Tuple{Array{Float64},SolverParameters,StackupParameters}

Sets up problem for a monolayer and returns imaginary-axis solution
"""
function solve_equilibrium_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    discretization::Symbol,
    quadrature::Symbol,
)::Tuple{Array{Float64},SolverParameters,StackupParameters}
    # material setup
    layer = Material(6.5e28, 4.0e-6, 7e-9, 9.0)
    N_grid = 4
    pStackup = StackupParameters([layer], [0.0], [0.0])
    u, pSolver = solve_matsubara(tlist, qlist, pStackup, N_grid, discretization, quadrature)
    return u, pSolver, pStackup
end

"""
    function solve_sn_theta(
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        discretization::Symbol,
        quadrature::Symbol,
    )::Tuple{Array{Float64},SolverParameters,StackupParameters}

Sets up problem for an SN bilayer and returns imaginary-axis solution
"""
function solve_sn_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    discretization::Symbol,
    quadrature::Symbol,
)::Tuple{Array{Float64},SolverParameters,StackupParameters}
    # material setup
    s_layer = Material(6.5e28, 8.0e-6, 10e-9, 12.0)
    n_layer = Material(1.5e29, 5.0e-7, 10e-9, 1.0)
    gamma = 0.01
    N_grid = 32 # decent accuracy
    pStackup = StackupParameters([s_layer, n_layer], [gamma], [1.0])
    u, pSolver = solve_matsubara(tlist, qlist, pStackup, N_grid, discretization, quadrature)
    return u, pSolver, pStackup
end

"""
    function solve_sns_theta(
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        discretization::Symbol,
        quadrature::Symbol,
    )::Tuple{Array{Float64},SolverParameters,StackupParameters}

Sets up problem for an SNS trilayer and returns imaginary-axis solution
"""
function solve_sns_theta(
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    discretization::Symbol,
    quadrature::Symbol,
)::Tuple{Array{Float64},SolverParameters,StackupParameters}
    # material setup
    #s1_layer = Material(6.5e28, 4.0e-6, 10e-9, 9.0)
    #n_layer = Material(5.4e29, 2.0e-6, 5e-9, 0.0)
    #s2_layer = Material(6.5e28, 4.0e-6, 10e-9, 9.0 / 1.76)
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 9.0)
    s1 = Material(6.5e28, 4.0e-6, 4 * s0.xi, 9.0)
    s2 = Material(5.5e28, 8.0e-6, 3 * s0.xi, 6.0)
    s1s = Material(6.5e28, 4.0e-6, 1 * s0.xi, 9.0)
    s2s = Material(5.5e28, 6.0e-6, 1 * s0.xi, 4.0)
    n = Material(5.4e29, 2.0e-7, 1 * s0.xi, 0.0)
    pStackup = StackupParameters([s1, n, s2], [0.5, 0.01], [0.0, 0.0])
    #pStackup = StackupParameters([s1s, n], [1e6], [0.0])
    N_grid = 64
    u, pSolver = solve_matsubara(tlist, qlist, pStackup, N_grid, discretization, quadrature)
    return u, pSolver, pStackup
end

"""
    function plot_theta(
        t::Float64,
        q::Float64,
        solver::Function,
        discretization::Symbol,
        quadrature::Symbol,
        plot_fn::Function,
    )::Plots.Plot

Solves for ``\\Theta`` and ``\\Delta`` on the imaginary axis at a specific
temperature `t` and momentum `q`, using a solver `solver` such as
[solve\\_sn\\_theta](@ref) with `discretization` (`:ultraspherical` or `:finitedifference`)
and `quadrature` (`:unitspace`, `:monieneven`, `:monien`).

Plots a function ``f(\\Theta,\\Delta)``, which must be passed as `plot_fn`.
`plot_fn` should call [Usadel.plot\\_f\\_theta!](@ref) and have the following signature:

(Plots.Plot, Array{Float64}, Vector{Float64}, Vector{Float64}, pSolver, pStackup) -> Plots.Plot
"""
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

"""
    function plot_iq(
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        solver::Function,
        discretization::Symbol,
        quadrature::Symbol,
    )::Plots.Plot

Solves for ``\\Theta`` and ``\\Delta`` on the imaginary axis at various
temperatures and momenta specified in `tlist` and `qlist`, using a solver `solver` such as
[solve\\_sn\\_theta](@ref) with `discretization` (`:ultraspherical` or `:finitedifference`)
and `quadrature` (`:unitspace`, `:monieneven`, `:monien`).

Plots the resulting current-momentum relation.
"""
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

"""
    function plot_dos(
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        Elist::Vector{Float64},
        solver::Function,
        discretization::Symbol,
        quadrature::Symbol,
        plot_fn::Function,
    )::Plots.Plot

Solves for ``\\Theta`` and ``\\Delta`` on the real frequency axis at a specific
temperature `t` and momentum `q`, using a solver `solver` such as
[solve\\_sn\\_theta](@ref) with `discretization` (`:ultraspherical` or `:finitedifference`)
and `quadrature` (`:unitspace`, `:monieneven`, `:monien`).

Must also supply a plotting function `plot_fn` that should call [Usadel.plot\\_dos!](@ref).
`plot_fn` should have the following signature:

(Plots.Plot, Array{ComplexF64}, Array{Float64}, Vector{Float64}, Vector{Float64}, pSolver, pStackup) -> Plots.Plot
"""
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

"""
    function example_theta()

Example usage of [plot\\_theta](@ref), used on an SN bilayer
to plot the imaginary-axis solution ``\\Theta``.
"""
function example_theta()
    p = plot_theta(
        0.1,
        0.0,
        solve_sns_theta,
        :ultraspherical,
        :monienfrac,
        (p, u, t, q, pSolver, pStackup) -> plot_f!(
            p,
            u,
            t,
            q,
            1,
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

"""
    function example_summand_convergence()

Example usage of [plot\\_theta](@ref), used on an SN bilayer
to plot the summand of the Matsubara sum in the gap
self-consistency equation.
"""
function example_summand_convergence()
    p = plot_theta(
        0.1,
        0.0,
        solve_sns_theta,
        :ultraspherical,
        :monienfrac,
        (p, u, t, q, pSolver, pStackup) -> plot_f!(
            p,
            u,
            t,
            q,
            1,
            pSolver,
            pStackup,
            true,
            true,
            plot_def_f_sc_summand,
            L"\Delta - \omega_n\sin\Theta",
            colors = color_coordinates(:default, pSolver, pStackup),
        ),
    )
    return plot!(
        p,
        legend = false,
        size = (300, 500),
        yticks = 10.0 .^ (-15:1:1),
        xticks = 10.0 .^ (0:1:10),
    )
end

"""
    function example_current()

Example usage of [plot\\_iq](@ref), used on an SN bilayer
to plot the current-phase relation of the structure.
"""
function example_current()
    return p = plot_iq(
        [0.1, 0.2, 0.5],
        collect(range(0, 0.5, 21)),
        solve_sn_theta,
        :ultraspherical,
        :monienfrac,
    )
end

"""
    function example_dos_vs_current()

Example usage of [plot\\_dos](@ref), used on an S monolayer
structure to plot a heatmap of the quasiparticle density of states as a
function of energy and current.
"""
function example_dos_vs_current()
    return plot_dos(
        [0.1],
        collect(range(0.0, 1.2, 101)),
        collect(range(0.001, 3, 51)),
        solve_equilibrium_theta,
        :ultraspherical,
        :monienfrac,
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
            colors = palette(cgrad(:default), 51),
        ),
    )
end

"""
    function example_dos_vs_position()

Example usage of [plot\\_dos](@ref), used on an SNS trilayer
structure to plot a heatmap of the quasiparticle density of states as a
function of energy and position.
"""
function example_dos_vs_position()
    return plot_dos(
        [0.1],
        [0.0],
        collect(range(0.001, 3, 51)),
        solve_sns_theta,
        :ultraspherical,
        :monienfrac,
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
            colors = palette(cgrad(:default), 51),
        ),
    )
end

"""
    function example_dos_vs_temperature()

Example usage of [plot\\_dos](@ref), used on an S monolayer
structure to plot a heatmap of the quasiparticle density of states as a
function of energy and temperature at a small bias current
"""
function example_dos_vs_temperature()
    return plot_dos(
        collect(range(0.001, 0.9, 31)),
        [0.0, 0.1],
        collect(range(0.001, 3, 31)),
        solve_equilibrium_theta,
        :ultraspherical,
        :monienfrac,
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
            colors = palette(cgrad(:default), 31),
        ),
    )
end

"""
    function example_dos_multiple_x()

Example usage of [plot\\_dos](@ref), used on an SN bilayer
structure to plot the quasiparticle density of states as a
function of energy at various locations for several different
bias currents.
"""
function example_dos_multiple_x()
    plot_dos(
        [0.1],
        collect(range(0.0, 0.3, 5)),
        collect(range(0.00001, 3, 101)),
        solve_sn_theta,
        :ultraspherical,
        :monienfrac,
        (p, u, current, tlist, qlist, pSolver, pStackup) -> plot_dos!(
            p,
            u,
            current,
            tlist,
            qlist,
            [1, 64],
            [1],
            :all,
            pSolver,
            pStackup,
            colors = color_q(:default, 5),
        ),
    )
    return plot!(legend = false, size = (300, 500))
end
