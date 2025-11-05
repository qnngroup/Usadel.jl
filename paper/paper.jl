using Revise
using Usadel
using Plots
gr()
using LaTeXStrings

using SparseArrays

# benchmarking
using LinearAlgebra
using BenchmarkTools
using ProgressMeter

# saving
using JLD2
using Dates

using Plots.PlotMeasures

function make_stackups()
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    s1 = Material(s0.n, s0.rho, 3 * s0.xi, s0.Tc)
    s2 = Material(0.125 * s0.n, 2 * s0.rho, 2 * s0.xi, 0.5 * s0.Tc)
    n = Material(2 * s0.n, 0.125 * s0.rho, 2 * s0.xi, 0.0)
    s1s = Material(s1.n, s1.rho, s0.xi, s1.Tc)
    s2s = Material(s2.n, s2.rho, s0.xi, s2.Tc)
    ns = Material(s0.n, s0.rho, 2 * s0.xi, 0.1 * s0.Tc)
    pStackups = [
        StackupParameters([s1, n, s2], [1.0, 2.0], [1.0, 1.0], :inplane),
        StackupParameters([s1s, s2s], [1.0], [1.0], :inplane),
        StackupParameters([s0], [0.0], [1.0], :inplane),
        StackupParameters([s1, n], [1.0], [100.0], :inplane),
        #StackupParameters([s1], [0.0], [0.0], :inplane),
    ]
    return pStackups
end

function resize_fig!(p, size)
    dpi = 100 # fixed internal DPI
    cm_to_px = dpi / 2.54
    font_scaling = 0.8333
    fontsize = 9
    plot!(p, fontfamily = "Computer Modern")
    plot!(
        p,
        xtickfontsize = round(fontsize * font_scaling),
        ytickfontsize = round(fontsize * font_scaling),
        xguidefontsize = round(fontsize * font_scaling),
        yguidefontsize = round(fontsize * font_scaling),
        legendfontsize = round(fontsize * font_scaling),
    )
    plot!(p, size = (size[1] * cm_to_px, size[2] * cm_to_px))
    return plot!(p, margin = 0mm)
end

function fig1_setup()
    # solver options
    pNewton = IterativeParameters(1e-9, 0, 15)
    pGCR = IterativeParameters(1e-9, 0, 100)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-9, true)
    N_grid = 64
    N_energy = 10
    N_angle = 10
    pSolver =
        SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monienfrac)
    tlist = [0.1]
    qlist = collect(range(0.0, 0.4, 11))
    # stackup options
    stackups = make_stackups()
    pStackup = stackups[1]
    println("solving on imaginary axis")
    u, _, _, _, _ = solve_usadel_matsubara(tlist, qlist, 20, pSolver, pStackup, false)
    Elist = [
        range(0.001, 0.07, 5)
        range(0.07, 0.15, 20)
        range(0.15, 0.5, 20)
        range(0.5, 0.8, 70)
        range(0.8, 1.7, 50)
        range(1.7, 2.5, 70)
        range(2.5, 5, 50)
    ]
    println("solving on real axis")
    pSolverReAx = SolverParameters(
        pSolver.N_grid,
        pSolver.N_angle,
        pSolver.pJFNK,
        Elist,
        :ultraspherical,
    )
    theta, _, _ = solve_theta_realaxis(
        u[Usadel.slice_delta(pSolver, pStackup), :, :],
        tlist,
        qlist,
        pSolverReAx,
        pStackup,
        false,
    )
    return u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist
end

function fig1a(u, pSolver, pStackup, tlist, qlist)
    p = plot()
    for interface in cumsum(pStackup.l[1:(end-1)])
        plot!(
            p,
            [interface; interface],
            [-0.08; 0.08 + pi / 2],
            linestyle = :dash,
            linewidth = 0.5,
            label = "",
            color = :gray,
        )
    end
    colors = palette(cgrad(:OrRd), pSolver.N_energy, rev = true)[1:pSolver.N_energy]
    plot_f!(
        p,
        u,
        tlist,
        qlist,
        length(qlist),
        pSolver,
        pStackup,
        false,
        false,
        plot_def_f_theta,
        L"\Theta(z,i\omega_n)",
        colors = colors,
        linewidth = 1,
    )
    annotate!(
        p,
        7.7,
        1.2,
        text(L"i\omega_n\uparrow", pointsize = 8, halign = :hcenter, valign = :bottom),
    )
    quiver!(p, [7.5], [1.2], quiver = ([0.5], [-0.7]), linewidth = 0.5, color = :black)
    annotate!(
        p,
        -1.7,
        1.7,
        text(
            L"\mathbf{a}",
            pointsize = 10,
            color = :black,
            halign = :right,
            valign = :vcenter,
        ),
    )
    plot!(legend = false)
    return p
end

function fig1b(u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist)
    current = calculate_current(u, tlist, qlist, pSolver, pStackup)
    p = plot()
    plot!(p, yticks = [0, 1, 2])
    plot!(p, ylim = (0, 2.5))
    annotate!(
        p,
        1.5,
        1.1,
        text(L"S", pointsize = 9, color = :white, halign = :hcenter, valign = :bottom),
    )
    annotate!(
        p,
        4.7,
        1.1,
        text(L"N", pointsize = 9, color = :white, halign = :hcenter, valign = :bottom),
    )
    annotate!(
        p,
        8,
        1.15,
        text(
            L"S^{\prime}",
            pointsize = 9,
            color = :white,
            halign = :hcenter,
            valign = :bottom,
        ),
    )
    annotate!(
        p,
        -1.7,
        2.3,
        text(
            L"\mathbf{b}",
            pointsize = 10,
            color = :black,
            halign = :right,
            valign = :bottom,
        ),
    )
    plot_dos!(
        p,
        theta,
        current,
        tlist,
        qlist,
        :all,
        [1],
        [1],
        pSolverReAx,
        pStackup,
        colors = :inferno,
    )
    return p
end

function fig1c(u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist)
    p = plot()
    current = calculate_current(u, tlist, qlist, pSolver, pStackup)
    xselect = [1, Int(floor(1.5 * pSolver.N_grid)), 3 * pSolver.N_grid]
    n_color = Int(floor(1.3 * length(qlist)))
    colors = palette(cgrad(:ice), n_color, rev = false)[1:length(qlist)]
    plot_dos!(
        p,
        theta,
        current,
        tlist,
        qlist,
        xselect,
        [1],
        :all,
        pSolverReAx,
        pStackup,
        colors = colors,
        linewidth = 1,
    )
    plot!(xticks = [0, 2, 4])
    annotate!(
        p,
        2.2,
        2.1,
        text(L"q\uparrow", pointsize = 8, halign = :left, valign = :bottom),
    )
    quiver!(p, [2.3], [2.1], quiver = ([-0.8], [-0.3]), linewidth = 0.5, color = :black)
    annotate!(p, 2.2, 1.7, text(L"z=0", pointsize = 7, halign = :left, valign = :top))
    annotate!(
        p,
        1.6,
        0.75,
        text(L"z=9\xi_{c0}", pointsize = 7, halign = :left, valign = :top),
    )
    annotate!(
        p,
        1.6,
        0.35,
        text(L"z=5\xi_{c0}", pointsize = 7, halign = :left, valign = :top),
    )
    annotate!(
        p,
        -1.7,
        4.5,
        text(
            L"\mathbf{c}",
            pointsize = 10,
            color = :black,
            halign = :left,
            valign = :bottom,
        ),
    )
    plot!(p, legend = false, framestyle = :box, ymirror = false)
    return p
end

function fig1()
    println("setting up fig1")
    u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist = fig1_setup()
    println("plotting imaginary theta")
    pa = fig1a(u, pSolver, pStackup, tlist, qlist)
    plot!(
        pa,
        xlim = (0, sum(pStackup.l)),
        xlabel = "",
        xticks = :none,
        left_margin = -2mm,
        yticks = ([0, pi / 4, pi / 2], [L"0", L"\frac{\pi}{4}", L"\frac{\pi}{2}"]),
    )
    println("plotting DOS vs x")
    pb = fig1b(u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist)
    plot!(pb, title = "", colorbar = false, left_margin = -2mm, bottom_margin = -2mm)
    println("plotting DOS at a few x for different currents")
    pc = fig1c(u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist)
    plot!(pc, ylim = (0, 4.7), bottom_margin = -2mm, left_margin = -2mm)
    p = plot(pa, pb, pc, layout = @layout [[a{0.4h}; b{0.6h}] c{0.37w}])
    resize_fig!(p, (6, 8))
    plot!(p, dpi = 600)
    savefig("images/fig1.pdf")
    return p
end

function fig2_gendata(benchmark = true)
    N_energy = 5
    quadrature = :monienfrac
    compare_discretization(
        [make_stackups()[1]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_energy,
        quadrature,
        benchmark,
    )
    N_energy = 20
    quadrature = :monienfrac
    compare_discretization(
        [make_stackups()[1]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_energy,
        quadrature,
        benchmark,
    )
    N_energy = 5
    quadrature = :monienfrac
    compare_discretization(
        [make_stackups()[2]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_energy,
        quadrature,
        benchmark,
    )
    N_energy = 32
    quadrature = :monienfrac
    return compare_discretization(
        [make_stackups()[2]],
        [0.01, 0.1, 0.5],
        [0.0],
        N_energy,
        quadrature,
        benchmark,
    )
end

function fig2()
    # compare discretization (ultraspherical spectral vs finite difference)
    p = plot_benchmark("data/error_discretization_2025-06-22T14:43:09.069.jld2", true, true)
    #resize_fig!(p, (6, 8))
    #plot!(p, dpi = 600)
    #savefig("images/fig2.pdf")
    return p
end

function fig3_gendata(benchmark = true)
    discretization = :ultraspherical
    # larger N_grid doesn't work, presumably since it needs larger Matsubara
    # frequency to see roll-off near interface
    N_grid = 128
    compare_quadrature(
        [make_stackups()[1]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        20,
        24,
        discretization,
        benchmark,
    )
    # can do up to 512
    N_grid = 512
    compare_quadrature(
        [make_stackups()[2]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        32,
        40,
        discretization,
        benchmark,
    )
    N_grid = 4
    return compare_quadrature(
        [make_stackups()[3]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        40,
        50,
        discretization,
        benchmark,
    )
end

include("benchmark_methods.jl")
include("benchmark_setup.jl")
include("quadrature_distribution.jl")
include("chebyshev_convergence.jl")
