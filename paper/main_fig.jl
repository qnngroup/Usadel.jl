####################
# Setup
####################

function main_fig_iteration_gendata(benchmark = true)
    quadrature = :monienfrac
    discretization = :ultraspherical
    stackups = make_stackups()
    qlist = [0.2]
    tlist = [0.01, 0.1, 0.5]
    N_grid = 512
    N_energy = 30
    return benchmark_fixed_point_vs_simultaneous(
        [stackups[2]],
        tlist,
        qlist,
        N_grid,
        N_energy,
        quadrature,
        discretization,
        benchmark,
    )
end

function main_fig_discretization_gendata(benchmark = true)
    quadrature = :monienfrac
    stackups = make_stackups()
    tlist = [0.01, 0.1, 0.5]
    qlist = [0.0]
    lgN_max_US = 10
    lgN_max_FD = 11
    return [
        compare_discretization(
            [stackups[2]],
            tlist,
            qlist,
            N_energy,
            lgN_max_US,
            lgN_max_FD,
            quadrature,
            benchmark,
        ) for N_energy in [30]
    ]
end

function main_fig_quadrature_gendata(benchmark = true)
    discretization = :ultraspherical
    stackups = make_stackups()
    tlist = [0.01, 0.1, 0.5]
    qlist = [0.0]
    N_grid = 512
    N_max = 30
    N_ref = 35
    proximitized = compare_quadrature(
        [stackups[2]],
        tlist,
        qlist,
        N_grid,
        N_max,
        N_ref,
        discretization,
        benchmark,
    )
    return proximitized
end

####################
# Plotting
####################

function plot_quadrature_comparison()
    #fname = "data/error_quadrature_2025-12-13T11:01:53.450.jld2"
    #fname = "data/error_quadrature_2026-01-15T09:45:19.964.jld2"
    fname = "data/error_quadrature_2026-01-15T15:35:50.074.jld2"
    # compare monienfrac, monien, sparseir, unitspace, expprune
    # only SS' bilayer (stackup index 1)
    p = plot()
    p, colors = plot_benchmark(
        p,
        fname,
        true,
        false;
        allowed_stackups = (1,),
        allowed_quadratures = (:monienfrac, :sparseir, :unitspace),
        allowed_temps = (0.01, 0.1, 0.5),
        solver_markercycle = (:circ, :rect, :star, :utriangle, :dtriangle, :diamond),
        solver_colorpalettes = (:Blues, :Greens, :Purples, :Oranges, :Reds, :PuRd),
        stackup_linecycle = (:solid,),
    )
    plot!(p, xlims = (1e-16, 1e0))
    annotate!(
        p,
        5e-12,
        2.1e0,
        text(
            "monienfrac",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        5e-11,
        4.6e1,
        text(
            "sparseir",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[6][end],
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        5e-11,
        8.2e1,
        text(
            "unitspace",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[4][end],
            family = "Computer Modern",
        ),
    )
    plot!(
        p,
        [1e-13, 3.3e-13, 1e-12],
        2.0e0*ones(3),
        markershape = :circ,
        markersize = 3,
        color = colors[1][[2, 3, 4]],
    )
    plot!(
        p,
        [1e-12, 3.3e-12, 1e-11],
        4.5e1*ones(3),
        markershape = :diamond,
        markersize = 3,
        color = colors[6][[2, 3, 4]],
    )
    plot!(
        p,
        [1e-12, 3.3e-12, 1e-11],
        8e1*ones(3),
        markershape = :utriangle,
        markersize = 3,
        color = colors[4][[2, 3, 4]],
    )
    plot!(p, title = "")
    plot!(p, xlabel = "relative error")
    plot!(
        p,
        framestyle = :box,
        yminorgrid = true,
        xticks = 10.0 .^ (-16:8:0),
        xminorgrid = true,
        xminorticks = 1,
    )
    resize_fig!(p, (7, 9))
    return p
end

function plot_discretization_comparison()
    #fname = "data/error_discretization_2025-12-14T09:02:53.460.jld2"
    #fname = "data/error_discretization_2026-01-14T15:45:46.805.jld2"
    #fname = "data/error_discretization_2026-01-15T08:46:16.245.jld2"
    fname = "data/error_discretization_2026-01-15T14:49:09.427.jld2"
    # compare ultraspherical and finite difference
    # only SS' bilayer (stackup index 1)
    p = plot()
    p, colors = plot_benchmark(
        p,
        fname,
        true,
        false;
        allowed_stackups = (1,),
        allowed_quadratures = :all,
        allowed_temps = (0.01, 0.1, 0.5),
        solver_markercycle = (:circ, :utriangle),
        solver_colorpalettes = (:Blues, :Oranges),
        stackup_linecycle = (:solid,),
    )
    plot!(p, xlims = (1e-16, 1e0))
    annotate!(
        p,
        5e-12,
        2e1,
        text(
            "ultraspherical",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        5e-14,
        1.5e-2,
        text(
            "finite\ndifference",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[2][end],
            family = "Computer Modern",
        ),
    )
    plot!(
        p,
        [1e-13, 3.3e-13, 1e-12],
        2e1*ones(3),
        markershape = :circ,
        markersize = 3,
        color = colors[1][[2, 3, 4]],
    )
    plot!(
        p,
        [1e-15, 3.3e-15, 1e-14],
        1.5e-2*ones(3),
        markershape = :utriangle,
        markersize = 3,
        color = colors[2][[2, 3, 4]],
    )
    plot!(p, title = "")
    plot!(p, xlabel = "relative error")
    plot!(
        p,
        framestyle = :box,
        yminorgrid = true,
        xticks = 10.0 .^ (-16:8:0),
        xminorgrid = true,
        xminorticks = 1,
    )
    resize_fig!(p, (7, 9))
    return p
end

function plot_iteration_comparison()
    #fname = "data/fixed_point_vs_simultaneous_2026-01-06T18:35:10.285.jld2"
    #fname = "data/fixed_point_vs_simultaneous_2026-01-07T23:29:43.284.jld2"
    #fname = "data/fixed_point_vs_simultaneous_2026-01-08T06:39:23.980.jld2"
    #fname = "data/fixed_point_vs_simultaneous_2026-01-08T06:55:58.266.jld2"
    #fname = "data/fixed_point_vs_simultaneous_2026-01-14T19:20:23.377.jld2"
    #fname = "data/fixed_point_vs_simultaneous_2026-01-15T10:14:39.394.jld2"
    fname = "data/fixed_point_vs_simultaneous_2026-01-15T16:04:01.919.jld2"
    p, colors = plot_fixed_point_vs_simultaneous(
        fname;
        markercycle = (:circ, :utriangle),
        colorpalettes = (:Blues, :Oranges),
        allowed_temps = (0.01, 0.1, 0.5),
    )
    plot!(p, yticks = [1, 10, 100])
    plot!(p, ylims = (5e-1, 1e2))
    plot!(p, xlims = (1e-16, 1e1))
    plot!(p, legend = false)
    annotate!(
        p,
        5e-14,
        1.75e0,
        text(
            "simultaneous",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        5e-12,
        7.0e0,
        text(
            "fixed-point",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[2][end],
            family = "Computer Modern",
        ),
    )
    plot!(
        p,
        [1e-15, 3.3e-15, 1e-14],
        1.7e0*ones(3),
        markershape = :circ,
        markersize = 3,
        color = colors[1][[2, 3, 4]],
    )
    plot!(
        p,
        [1e-13, 3.3e-13, 1e-12],
        7e0*ones(3),
        markershape = :utriangle,
        markersize = 3,
        color = colors[2][[2, 3, 4]],
    )
    plot!(p, xticks = 10.0 .^ (-16:8:0), xminorgrid = true, xminorticks = 1)
    plot!(p, title = "")
    resize_fig!(p, (7, 9))
    return p
end

function plot_solver_benchmarks()
    pa = plot_iteration_comparison()
    quiver!(pa, [1e-5], [2.7], quiver = ([0.01], [8]), color = :black)
    annotate!(
        pa,
        1e-5,
        2.7,
        text(
            L"T\uparrow",
            pointsize = 8,
            halign = :right,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    pb = plot_discretization_comparison()
    plot!(pb, xlim = (1e-17, 1e0))
    pc = plot_quadrature_comparison()
    p = plot(pa, pb, pc, layout = (1, 3))
    resize_fig!(p, (13, 5))
    plot!(p, bottom_margin = 2mm)
    savefig(p, "images/main_fig_trio.pdf")
    return p
end
