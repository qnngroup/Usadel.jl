####################
# Setup
####################
function main_fig_discretization_gendata(benchmark = true)
    quadrature = :monienfrac
    tlist = [0.001, 0.01, 0.1, 0.5]
    qlist = [0.0]
    lgN_max_US = 9
    lgN_max_FD = 10
    return [
        compare_discretization(
            [make_stackups()[2]],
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
    tlist = [0.001, 0.01, 0.1, 0.5]
    qlist = [0.0]
    N_grid = 512
    N_max = 30
    N_ref = 32
    proximitized = compare_quadrature(
        stackups[2:3],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        N_max,
        N_ref,
        discretization,
        benchmark,
    )
    # no spatial derivative, e.g. comparing different methods
    # for solving 0D Usadel equation on imaginary axis
    N_grid = 4
    N_max = 40
    N_ref = 50
    monolayer = compare_quadrature(
        [stackups[4]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        N_max,
        N_ref,
        discretization,
        benchmark,
    )
    return proximitized, monolayer
end

####################
# Plotting
####################

function plot_quadrature_comparison()
    fname = "data/error_quadrature_2025-12-13T11:01:53.450.jld2"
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
        5e-14,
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
        1e-11,
        3.5e1,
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
        5e-12,
        8e1,
        text(
            "unitspace",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[4][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [5e-15], [2.1e0], markershape = :circ, color = colors[1][end])
    plot!(p, [8e-13], [3.5e1], markershape = :diamond, color = colors[6][end])
    plot!(p, [5e-13], [8e1], markershape = :utriangle, color = colors[4][end])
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
    fname = "data/error_discretization_2025-12-14T09:02:53.460.jld2"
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
        8e-12,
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
        3e-14,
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
    plot!(p, [5e-13], [2e1], markershape = :circ, color = colors[1][end])
    plot!(p, [1e-15], [1.5e-2], markershape = :utriangle, color = colors[2][end])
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
    # good ones
    #fname = "data/fixed_point_vs_simultaneous_2026-01-06T18:35:10.285.jld2"
    #fname = "data/fixed_point_vs_simultaneous_2026-01-07T23:29:43.284.jld2"
    #fname = "data/fixed_point_vs_simultaneous_2026-01-08T06:39:23.980.jld2"
    fname = "data/fixed_point_vs_simultaneous_2026-01-08T06:55:58.266.jld2"
    p, colors = plot_fixed_point_vs_simultaneous(
        fname;
        markercycle = (:circ, :utriangle),
        colorpalettes = (:Blues, :Oranges),
    )
    plot!(p, yticks = [1, 10])
    plot!(p, ylims = (7e-1, 2e1))
    plot!(p, xlims = (1e-16, 1e1))
    plot!(p, legend = false)
    annotate!(
        p,
        5e-14,
        1.5e0,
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
        3e-12,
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
    plot!(p, [2e-15], [1.5e0], markershape = :circ, color = colors[1][end])
    plot!(p, [1e-13], [7e0], markershape = :utriangle, color = colors[2][end])
    plot!(p, xticks = 10.0 .^ (-16:8:0), xminorgrid = true, xminorticks = 1)
    plot!(p, title = "")
    resize_fig!(p, (7, 9))
    return p
end

function plot_solver_benchmarks()
    pa = plot_iteration_comparison()
    pb = plot_discretization_comparison()
    quiver!(pb, [1e-8], [4], quiver = ([-9.99999e-9], [-3]), color = :black)
    annotate!(
        pb,
        1e-8,
        4,
        text(
            L"T\uparrow",
            pointsize = 8,
            halign = :left,
            valign = :bottom,
            color = :black,
            family = "Computer Modern",
        ),
    )
    plot!(pb, xlim = (1e-17, 1e0))
    pc = plot_quadrature_comparison()
    p = plot(pa, pb, pc, layout = (1, 3))
    resize_fig!(p, (13, 5))
    plot!(p, bottom_margin = 2mm)
    savefig(p, "images/main_fig_trio.pdf")
    return p
end
