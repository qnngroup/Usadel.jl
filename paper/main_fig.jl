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
        allowed_quadratures = (:monienfrac, :monieneven, :sparseir, :unitspace),
        allowed_temps = (0.01, 0.1, 0.5),
        solver_markercycle = (:circ, :rect, :dtriangle, :utriangle, :star, :diamond),
        solver_colorpalettes = (:Blues, :Greens, :Purples, :Oranges, :Reds, :PuRd),
        stackup_linecycle = (:solid,),
    )
    annotate!(
        p,
        1e-13,
        3.0e-1,
        text(
            "monienfrac\n(this work)",
            pointsize = 6,
            halign = :hcenter,
            valign = :top,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        1e-13,
        8e-2,
        text(
            L"a=\frac{3}{2},b=\frac{1}{2}",
            pointsize = 5,
            halign = :hcenter,
            valign = :top,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    plot!(
        p,
        [3e-14, 9.9e-14, 3e-13],
        3.2e-1*ones(3),
        markershape = :circ,
        markersize = 3,
        color = colors[1][[1, 2, 3]],
    )
    annotate!(
        p,
        5e-11,
        7.1e0,
        text(
            "sparseir",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[6][end],
            family = "Computer Modern",
        ),
    )
    plot!(
        p,
        [1e-9, 3.3e-9, 1e-8],
        1.2e1*ones(3),
        markershape = :diamond,
        markersize = 3,
        color = colors[6][[1, 2, 3]],
    )
    annotate!(
        p,
        5e-10,
        3e-2,
        text(
            "monieneven",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[3][end],
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        3e-9,
        1.5e-2,
        text(
            L"a=2,b=2",
            pointsize = 5,
            halign = :left,
            valign = :vcenter,
            color = colors[3][end],
            family = "Computer Modern",
        ),
    )
    plot!(
        p,
        [1e-7, 3.3e-7, 1e-6],
        5e-2*ones(3),
        markershape = :dtriangle,
        markersize = 3,
        color = colors[3][[1, 2, 3]],
    )
    annotate!(
        p,
        1e-6,
        2.1e1,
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
        [1e-4, 3.3e-4, 1e-3],
        3.5e1*ones(3),
        markershape = :utriangle,
        markersize = 3,
        color = colors[4][[1, 2, 3]],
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
    annotate!(
        p,
        3.3e-8,
        2e1,
        text(
            "finite difference",
            pointsize = 6,
            halign = :hcenter,
            valign = :vcenter,
            color = colors[2][end],
            family = "Computer Modern",
        ),
    )
    plot!(
        p,
        [1e-8, 3.3e-8, 1e-7],
        4e1*ones(3),
        markershape = :utriangle,
        markersize = 3,
        color = colors[2][[1, 2, 3]],
    )
    annotate!(
        p,
        3.3e-13,
        3.9e-2,
        text(
            "ultraspherical\n(this work)",
            pointsize = 6,
            halign = :hcenter,
            valign = :vcenter,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    plot!(
        p,
        [1e-13, 3.3e-13, 1e-12],
        9e-2*ones(3),
        markershape = :circ,
        markersize = 3,
        color = colors[1][[1, 2, 3]],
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
    fname = "data/fixed_point_vs_simultaneous_2026-04-13T22:28:14.157.jld2"
    p, colors = plot_fixed_point_vs_simultaneous(
        fname;
        markercycle = (:circ, :utriangle, :diamond),
        colorpalettes = (:Blues, :Oranges, :PuRd),
        allowed_temps = (0.01, 0.1, 0.5),
    )
    plot!(p, legend = false)
    annotate!(
        p,
        3.3e-12,
        3e-1,
        text(
            "simultaneous\n(this work)",
            pointsize = 6,
            halign = :hcenter,
            valign = :vcenter,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    plot!(
        p,
        [1e-12, 3.3e-12, 1e-11],
        7e-1*ones(3),
        markershape = :circ,
        markersize = 3,
        color = colors[1][[1, 2, 3]],
    )
    annotate!(
        p,
        5e-13,
        3.0e1,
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
        [1e-10, 3.3e-10, 1e-9],
        5e1*ones(3),
        markershape = :utriangle,
        markersize = 3,
        color = colors[2][[1, 2, 3]],
    )
    annotate!(
        p,
        1e-13,
        4.0e0,
        text(
            "nested",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[3][end],
            family = "Computer Modern",
        ),
    )
    plot!(
        p,
        [1e-12, 3.3e-12, 1e-11],
        7e0*ones(3),
        markershape = :diamond,
        markersize = 3,
        color = colors[3][[1, 2, 3]],
    )
    annotate!(
        p,
        6e-3,
        4e1,
        text(
            L"T\uparrow",
            pointsize = 8,
            halign = :right,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        1e-15,
        1.125e-1,
        text(
            L"N_{\textrm{grid}} = 512",
            pointsize = 8,
            halign = :left,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        1e-15,
        3.75e-2,
        text(
            L"N_{\textrm{energy}} = 30",
            pointsize = 8,
            halign = :left,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        1e-5,
        3e-1,
        text(
            L"T/T_{c0}",
            pointsize = 8,
            halign = :left,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    for (color, y, t) in zip((1, 2, 3), (7.5e-2, 4.125e-2, 2.25e-2), (0.01, 0.1, 0.5))
        plot!(p, [1e-5], [y], markershape = :circ, markersize = 3, color = colors[1][color])
        plot!(
            p,
            [3.3e-5],
            [y],
            markershape = :diamond,
            markersize = 3,
            color = colors[3][color],
        )
        plot!(
            p,
            [1e-4],
            [y],
            markershape = :utriangle,
            markersize = 3,
            color = colors[2][color],
        )
        annotate!(
            p,
            1e-3,
            y,
            text(
                L"%$(t)",
                pointsize = 7,
                halign = :left,
                valign = :vcenter,
                color = :black,
                family = "Computer Modern",
            ),
        )
    end
    plot!(p, xticks = 10.0 .^ (-16:8:0), xminorgrid = true, xminorticks = 1)
    plot!(p, title = "")
    resize_fig!(p, (7, 9))
    plot_arrow_loglog!(p, [1e-3, 8e0], [1e-1, 5e1]; dydx = 4.8)
    return p
end

function plot_solver_benchmarks()
    pa = plot_iteration_comparison()
    pb = plot_discretization_comparison()
    pc = plot_quadrature_comparison()
    for (label, p) in zip(("a", "b", "c"), (pa, pb, pc))
        plot!(p, xlims = (1e-17, 1e1), ylims = (8e-3, 1e2))
        annotate!(
            p,
            1e-16,
            7e1,
            text(
                L"\textbf{(%$(label))}",
                pointsize = 10,
                halign = :left,
                valign = :top,
                color = :black,
                family = "Computer Modern",
            ),
        )
    end
    for p in (pb, pc)
        plot!(p, yticks = (10.0 .^ (-2:2), repeat([""], 5)))
        plot!(p, ylabel = "")
        plot!(p, left_margin = -4mm)
    end
    p = plot(pa, pb, pc, layout = (1, 3))
    resize_fig!(p, (12.5, 5))
    plot!(p, bottom_margin = 2mm)
    savefig(p, "images/main_fig_trio.pdf")
    return p
end
