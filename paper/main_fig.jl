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
    N_angle = 10
    return compare_iteration(
        [stackups[2]],
        tlist,
        qlist,
        N_grid,
        N_energy,
        N_angle,
        discretization,
        quadrature,
        benchmark,
    )
end

function main_fig_discretization_gendata(benchmark = true)
    quadrature = :monienfrac
    stackups = make_stackups()
    tlist = [0.001, 0.01, 0.1, 0.5]
    qlist = [0.0]
    lgN_max_US = 10
    lgN_max_FD = 11
    N_angle = 10
    return [
        compare_discretization(
            [stackups[2]],
            tlist,
            qlist,
            N_energy,
            N_angle,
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
    N_angle = 10
    N_max = 30
    N_ref = 35
    proximitized = compare_quadrature(
        [stackups[2]],
        tlist,
        qlist,
        N_grid,
        N_angle,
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
    fname = "data/error_quadrature_2026-10-24T09:24:40.572.jld2"
    # compare monienfrac, monien, sparseir, unitspace, expprune
    # only SS' bilayer (stackup index 1)
    p = plot()
    p, colors = plot_benchmark(
        p,
        fname,
        true,
        false;
        allowed_stackups = (1,),
        allowed_quadratures = (:monienfrac, :monien, :monieneven, :sparseir, :unitspace),
        allowed_temps = (0.1,),
        solver_markercycle = (:circ, :rect, :dtriangle, :utriangle, :rtriangle, :diamond),
        solver_colorpalettes = (:Blues, :Greens, :Purples, :Oranges, :Reds, :PuRd),
        stackup_linecycle = (:solid,),
    )
    labels = [
        "truncate",
        "sparseir",
        "monieneven" * L"~b=2",
        "monien" * L"~b=1" * "*",
        "monienfrac" * L"~b=1/2" * "*",
    ]
    shapes = [:utriangle, :diamond, :dtriangle, :rect, :circ]
    ys = [6e-2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.7)
    end
    textcolors = []
    markercolors = []
    for color_i in (4, 6, 3, 2, 1)
        push!(textcolors, colors[color_i][end])
        push!(markercolors, colors[color_i][2])
    end
    custom_legend!(
        p,
        xmarker = 5e-16,
        xlabel = 2.5e-15,
        box_xmin = 1e-16,
        box_xmax = 2e-6,
        labels = labels,
        shapes = shapes,
        ys = ys,
        textcolors = textcolors,
        markercolors = markercolors,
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
    fname = "data/error_discretization_2026-10-23T18:32:29.019.jld2"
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
        allowed_temps = (0.1,),
        solver_markercycle = (:circ, :utriangle),
        solver_colorpalettes = (:Blues, :Oranges),
        stackup_linecycle = (:solid,),
    )
    labels = ["finite difference", "ultraspherical*"]
    shapes = [:utriangle, :circ]
    ys = [2.5e-2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.7)
    end
    textcolors = []
    markercolors = []
    for color_i in (2, 1)
        push!(textcolors, colors[color_i][end])
        push!(markercolors, colors[color_i][2])
    end
    custom_legend!(
        p,
        xmarker = 5e-16,
        xlabel = 2.5e-15,
        box_xmin = 1e-16,
        box_xmax = 2e-7,
        labels = labels,
        shapes = shapes,
        ys = ys,
        textcolors = textcolors,
        markercolors = markercolors,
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
    fname = "data/error_iteration_2026-10-23T12:30:05.962.jld2"
    p = plot()
    p, colors = plot_benchmark(
        p,
        fname,
        true,
        false;
        allowed_stackups = (1,),
        allowed_quadratures = :all,
        allowed_temps = (0.1,),
        solver_markercycle = (:circ, :dtriangle, :utriangle),
        solver_colorpalettes = (:Blues, :Purples, :Oranges),
        stackup_linecycle = (:solid,),
    )
    plot!(p, legend = false)
    labels = ["fixed point", "nested Newton", "simultaneous*"]
    shapes = [:utriangle, :dtriangle, :circ]
    ys = [3.5e-2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.7)
    end
    textcolors = []
    markercolors = []
    for color_i in (3, 2, 1)
        push!(textcolors, colors[color_i][end])
        push!(markercolors, colors[color_i][2])
    end
    custom_legend!(
        p,
        xmarker = 5e-16,
        xlabel = 2.5e-15,
        box_xmin = 1e-16,
        box_xmax = 2e-8,
        labels = labels,
        shapes = shapes,
        ys = ys,
        textcolors = textcolors,
        markercolors = markercolors,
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

function plot_solver_benchmarks()
    pa = plot_iteration_comparison()
    pb = plot_discretization_comparison()
    pc = plot_quadrature_comparison()
    annotate!(
        pa,
        1e-6,
        1.7e-2,
        text(
            "*this work",
            pointsize = 6,
            halign = :left,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    for (label, p) in zip(("a", "b", "c"), (pa, pb, pc))
        plot!(p, xlims = (1e-17, 1e1), ylims = (8e-3, 3e1))
        plot!(p, xticks = 10.0 .^ (-16:4:0))
        annotate!(
            p,
            1.5e0,
            2.5e1,
            text(
                L"\textbf{(%$(label))}",
                pointsize = 8,
                halign = :right,
                valign = :top,
                color = :black,
                family = "Computer Modern",
            ),
        )
    end
    plot!(pa, yticks = 10.0 .^ (-2:2))
    for p in (pb, pc)
        plot!(p, yticks = (10.0 .^ (-2:1), repeat([""], 4)))
        plot!(p, ylabel = "")
        plot!(p, left_margin = -4mm)
    end
    p = plot(pa, pb, pc, layout = (1, 3))
    resize_fig!(p, (12.5, 6))
    plot!(p, bottom_margin = 2mm)
    savefig(p, "images/main_fig_trio.pdf")
    return p
end
