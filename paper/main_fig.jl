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
    tlist = [0.001, 0.01, 0.1, 0.5]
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
    tlist = [0.001, 0.01, 0.1, 0.5]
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
        allowed_quadratures = (:monienfrac, :monien, :monieneven, :sparseir, :unitspace),
        allowed_temps = (0.1,),
        solver_markercycle = (:circ, :rect, :dtriangle, :utriangle, :rtriangle, :diamond),
        solver_colorpalettes = (:Blues, :Greens, :Purples, :Oranges, :Reds, :PuRd),
        stackup_linecycle = (:solid,),
    )
    labels = [
        L"\textrm{monienfrac}~b=\frac{1}{2}",
        L"\textrm{monien}~b=1",
        L"\textrm{monieneven}~b=2",
        "sparseir",
        "unitspace",
    ]
    shapes = [:circ, :rect, :dtriangle, :diamond, :utriangle]
    ys = [7e-2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.7)
    end
    textcolors = []
    markercolors = []
    for color_i in (1, 2, 3, 6, 4)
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
        allowed_temps = (0.1,),
        solver_markercycle = (:circ, :utriangle),
        solver_colorpalettes = (:Blues, :Oranges),
        stackup_linecycle = (:solid,),
    )
    labels = ["ultraspherical", "finite difference"]
    shapes = [:circ, :utriangle]
    ys = [2.5e-2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.7)
    end
    textcolors = []
    markercolors = []
    for color_i in (1, 2)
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
    fname = "data/fixed_point_vs_simultaneous_2026-04-13T22:28:14.157.jld2"
    p, colors = plot_fixed_point_vs_simultaneous(
        fname;
        markercycle = (:circ, :utriangle, :dtriangle),
        colorpalettes = (:Blues, :Oranges, :Purples),
        allowed_temps = (0.1,),
    )
    plot!(p, legend = false)
    labels = ["simultaneous", "nested Newton", "fixed point"]
    shapes = [:circ, :dtriangle, :utriangle]
    ys = [3.5e-2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.7)
    end
    textcolors = []
    markercolors = []
    for color_i in (1, 3, 2)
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
    plot!(p, xticks = 10.0 .^ (-16:8:0), xminorgrid = true, xminorticks = 1)
    plot!(p, title = "")
    resize_fig!(p, (7, 9))
    return p
end

function plot_solver_benchmarks()
    pa = plot_iteration_comparison()
    pb = plot_discretization_comparison()
    pc = plot_quadrature_comparison()
    for (label, p) in zip(("a", "b", "c"), (pa, pb, pc))
        plot!(p, xlims = (1e-17, 1e1), ylims = (8e-3, 3e1))
        plot!(p, xticks = 10.0 .^ (-16:4:0))
        annotate!(
            p,
            1.5e0,
            2.5e1,
            text(
                L"\textbf{(%$(label))}",
                pointsize = 10,
                halign = :right,
                valign = :top,
                color = :black,
                family = "Computer Modern",
            ),
        )
    end
    plot!(pa, yticks = 10.0 .^ (-2:2))
    for p in (pb, pc)
        plot!(p, yticks = (10.0 .^ (-2:2), repeat([""], 5)))
        plot!(p, ylabel = "")
        plot!(p, left_margin = -4mm)
    end
    p = plot(pa, pb, pc, layout = (1, 3))
    resize_fig!(p, (12.5, 6))
    plot!(p, bottom_margin = 2mm)
    savefig(p, "images/main_fig_trio.pdf")
    return p
end

function plot_spectral_memory()
    fname = "data/error_discretization_2026-01-15T14:49:09.427.jld2"
    pa = plot()
    pb = plot()
    allowed_temps = (0.1,)
    allowed_quadratures = :all
    solver_markercycle = (:circ, :utriangle)
    solver_colorpalettes = (:Blues, :Oranges)
    local colors
    jldopen(fname, "r") do file
        pSolverTrials = file["pSolverTrials"]
        pStackups = file["pStackups"]
        tlist = file["tlist"]
        qlist = file["qlist"]
        error = file["error"]
        performance = file["performance"]
        N = max(Int(ceil(length(tlist) * 1.7)), 3)
        colors =
            [palette(cgrad(p), N)[(end-length(tlist)):end] for p in solver_colorpalettes]
        sweeps = Dict()
        all_keys = Vector{Any}(undef, 0)
        sweep_key = Vector{Any}(undef, 0)
        for pSolver in pSolverTrials
            key = hash_solver(pSolver)
            if haskey(sweeps, key)
                push!(sweeps[key], pSolver)
            else
                sweeps[key] = [pSolver]
                push!(sweep_key, key)
            end
            push!(all_keys, key)
        end
        isgridsweep = Dict(
            key => all_equal([p.N_energy for p in solvers]) for
            (key, solvers) in pairs(sweeps)
        )
        for (istack, pStackup) in enumerate(pStackups)
            for (ti, t) in enumerate(tlist)
                if allowed_temps != :all
                    if !(t in allowed_temps)
                        continue
                    end
                end
                for (qi, q) in enumerate(qlist)
                    errors = Dict(key => [] for key in keys(sweeps))
                    time = Dict(key => [] for key in keys(sweeps))
                    memory = Dict(key => [] for key in keys(sweeps))
                    size = Dict(key => [] for key in keys(sweeps))
                    for (isolve, pSolver) in enumerate(pSolverTrials)
                        key = all_keys[isolve]
                        push!(
                            size[key],
                            isgridsweep[key] ? pSolver.N_grid : pSolver.N_energy,
                        )
                        push!(errors[key], error[istack, isolve, ti, qi])
                        if isnothing(performance[istack, isolve, ti])
                            push!(time[key], NaN)
                            push!(memory[key], NaN)
                            continue
                        end
                        push!(
                            time[key],
                            median(performance[istack, isolve, ti]).time / 1e9 /
                            length(qlist),
                        )
                        push!(
                            memory[key],
                            performance[istack, isolve, ti].memory / (1024)^2 /
                            length(qlist),
                        )
                    end
                    for i = 1:length(sweeps)
                        if allowed_quadratures != :all
                            if !(sweep_key[i][2] in allowed_quadratures)
                                continue
                            end
                        end
                        plot!(
                            pa,
                            size[sweep_key[i]],
                            memory[sweep_key[i]],
                            color = ti,
                            palette = colors[(i-1)%length(colors)+1],
                            markershape = solver_markercycle[(i-1)%length(
                                solver_markercycle,
                            )+1],
                            xaxis = :log,
                            yaxis = :log,
                        )
                        plot!(
                            pb,
                            errors[sweep_key[i]],
                            memory[sweep_key[i]],
                            color = ti,
                            palette = colors[(i-1)%length(colors)+1],
                            markershape = solver_markercycle[(i-1)%length(
                                solver_markercycle,
                            )+1],
                            xaxis = :log,
                            yaxis = :log,
                        )
                    end
                end
            end
        end
    end
    plot!(pa, ylabel = "allocations [MiB]")
    plot!(pa, xlabel = L"N_{\textrm{grid}}")
    plot!(pa, xminorgrid = false, xlim = (1e0, 4e3), xticks = 10.0 .^ (0:3))
    plot!(pb, xlabel = "relative error")
    plot!(pb, xlim = (1e-17, 1e0), xticks = 10.0 .^ (-16:8:0))
    plot!(pb, left_margin = -4mm)
    plot!(pb, yticks = (10.0 .^ (1:4), repeat([""], 4)))
    annotate!(
        pa,
        2,
        8e3,
        text(
            L"\textbf{(a)}",
            pointsize = 10,
            halign = :left,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    annotate!(
        pb,
        5e-1,
        8e3,
        text(
            L"\textbf{(b)}",
            pointsize = 10,
            halign = :right,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    labels = ["ultraspherical", "finite difference"]
    shapes = [:circ, :utriangle]
    ys = [3e1]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.7)
    end
    textcolors = []
    markercolors = []
    for color_i in (1, 2)
        push!(textcolors, colors[color_i][end])
        push!(markercolors, colors[color_i][2])
    end
    custom_legend!(
        pb,
        xmarker = 5e-16,
        xlabel = 2.5e-15,
        box_xmin = 5e-17,
        box_xmax = 5e-5,
        labels = labels,
        shapes = shapes,
        ys = ys,
        textcolors = textcolors,
        markercolors = markercolors,
    )
    p = plot(pa, pb, layout = (1, 2))
    plot!(p, legend = false, framestyle = :box)
    plot!(p, yminorgrid = true, ylim = (1e1, 1e4))
    resize_fig!(p, (6, 5))
    savefig(p, "images/spectral_memory.pdf")
    return p
end

function plot_temperature_dependence()
    # compare discretization
    fname = "data/error_discretization_2026-04-22T18:14:26.657.jld2"
    # compare ultraspherical and finite difference
    pa = plot()
    pa, colors = plot_benchmark(
        pa,
        fname,
        true,
        false;
        allowed_quadratures = :all,
        solver_markercycle = (:circ, :utriangle),
        solver_colorpalettes = (:Blues, :Oranges),
        stackup_linecycle = (:solid,),
    )
    labels = ["ultraspherical", "finite difference"]
    shapes = [:circ, :utriangle]
    ys = [1.5e-2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.7)
    end
    xs = [3e-16]
    for i = 1:(length(colors[1])-1)
        push!(xs, xs[end] / 0.7)
    end
    textcolors = []
    markercolors = []
    for color_i in (1, 2)
        push!(textcolors, colors[color_i][end])
        push!(markercolors, colors[color_i])
    end
    custom_legend!(
        pa,
        xmarker = xs,
        xlabel = 6e-15,
        box_xmin = 1e-16,
        box_xmax = 1e-5,
        labels = labels,
        shapes = shapes,
        ys = ys,
        textcolors = textcolors,
        markercolors = markercolors,
    )
    plot!(pa, title = "")
    plot!(pa, xlabel = "relative error")
    plot!(
        pa,
        framestyle = :box,
        yminorgrid = true,
        xticks = 10.0 .^ (-16:8:0),
        xminorgrid = true,
        xminorticks = 1,
    )
    annotate!(
        pa,
        2e-5,
        2.5e0,
        text(
            L"T\uparrow",
            pointsize = 6,
            halign = :left,
            valign = :bottom,
            color = :black,
            family = "Computer Modern",
        ),
    )
    resize_fig!(pa, (7, 9))
    plot_arrow_loglog!(pa, [1e-10, 1.5e0], [1e-5, 3e0]; dydx = 8)

    # compare quadrature

    fname = "data/error_quadrature_2026-04-22T19:13:15.948.jld2"
    # compare monien, sparseir, unitspace
    pb = plot()
    pb, colors = plot_benchmark(
        pb,
        fname,
        true,
        false;
        allowed_quadratures = (:monien, :unitspace),
        solver_markercycle = (:circ, :rect, :dtriangle, :utriangle, :rtriangle, :diamond),
        solver_colorpalettes = (:Blues, :Greens, :Purples, :Oranges, :Reds, :PuRd),
        stackup_linecycle = (:solid,),
    )
    labels = [L"\textrm{monien}~b=1", "unitspace"]
    shapes = [:rect, :utriangle]
    ys = [1.5e-2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.7)
    end
    xs = [3e-12]
    for i = 1:(length(colors[1])-1)
        push!(xs, xs[end] / 0.7)
    end
    textcolors = []
    markercolors = []
    for color_i in (2, 4)
        push!(textcolors, colors[color_i][end])
        push!(markercolors, colors[color_i])
    end
    custom_legend!(
        pb,
        xmarker = xs,
        xlabel = 6e-11,
        box_xmin = 1e-12,
        box_xmax = 2e-4,
        labels = labels,
        shapes = shapes,
        ys = ys,
        textcolors = textcolors,
        markercolors = markercolors,
    )
    plot!(pb, title = "")
    plot!(pb, xlabel = "relative error")
    plot!(
        pb,
        framestyle = :box,
        yminorgrid = true,
        xticks = 10.0 .^ (-12:4:0),
        xminorgrid = true,
        xminorticks = 1,
    )
    plot!(pb, xlim = (3e-13, 1e1))
    resize_fig!(pb, (7, 9))
    plot!(pb, yticks = (10.0 .^ (-2:1), repeat([""], 4)))
    plot!(pb, ylabel = "")
    plot!(pb, left_margin = -4mm)
    plot!(pa, left_margin = -2mm)
    for p in (pa, pb)
        plot!(p, ylim = (6e-3, 1.1e1))
    end
    p = plot(pa, pb, layout = (1, 2))
    resize_fig!(p, (6, 5))
    savefig(p, "images/temperature.pdf")
    return p
end
