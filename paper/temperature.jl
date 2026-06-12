function benchmark_temperature_matsubara_methods(benchmark = true)
    # sweep temperature and get runtime to reach a minimum error of 1e-4 (and 1e-8 for advanced methods)
    tlist = 10.0 .^ range(-3, log10(0.9), 21)
    methods = [:unitspace, :monienfrac, :monien, :monieneven, :sparseir]
    # target precision of 1e-12
    # get reference solution with monienfrac + ultraspherical
    pJFNK = JFNKParameters(20, 100)
    N_grid = 512
    N_energy_ref = 35
    N_angle = 10
    pSolverRef =
        SolverParameters(N_grid, N_energy_ref, N_angle, pJFNK, :ultraspherical, :monienfrac)

    pStackup = make_stackups()[2]
    println("computing reference solution")
    u_ref, _, converged, _, _, _ =
        solve_usadel_matsubara(tlist, [0.0], 1, pSolverRef, pStackup, false)
    if !converged
        error("FATAL ERROR, DID NOT CONVERGE FOR REFERENCE SOLUTION")
    end
    err_thresholds = [1e-2, 1e-4, 1e-6, 1e-8]
    N_energy_required = zeros(length(err_thresholds), length(tlist), length(methods))
    time_required = zeros(length(err_thresholds), length(tlist), length(methods))
    performance =
        Array{Any}(nothing, length(err_thresholds), length(tlist), length(methods))
    for (mi, method) in enumerate(methods)
        println("  testing method $method")
        for (ti, t) in enumerate(tlist)
            println("    t = $t")
            N_energy = 2
            N_max = 50
            min_error = minimum(err_thresholds)
            if (method == :unitspace)
                N_max = 1000
                min_error = 1e-4
            elseif (method == :expprune)
                N_max = 200
                min_error = 1e-4
            elseif (method == :monieneven)
                N_max = 200
            end
            while N_energy < N_max
                pSolver = SolverParameters(
                    N_grid,
                    N_energy,
                    N_angle,
                    pJFNK,
                    :ultraspherical,
                    method,
                )
                tlist_short = [t]
                qlist_short = [0.0]
                u, _, converged, _, _, _ = solve_usadel_matsubara(
                    tlist_short,
                    qlist_short,
                    1,
                    pSolver,
                    pStackup,
                    false;
                    allow_unconverged = true,
                    skip_qstepping = true,
                )
                b = @benchmarkable solve_usadel_matsubara(
                    $tlist_short,
                    $qlist_short,
                    1,
                    $pSolver,
                    $pStackup,
                    false;
                )
                println(converged)
                println(N_energy)
                if converged
                    _, _, theta_ref, _ = split_uhat(u_ref[:, ti, 1], pSolverRef, pStackup)
                    _, _, theta, _ = split_uhat(u[:, 1, 1], pSolver, pStackup)
                    # only compare first Matsubara frequency
                    theta_ref = theta_ref[:, 1, :]
                    theta = theta[:, 1, :]
                    norm_ref = 0
                    theta_to_coeffs!(theta_ref, pSolverRef, pStackup)
                    # compare coefficients
                    theta_to_coeffs!(theta, pSolver, pStackup)
                    err = 0
                    for layer = 1:pStackup.num_layer
                        err += norm(theta_ref[1:pSolver.N_grid, layer] - theta[:, layer], 2)
                        norm_ref += norm(theta_ref[1:pSolver.N_grid, layer], 2)
                    end
                    if norm_ref < 1e-20
                        err = NaN
                    else
                        err /= norm_ref
                    end
                    println(
                        "      method = $method, N_energy = $N_energy, t = $t, err = $err",
                    )
                    for (ei, err_threshold) in enumerate(err_thresholds)
                        if err < err_threshold
                            if N_energy_required[ei, ti, mi] == 0
                                N_energy_required[ei, ti, mi] = N_energy
                                if benchmark
                                    display(b)
                                    run(b, seconds = 0.5, samples = 100)
                                    result = run(b, seconds = 2, samples = 1000)
                                    time_required[ei, ti, mi] = minimum(result).time / 1e9
                                    performance[ei, ti, mi] = result
                                    display(result)
                                else
                                    time_required[ei, ti, mi] = NaN
                                end
                            end
                        end
                    end
                    if err < min_error
                        break
                    end
                end
                N_energy = Int(round(max(N_energy + 1, N_energy * 1.2)))
            end
        end
    end
    fname = "data/imaginary_axis_temp_dependence_$(Dates.now()).jld2"
    jldsave(
        fname;
        N_energy_required,
        time_required,
        performance,
        err_thresholds,
        tlist,
        methods,
        pSolverRef,
        pStackup,
    )
    return fname,
    N_energy_required,
    time_required,
    performance,
    err_thresholds,
    tlist,
    methods
end

function benchmark_temperature_matsubara_methods(
    p,
    fname,
    benchmarked;
    allowed_err_thresholds = (1e-8,),
    allowed_quadratures = (
        :monien,
        :monienfrac,
        :monieneven,
        :unitspace,
        :sparseir,
        :expprune,
    ),
    solver_markercycle = (:utriangle, :circ, :rect, :dtriangle, :rtriangle, :diamond),
    solver_colorpalettes = (:Oranges, :Blues, :Greens, :Purples, :Reds, :PuRd),
    colorindex = nothing,
)
    local colors
    jldopen(fname, "r") do file
        pSolverRef = file["pSolverRef"]
        pStackup = file["pStackup"]
        tlist = file["tlist"]
        methods = file["methods"]
        err_thresholds = file["err_thresholds"]
        time_required = file["time_required"]
        N_energy_required = file["N_energy_required"]
        N = max(Int(ceil(length(methods) * 1.7)), 3)
        colors = [
            palette(cgrad(p), N)[((end-length(methods))+1):end] for
            p in solver_colorpalettes
        ]
        for (mi, method) in enumerate(methods)
            if !(method in allowed_quadratures)
                continue
            end
            for (ei, err_threshold) in enumerate(err_thresholds)
                if !(err_threshold in allowed_err_thresholds)
                    continue
                end
                plot!(
                    p,
                    tlist,
                    (benchmarked ? time_required : N_energy_required)[ei, :, mi],
                    color = isnothing(colorindex) ? ei : colorindex,
                    palette = colors[(mi-1)%length(colors)+1],
                    markershape = solver_markercycle[(mi-1)%length(solver_markercycle)+1],
                    yaxis = :log,
                    xaxis = :log,
                    label = "$method ($err_threshold)",
                )
            end
        end
    end
    plot!(p, ylabel = "runtime [s]")
    plot!(p, xlabel = L"T/T_{c0}")
    plot!(
        p,
        framestyle = :box,
        yminorgrid = true,
        xticks = 10.0 .^ (-3.0:0),
        xminorgrid = true,
        xminorticks = 1,
    )
    resize_fig!(p, (6, 6))
    return p, colors
end

function plot_quadrature_temperature_dependence()
    fname = "data/imaginary_axis_temp_dependence_2026-06-12T17:51:20.064.jld2"
    plots = []
    colors = []
    for (label, err) in zip(("a", "b"), (1e-4, 1e-8))
        p = plot()
        _, c = benchmark_temperature_matsubara_methods(
            p,
            fname,
            true;
            allowed_err_thresholds = err,
            allowed_quadratures = (
                :monien,
                :monienfrac,
                :monieneven,
                :unitspace,
                :sparseir,
            ),
            solver_markercycle = (
                :utriangle,
                :circ,
                :rect,
                :dtriangle,
                :diamond,
                :rtriangle,
            ),
            solver_colorpalettes = (:Oranges, :Blues, :Greens, :Purples, :PuRd, :Reds),
            colorindex = 2,
        )
        plot!(p, legend = false)
        plot!(p, ylim = (5e-2, 2e2))
        plot!(p, xlim = (7e-4, 1.5e0))
        plot!(p, yticks = 10.0 .^ (-4:2))
        plot!(p, xticks = ([1e-3, 1e-2, 1e-1, 1e0], ["", L"10^{-2}", "", L"10^0"]))
        annotate!(
            p,
            7e-1,
            1.8e2,
            text(
                L"\textbf{(%$(label))}",
                pointsize = 10,
                halign = :right,
                valign = :top,
                color = :black,
                family = "Computer Modern",
            ),
        )
        push!(plots, p)
        push!(colors, c)
    end
    for i = 2:length(plots)
        plot!(plots[i], ylabel = "", yticks = (10.0 .^ (-1:2), repeat([""], 4)))
        plot!(plots[i], left_margin = -4mm)
    end
    plegend = plot(
        legend = false,
        ylabel = "",
        xlabel = "",
        yticks = [],
        xticks = [],
        framestyle = :none,
        top_margin = -4mm,
        xlim = (-0.01, 1.01),
        yaxis = :log,
    )
    labels = [
        "monienfrac" * L"~b=1/2" * "*",
        "monien" * L"~b=1" * "*",
        "monieneven" * L"~b=2",
        "sparseir",
        "unitspace",
    ]
    shapes = [:circ, :rect, :dtriangle, :diamond, :utriangle]
    ys = [3e-2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.6)
    end
    textcolors = []
    markercolors = []
    for color_i in (2, 3, 4, 5, 1)
        push!(textcolors, colors[1][color_i][end])
        push!(markercolors, colors[1][color_i])
    end
    reverse!(labels)
    reverse!(shapes)
    reverse!(textcolors)
    reverse!(markercolors)
    custom_legend!(
        plegend,
        xmarker = [0.05],
        xlabel = 0.1,
        box_xmin = 0,
        box_xmax = 1,
        labels = labels[1:3],
        shapes = shapes[1:3],
        ys = ys[1:3],
        textcolors = textcolors[1:3],
        markercolors = markercolors[1:3],
        box_excess = 0.6,
        skip_box = false,
    )
    custom_legend!(
        plegend,
        xmarker = [0.55],
        xlabel = 0.6,
        box_xmin = 0,
        box_xmax = 1,
        labels = [labels[4:5]; "*this work"],
        shapes = [shapes[4:5]; :none],
        ys = ys[1:3],
        textcolors = [textcolors[4:5]; :black],
        markercolors = [markercolors[4:5]; :black],
        skip_box = true,
    )
    p = plot(plots..., plegend, layout = @layout [grid(1, length(plots)); _{0.15h}])
    resize_fig!(p, (6, 6.5))
    savefig(p, "images/temperature_imax.pdf")
    return p
end

function plot_discretization_temperature_dependence()
    # compare discretization
    fname = "data/error_discretization_2026-06-12T12:04:06.242.jld2"
    # compare ultraspherical and finite difference
    p = plot()
    p, colors = plot_benchmark(
        p,
        fname,
        true,
        false;
        allowed_quadratures = :all,
        solver_markercycle = (:circ, :utriangle),
        solver_colorpalettes = (:Blues, :Oranges),
        stackup_linecycle = (:solid,),
    )
    annotate!(
        p,
        1.5e-16,
        1.6e-2,
        text(
            "*this work",
            pointsize = 6,
            halign = :left,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    labels = ["finite difference", "ultraspherical*"]
    shapes = [:utriangle, :circ]
    ys = [4.0e-2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.7)
    end
    xs = [3e-16]
    for i = 1:(length(colors[1])-2)
        push!(xs, xs[end] / 0.7)
    end
    textcolors = []
    markercolors = []
    for color_i in (2, 1)
        push!(textcolors, colors[color_i][end])
        push!(markercolors, colors[color_i])
    end
    custom_legend!(
        p,
        xmarker = xs,
        xlabel = 6e-15,
        box_xmin = 1e-16,
        box_xmax = 5e-10,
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
        xticks = 10.0 .^ (-16:4:0),
        xminorgrid = true,
        xminorticks = 1,
    )
    annotate!(
        p,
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
    plot!(p, yminorticks = false, xminorticks = false)
    resize_fig!(p, (6, 6))
    plot_arrow_loglog!(p, [1e-10, 1.5e0], [1e-5, 3e0]; dydx = 8)
    savefig(p, "images/temperature.pdf")
    return p
end
