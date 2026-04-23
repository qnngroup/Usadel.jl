function benchmark_temperature_matsubara_methods(benchmark = true)
    # sweep temperature and get runtime to reach a minimum error of 1e-4 (and 1e-8 for advanced methods)
    tlist = 10.0 .^ range(-3, log10(0.9), 21)
    methods = [:monienfrac, :monien, :monieneven, :unitspace, :expprune, :sparseir]
    # target precision of 1e-12
    # get reference solution with monienfrac + ultraspherical
    pJFNK = JFNKParameters(20, 50)
    N_grid = 512
    N_energy_ref = 35
    pSolverRef = SolverParameters(N_grid, N_energy_ref, pJFNK, :ultraspherical, :monienfrac)

    pStackup = make_stackups()[2]
    println("computing reference solution")
    u_ref, _, converged, _, _, _ =
        solve_usadel_matsubara(tlist, [0.0], 1, pSolverRef, pStackup, false)
    if !converged
        error("FATAL ERROR, DID NOT CONVERGE FOR REFERENCE SOLUTION")
    end
    err_thresholds = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
    N_energy_required = zeros(length(err_thresholds), length(tlist), length(methods))
    time_required = zeros(length(err_thresholds), length(tlist), length(methods))
    for (mi, method) in enumerate(methods)
        println("  testing method $method")
        for (ti, t) in enumerate(tlist)
            println("    t = $t")
            N_energy = 2
            while N_energy < (((method == :unitspace) | (method == :expprune)) ? 400 : 50)
                pSolver = SolverParameters(N_grid, N_energy, pJFNK, :ultraspherical, method)
                u, _, converged, _, _, _ = solve_usadel_matsubara(
                    [t],
                    [0.0],
                    1,
                    pSolver,
                    pStackup,
                    false;
                    allow_unconverged = true,
                )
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
                    tlist_short = [t]
                    qlist_short = [0.0]
                    b = @benchmarkable solve_usadel_matsubara(
                        $tlist_short,
                        $qlist_short,
                        1,
                        $pSolver,
                        $pStackup,
                        false;
                    )
                    for (ei, err_threshold) in enumerate(err_thresholds)
                        if err < err_threshold
                            if N_energy_required[ei, ti, mi] == 0
                                N_energy_required[ei, ti, mi] = N_energy
                                if benchmark
                                    run(b, seconds = 0.5, samples = 100)
                                    result = run(b, seconds = 2, samples = 1000)
                                    time_required[ei, ti, mi] = minimum(result).time / 1e9
                                    display(result)
                                else
                                    time_required[ei, ti, mi] = NaN
                                end
                            end
                        end
                    end
                    if err < minimum(err_thresholds)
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
        err_thresholds,
        tlist,
        methods,
        pSolverRef,
        pStackup,
    )
    return fname, N_energy_required, time_required, err_thresholds, tlist, methods
end

function plot_quadrature_temperature_dependence()
    allowed_err_thresholds = (1e-4,)
    solver_markercycle = (:rect,)
    solver_colorpalettes = (:Blues, :Greens, :Oranges, :Purples, :Reds, :PuRd)
    fname = "data/imaginary_axis_temp_dependence_2026-04-23T13:52:46.303.jld2"
    benchmarked = false
    p = plot()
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
        println(tlist)
        println(N_energy_required)
        for (mi, method) in enumerate(methods)
            for (ei, err_threshold) in enumerate(err_thresholds)
                if !(err_threshold in allowed_err_thresholds)
                    continue
                end
                plot!(
                    p,
                    tlist,
                    (benchmarked ? time_required : N_energy_required)[ei, :, mi],
                    color = ei,
                    palette = colors[(mi-1)%length(colors)+1],
                    markershape = solver_markercycle[(mi-1)%length(solver_markercycle)+1],
                    yaxis = :log,
                    xaxis = :log,
                    label = "$method ($err_threshold)",
                )
            end
        end
    end
    return p
end

function plot_discretization_temperature_dependence()
    # compare discretization
    fname = "data/error_discretization_2026-04-22T18:14:26.657.jld2"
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
        p,
        xmarker = xs,
        xlabel = 6e-15,
        box_xmin = 1e-16,
        box_xmax = 1e-9,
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
    resize_fig!(p, (6, 6))
    plot_arrow_loglog!(p, [1e-10, 1.5e0], [1e-5, 3e0]; dydx = 8)
    savefig(p, "images/temperature.pdf")
    return p
end
