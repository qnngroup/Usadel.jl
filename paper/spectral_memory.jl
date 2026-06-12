function plot_spectral_memory()
    fname = "data/error_discretization_2026-06-12T12:04:06.242.jld2"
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
    plot!(pa, yticks = 10.0 .^ (1:4))
    for p in (pa, pb)
        plot!(p, ylim = (7e0, 1e4), yminorgrid = true)
    end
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
    labels = ["finite difference", "ultraspherical*"]
    shapes = [:utriangle, :circ]
    ys = [3e1]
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
    annotate!(
        pb,
        1e-16,
        9e0,
        text(
            "*this work",
            pointsize = 6,
            halign = :left,
            valign = :bottom,
            color = :black,
            family = "Computer Modern",
        ),
    )
    p = plot(pa, pb, layout = (1, 2))
    plot!(p, legend = false, framestyle = :box)
    resize_fig!(p, (6, 5))
    savefig(p, "images/spectral_memory.pdf")
    return p
end
