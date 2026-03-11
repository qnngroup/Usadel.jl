function plot_matsubara_method_comparison()
    fname = "data/quadrature_method_2026-01-05T18:09:36.370.jld2"
    # pick out nice colors
    colors = [palette(cgrad(p), 7)[end-2] for p in (:Oranges, :PuRd, :Blues, :Purples)]
    p = plot_matsubara_method_comparison(
        fname;
        markercycle = (:utriangle, :rect, :diamond, :dtriangle, :star, :circ),
        colorcycle = (colors[1], :black, colors[2], colors[4], :black, colors[3]),
        allowed_methods = (:monienfrac, :monieneven, :sparseir, :unitspace),
        layout = @layout[a{0.45w} b{0.55w}],
    )
    plot!(p, title = "", suptitle = "", legend = false)
    annotate!(
        p[1],
        14,
        2e-3,
        text(
            "monienfrac",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[3],
            family = "Computer Modern",
        ),
    )
    plot!(p[1], [11], [2e-3], markershape = :circ, color = colors[3])
    annotate!(
        p[1],
        7,
        2e-4,
        text(
            "monieneven",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[4],
            family = "Computer Modern",
        ),
    )
    plot!(p[1], [4], [2e-4], markershape = :dtriangle, color = colors[4])
    annotate!(
        p[1],
        12,
        2e0,
        text(
            "sparseir",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[2],
            family = "Computer Modern",
        ),
    )
    plot!(p[1], [9], [2e0], markershape = :diamond, color = colors[2])
    annotate!(
        p[1],
        14,
        2e-6,
        text(
            "unitspace",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[1],
            family = "Computer Modern",
        ),
    )
    plot!(p[1], [11], [2e-6], markershape = :utriangle, color = colors[1])
    annotate!(
        p[1],
        1,
        5e1,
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
        p[2],
        1,
        5e1,
        text(
            L"\textbf{(b)}",
            pointsize = 10,
            halign = :left,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    plot!(p[1], ylabel = "time [s]")
    plot!(p[2], ylabel = "")
    plot!(p[2], left_margin = -5mm)
    plot!(p, titlefontsize = 7)
    plot!(p, ylim = (1e-8, 1e2), yticks = 10.0 .^ collect(-8:2:2))
    plot!(p, xlim = (-2, 32), xticks = 0:5:30)
    plot!(p[2], yticks = (10.0 .^ (-8:2:2), repeat([""], 6)))
    resize_fig!(p, (6, 6))
    savefig(p, "images/quadrature_setup.pdf")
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
    annotate!(
        pb,
        1e-14,
        3e1,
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
        pb,
        [1e-15],
        [3e1],
        markershape = :utriangle,
        markersize = 3,
        color = colors[2][[2]],
    )
    annotate!(
        pb,
        1e-14,
        1.6e1,
        text(
            "ultraspherical",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    plot!(pb, [1e-15], [1.6e1], markershape = :circ, markersize = 3, color = colors[1][[2]])
    p = plot(pa, pb, layout = (1, 2))
    plot!(p, legend = false, framestyle = :box)
    plot!(p, yminorgrid = true, ylim = (1e1, 1e4))
    resize_fig!(p, (6, 5))
    savefig(p, "images/spectral_memory.pdf")
    return p
end

function plot_monien_methods()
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
        allowed_quadratures = (:monienfrac, :monien, :monieneven, :sparseir),
        allowed_temps = (0.1,),
        solver_markercycle = (:circ, :rect, :dtriangle, :utriangle, :star, :diamond),
        solver_colorpalettes = (:Blues, :Greens, :Purples, :Oranges, :Reds, :PuRd),
        stackup_linecycle = (:solid,),
    )
    plot!(p, title = "")
    plot!(p, xlabel = "relative error")
    plot!(
        p,
        framestyle = :box,
        yminorgrid = true,
        xlim = (1e-17, 1e1),
        xticks = 10.0 .^ (-16:8:0),
        xminorgrid = true,
        xminorticks = 1,
    )
    annotate!(
        p,
        5e-14,
        1.2e-1,
        text(
            L"a=\frac{3}{2},b=\frac{1}{2}",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [1e-14], [1.2e-1], markershape = :circ, markersize = 3, color = colors[1][2])
    annotate!(
        p,
        5e-10,
        5e-2,
        text(
            L"a=2,b=1",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[2][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [1e-10], [5e-2], markershape = :rect, markersize = 3, color = colors[2][2])
    annotate!(
        p,
        5e-6,
        2e0,
        text(
            L"a=b=2",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[3][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [1e-6], [2e0], markershape = :dtriangle, markersize = 3, color = colors[3][2])
    annotate!(
        p,
        5e-11,
        4e0,
        text(
            "sparseir",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[6][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [1e-11], [4e0], markershape = :diamond, markersize = 3, color = colors[6][2])
    plot!(p, ylim = (2e-2, 1e1))
    resize_fig!(p, (6, 5))
    savefig(p, "images/monien_ab.pdf")
    return p
end
