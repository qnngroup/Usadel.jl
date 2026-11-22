# benchmark combination of all methods
function benchmark_combined_gendata(benchmark = true)
    tlist = [0.1]
    qlist = [0.2]
    pStackups = [make_stackups()[2]]

    # solver options (20 Newton iterations, 50 Krylov iterations)
    pJFNK = JFNKParameters(20, 50)
    N_angle = 10
    # configurations for reference solutions
    pSolverRef = SolverParameters(512, 30, N_angle, pJFNK, :ultraspherical, :monienfrac)
    # both to achieve accuracy of 1e-4
    # error_combined_2026-10-13T19:11:18.805.jld2
    # for <1e-4 error, pOpt = 6, 4, us, monien; pNaive = 32, 60, fd, unitspace
    #       => 2.42 ms (3.15 MiB); 842 ms (1.89 GiB)
    #       error_combined_2026-10-13T19:11:18.805.jld2
    # for <1e-5 error, pOpt = 9, 5, us, monien; pNaive = 64, 350, fd, unitspace
    #       => 3.90 ms (5.31 MiB); 22.22 s (36.4 GiB)
    #       error_combined_2026-10-13T19:27:09.396.jld2
    # Naive: Ng = 2:128, Ne=20:20:400
    # Opt: Ng = 2:32, Ne=3:12
    optGrid = 2 .^ (2:7)
    optEnergy = 3:20
    naiveGrid = 2 .^ (2:9)
    naiveEnergy = 2 .^ (3:11)
    trials = Array{BenchmarkConfig}(
        undef,
        length(optGrid) * length(optEnergy) + length(naiveGrid) * length(naiveEnergy),
    )
    n = 1
    for N_grid in optGrid
        for N_energy in optEnergy
            pSolver =
                SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monien)
            trials[n] = BenchmarkConfig(:simultaneous, pSolver, 20, false)
            n += 1
        end
    end
    for N_grid in naiveGrid
        for N_energy in naiveEnergy
            pSolver = SolverParameters(
                N_grid,
                N_energy,
                N_angle,
                pJFNK,
                :finitedifference,
                :unitspace,
            )
            trials[n] = BenchmarkConfig(:fixedpoint, pSolver, 10000, false)
            n += 1
        end
    end
    error, performance, gcr_iter, newton_iter =
        run_benchmark(pSolverRef, trials, pStackups, tlist, qlist, benchmark)
    fname = "data/error_combined_$(Dates.now()).jld2"
    jldsave(
        fname;
        pSolverRef,
        trials,
        pStackups,
        tlist,
        qlist,
        error,
        performance,
        gcr_iter,
        newton_iter,
    )
    return fname, error, performance
end

function plot_combined()
    fname = "data/error_combined_2026-11-02T16:13:12.649.jld2"
    markercycle = (:circ, :utriangle)
    colorpalettes = (:Blues, :Oranges)
    allowed_temps = (0.1,)
    p = plot()
    local colors
    jldopen(fname, "r") do file
        trials = file["trials"]
        pStackups = file["pStackups"]
        tlist = file["tlist"]
        qlist = file["qlist"]
        error = file["error"]
        performance = file["performance"]
        N = max(Int(ceil(length(tlist) * 1.7)), 3)
        colors = [palette(cgrad(p), N)[(end-length(tlist)):end] for p in colorpalettes]
        sweeps = Dict()
        all_keys = Vector{Any}(undef, 0)
        sweep_key = Vector{Any}(undef, 0)
        for trial in trials
            key = hash_trial(trial)
            if haskey(sweeps, key)
                push!(sweeps[key], trial.pSolver)
            else
                sweeps[key] = [trial.pSolver]
                push!(sweep_key, key)
            end
            push!(all_keys, key)
        end
        for (istack, pStackup) in enumerate(pStackups)
            for (ti, t) in enumerate(tlist)
                for (qi, q) in enumerate(qlist)
                    error_time_pairs = Dict(key => [] for key in keys(sweeps))
                    # only show the best performing across all trials
                    for (isolve, trial) in enumerate(trials)
                        if isnothing(performance[istack, isolve, ti])
                            println(
                                "WARNING: plot_combined requires a solution with benchmarked results",
                            )
                            continue
                        end
                        key = all_keys[isolve]
                        err = error[istack, isolve, ti, qi]
                        perf = median(performance[istack, isolve, ti]).time / 1e9
                        push!(error_time_pairs[key], (err, perf))
                    end
                    # take all points that are best in either time or error
                    for i = 1:length(sweeps)
                        new_errors = Vector{Float64}(undef, 0)
                        new_times = Vector{Float64}(undef, 0)
                        # sort by runtime
                        sort!(error_time_pairs[sweep_key[i]], by = x -> x[2])
                        for pair in error_time_pairs[sweep_key[i]]
                            if any(
                                (pair_other[1] < pair[1]) & (pair_other[2] < pair[2]) for
                                pair_other in error_time_pairs[sweep_key[i]]
                            )
                                continue
                            end
                            push!(new_errors, pair[1])
                            push!(new_times, pair[2])
                        end
                        plot!(
                            p,
                            new_errors,
                            new_times,
                            color = ti,
                            palette = colors[(i-1)%length(colors)+1],
                            markershape = markercycle[(i-1)%length(markercycle)+1],
                            xaxis = :log,
                            yaxis = :log,
                            xticks = 10.0 .^ (-16:4:0),
                            yticks = 10.0 .^ (-3:1:4),
                        )
                    end
                end
            end
        end
        return ylabel!(p, "runtime [s]")
    end
    plot!(p, legend = false)
    plot!(p, title = "")
    plot!(p, xlabel = "relative error")
    plot!(
        p,
        framestyle = :box,
        yminorgrid = true,
        xticks = 10.0 .^ (-16:2:0),
        xminorgrid = true,
        xminorticks = 1,
    )
    labels = [
        "fixed-point\nfinite-difference\nunitspace",
        "simultaneous\nultraspherical\nmonien",
    ]
    shapes = [:utriangle, :circ]
    ys = [1e2]
    for i = 1:(length(shapes)-1)
        push!(ys, ys[end] * 0.1)
    end
    textcolors = []
    markercolors = []
    for color_i in (2, 1)
        push!(textcolors, colors[color_i][2])
        push!(markercolors, colors[color_i][1])
    end
    custom_legend!(
        p,
        xmarker = 5e-10,
        xlabel = 1e-9,
        box_xmin = 2e-10,
        box_xmax = 3e-7,
        box_excess = 0.3,
        labels = labels,
        shapes = shapes,
        ys = ys,
        textcolors = textcolors,
        markercolors = markercolors,
    )
    resize_fig!(p, (6, 5))
    savefig(p, "images/benchmark_combined.pdf")
    return p
end
