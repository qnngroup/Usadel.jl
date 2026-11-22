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

function plot_combined(
    fname;
    markercycle = (:circ, :utriangle),
    colorpalettes = (:Blues, :Oranges),
    allowed_temps = (0.1,),
)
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
        return colors =
            [palette(cgrad(p), N)[(end-length(tlist)):end] for p in colorpalettes]
    end
end
