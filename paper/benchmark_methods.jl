function theta_to_coeffs!(
    theta::AbstractArray{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    for layer = 1:pStackup.num_layer
        theta_layer = theta[:, layer]
        Usadel.chebyshev_coeffs!(theta_layer, pSolver.dct_g2c)
        theta[:, layer] = theta_layer
    end
end

struct BenchmarkConfig
    method::Symbol
    pSolver::SolverParameters
    N_iter_cutoff::Int
    allow_unconverged::Bool
end

function run_benchmark(
    pSolverRef::SolverParameters,
    trials::Array{BenchmarkConfig},
    pStackups::Array{StackupParameters},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    benchmark::Bool,
)::Tuple{Array{Float64},Array{Any},Array{Float64},Array{Float64}}
    err = zeros(length(pStackups), length(trials), length(tlist), length(qlist))
    all_gcr_iter = zeros(Int64, length(pStackups), length(trials), length(tlist))
    all_newton_iter = zeros(Int64, length(pStackups), length(trials), length(tlist))
    performance = Array{Any}(nothing, length(pStackups), length(trials), length(tlist))
    if !pSolverRef.use_spectral
        error("non-spectral method for reference solution not implemented yet")
    end
    for (istack, pStackup) in enumerate(pStackups)
        # compute reference solution
        println("computing benchmark for stackup $(istack)/$(length(pStackups))")
        u_ref, _, _, converged, _, _ =
            solve_usadel_matsubara(tlist, qlist, 20, pSolverRef, pStackup, false)
        if !converged
            error("FATAL ERROR, DID NOT CONVERGE FOR REFERENCE SOLUTION")
        end
        for (isolve, trial) in enumerate(trials)
            if trial.method == :simultaneous
                method = solve_usadel_matsubara
                # uhat, qtilde, q_steps, converged, gcr_iter, newton_err = solve_usadel_matsubara(
            elseif trial.method == :fixedpoint
                method = Usadel.solve_usadel_matsubara_fixed_point
                # uhat, converged, gcr_iter, newton_err = Usadel.solve_usadel_matsubara_fixed_point(
            elseif trial.method == :nestednewton
                method = Usadel.solve_usadel_matsubara_nested_newton
                # uhat, converged, gcr_iter, newton_err = Usadel.solve_usadel_matsubara_nested_newton(
            else
                error("unknown trial.method $(trial.method)")
            end
            pSolver = trial.pSolver
            N_iter_cutoff = trial.N_iter_cutoff
            allow_unconverged = trial.allow_unconverged
            # compute trial solution
            println("    solving once to get solution")
            println("    N_grid = $(pSolver.N_grid), N_energy = $(pSolver.N_energy)")
            println("    sum_type = $(pSolver.sum_type)")
            println("    spectral = $(pSolver.use_spectral)")
            println("    method = $(trial.method)")
            # compute err by comparing Theta(omega_0)
            println("      computing err")
            for (ti, t) in enumerate(tlist)
                tlist_short = [t]
                gcr_iter = nothing
                newton_err = nothing
                try
                    println("calling method $method")
                    if trial.method == :nestednewton
                        result = method(
                            tlist_short,
                            qlist,
                            pSolver,
                            pStackup,
                            false;
                            allow_unconverged = allow_unconverged,
                            suppress_warning = allow_unconverged,
                        )
                    else
                        result = method(
                            tlist_short,
                            qlist,
                            N_iter_cutoff,
                            pSolver,
                            pStackup,
                            false;
                            allow_unconverged = allow_unconverged,
                            suppress_warning = allow_unconverged,
                        )
                    end
                    u = result[1]
                    converged = result[end-2]
                    gcr_iter = result[end-1]
                    newton_err = result[end]
                    println(result[2:end])
                    println(converged)
                    println(gcr_iter)
                    println(newton_err)
                    for (qi, q) in enumerate(qlist)
                        _, _, theta_ref, _ =
                            split_uhat(u_ref[:, ti, qi], pSolverRef, pStackup)
                        _, _, theta, _ = split_uhat(u[:, 1, qi], pSolver, pStackup)
                        # only compare first Matsubara frequency
                        theta_ref = theta_ref[:, 1, :]
                        theta = theta[:, 1, :]
                        norm_ref = 0
                        theta_to_coeffs!(theta_ref, pSolverRef, pStackup)
                        if pSolver.use_spectral
                            # compare coefficients
                            theta_to_coeffs!(theta, pSolver, pStackup)
                            for layer = 1:pStackup.num_layer
                                err[istack, isolve, ti, qi] += norm(
                                    theta_ref[:, layer] - vcat(
                                        theta[:, layer],
                                        zeros(pSolverRef.N_grid - pSolver.N_grid),
                                    ),
                                    2,
                                )
                                norm_ref += norm(theta_ref[1:pSolver.N_grid, layer], 2)
                            end
                        else
                            # interpolate reference onto grid by directly evaluating Chebyshev expansion of reference
                            x_fd = collect(range(-1, 1, pSolver.N_grid))
                            for layer = 1:pStackup.num_layer
                                interp_ref =
                                    Usadel.chebyshev_interp(theta_ref[:, layer], x_fd)
                                err[istack, isolve, ti, qi] +=
                                    norm(interp_ref - theta[:, layer], 2)
                                norm_ref += norm(interp_ref, 2)
                            end
                        end
                        if norm_ref < 1e-20
                            err[istack, isolve, ti, qi] = NaN
                        else
                            err[istack, isolve, ti, qi] /= norm_ref
                        end
                    end
                    if trial.method == :fixedpoint
                        gcr_iter = sum(sum.(sum(gcr_iter)))
                        newton_err = sum(sum.(length.(newton_err[1, :]) .- 1))
                    else
                        gcr_iter = sum(sum.(gcr_iter))
                        newton_err = sum(length.(newton_err[1, :]) .- 1)
                    end
                    all_gcr_iter[istack, isolve, ti] = gcr_iter
                    all_newton_iter[istack, isolve, ti] = newton_err
                catch e
                    if (e isa CompositeException) | (e isa TaskFailedException)
                        if (e isa CompositeException)
                            if !any(ei isa TaskFailedException for ei in e.exceptions)
                                println("unknown exception, rethrowing")
                                rethrow(e)
                            end
                        end
                        println("      FAILED TO CONVERGE for t=$t")
                        err[istack, isolve, ti, :] .= NaN
                        performance[istack, isolve, :] .= nothing
                        all_gcr_iter[istack, isolve, ti] = NaN
                        all_newton_iter[istack, isolve, ti] = NaN
                    else
                        println("unknown exception, rethrowing")
                        rethrow(e)
                    end
                end
                if length(qlist) > 1
                    err_q = err[istack, isolve, ti, :]
                    println("      maximum err (t=$t) $(maximum(err_q))")
                    println("      minimum err (t=$t) $(minimum(err_q))")
                else
                    println("      err (t=$t) $(err[istack, isolve, ti, 1])")
                end
                if !isnothing(gcr_iter)
                    println("      gcr iter    (t=$t) $(all_gcr_iter[istack, isolve, ti])")
                    println(
                        "      newton iter (t=$t) $(all_newton_iter[istack, isolve, ti])",
                    )
                end
            end
            # benchmark
            if benchmark
                println("      benchmarking")
                for (ti, t) in enumerate(tlist)
                    tlist_short = [t]
                    if isnan(err[istack, isolve, ti, 1])
                        continue
                    end
                    performance[istack, isolve, ti] = @benchmark method(
                        $tlist_short,
                        $qlist,
                        $N_iter_cutoff,
                        $pSolver,
                        $pStackup,
                        false,
                        allow_unconverged = $allow_unconverged,
                        suppress_warning = $allow_unconverged,
                        skip_qstepping = true,
                    )
                    display(performance[istack, isolve, ti])
                end
            end
        end
    end
    return err, performance, all_gcr_iter, all_newton_iter
end

function compare_discretization(
    pStackups,
    tlist,
    qlist,
    N_energy,
    N_angle,
    lgN_max_US,
    lgN_max_FD,
    quadrature,
    benchmark,
)
    # grid discretization sweep
    N_grid_US = 2 .^ (2:1:lgN_max_US)
    N_grid_FD = 2 .^ (2:1:lgN_max_FD)
    # solver options
    # solver options (20 Newton iterations, 50 Krylov iterations)
    pJFNK = JFNKParameters(20, 50)
    # configurations for reference solutions
    pSolverRef = SolverParameters(
        2 * N_grid_US[end],
        N_energy,
        N_angle,
        pJFNK,
        :ultraspherical,
        quadrature,
    )
    # generate solver trials
    trials = Array{BenchmarkConfig}(undef, length(N_grid_US) + length(N_grid_FD))
    n = 1
    N_list = [N_grid_US; N_grid_FD]
    disc_list = [
        repeat([:ultraspherical], length(N_grid_US));
        repeat([:finitedifference], length(N_grid_FD))
    ]
    for (N, discretization) in zip(N_list, disc_list)
        pSolver = SolverParameters(N, N_energy, N_angle, pJFNK, discretization, quadrature)
        trials[n] = BenchmarkConfig(:simultaneous, pSolver, 20, false)
        n += 1
    end
    error, performance, gcr_iter, newton_iter =
        run_benchmark(pSolverRef, trials, pStackups, tlist, qlist, benchmark)
    fname = "data/error_discretization_$(Dates.now()).jld2"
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

function compare_quadrature(
    pStackups,
    tlist,
    qlist,
    N_grid,
    N_angle,
    N_energy_max,
    N_energy_ref,
    discretization,
    benchmark,
)
    # energy discretization sweep
    log2_max = log2(N_energy_max)
    methods = [:monienfrac, :monien, :monieneven, :unitspace, :expprune, :sparseir]
    N_energy_list = unique(Int.(round.(2 .^ range(1, log2_max, 10))))
    # solver options (20 Newton iterations, 50 Krylov iterations)
    pJFNK = JFNKParameters(20, 50)
    # configurations for reference solutions
    pSolverRef =
        SolverParameters(N_grid, N_energy_ref, N_angle, pJFNK, discretization, :monienfrac)
    # generate solver trials
    trials = Array{BenchmarkConfig}(undef, length(N_energy_list) * length(methods))
    n = 1
    for N in N_energy_list
        for method in methods
            N_e = N
            # expprune/sparseir need different N_energy_list
            if method == :expprune
                N_e *= 2
            elseif method == :unitspace
                N_e *= 3
            end
            pSolver = SolverParameters(N_grid, N_e, N_angle, pJFNK, discretization, method)
            trials[n] = BenchmarkConfig(:simultaneous, pSolver, 20, false)
            n += 1
        end
    end
    error, performance, gcr_iter, newton_iter =
        run_benchmark(pSolverRef, trials, pStackups, tlist, qlist, benchmark)
    fname = "data/error_quadrature_$(Dates.now()).jld2"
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

function compare_iteration(
    pStackups,
    tlist,
    qlist,
    N_grid,
    N_energy,
    N_angle,
    discretization,
    quadrature,
    benchmark,
)
    pJFNKRef = JFNKParameters(20, 50)
    pSolverRef =
        SolverParameters(N_grid, N_energy, N_angle, pJFNKRef, discretization, quadrature)
    methods = [:simultaneous, :nestednewton, :fixedpoint]
    iterations = zeros(3)
    # first solve with reference to get number of newton iterations
    for pStackup in pStackups
        println("solving once with simultaneous to determine number of iterations")
        _, _, _, _, _, newton_err =
            solve_usadel_matsubara(tlist, qlist, 1, pSolverRef, pStackup, false)
        iterations[1] = max(iterations[1], maximum(length.(newton_err))-1)
        println("solving once with nested newton to determine number of iterations")
        # solve once with fixed point
        _, _, _, newton_err = Usadel.solve_usadel_matsubara_nested_newton(
            tlist,
            qlist,
            pSolverRef,
            pStackup,
            false,
        )
        iterations[2] = max(iterations[2], maximum(length.(newton_err))-1)
        println("solving once with fixed point to determine number of iterations")
        # solve once with fixed point
        _, _, _, newton_err = Usadel.solve_usadel_matsubara_fixed_point(
            tlist,
            qlist,
            10000,
            pSolverRef,
            pStackup,
            false,
        )
        iterations[3] = max(iterations[3], maximum(length.(newton_err))-1)
    end
    trials = Vector{BenchmarkConfig}()
    for (mi, method) in enumerate(methods)
        for N_iter_limit in iterations[mi, :]
            if method == :fixedpoint
                N_iter_list =
                    unique(Int.(round.(10.0 .^ range(0, log10(N_iter_limit), 10))))
            else
                N_iter_list = 1:N_iter_limit
            end
            for N_iter in N_iter_list
                if method == :fixedpoint
                    pJFNK = JFNKParameters(20, 50)
                else
                    pNewton = IterativeParameters(
                        pJFNKRef.pNewton.err_rel,
                        pJFNKRef.pNewton.err_abs,
                        N_iter,
                    )
                    pJFNK = JFNKParameters(pNewton, pJFNKRef.pGCR, true)
                end
                pSolver = SolverParameters(
                    N_grid,
                    N_energy,
                    N_angle,
                    pJFNK,
                    discretization,
                    quadrature,
                )
                push!(
                    trials,
                    BenchmarkConfig(
                        method,
                        pSolver,
                        method == :fixedpoint ? N_iter : 20,
                        true,
                    ),
                )
            end
        end
    end
    print([t.method for t in trials])
    println("starting benchmark")
    error, performance, gcr_iter, newton_iter =
        run_benchmark(pSolverRef, trials, pStackups, tlist, qlist, benchmark)
    fname = "data/error_iteration_$(Dates.now()).jld2"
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

function benchmark_fixed_point_vs_simultaneous(
    pStackups,
    tlist,
    qlist,
    N_grid,
    N_energy,
    N_angle,
    quadrature,
    discretization,
    benchmark,
)
    # solver options (20 Newton iterations, 50 Krylov iterations)
    pJFNK = JFNKParameters(20, 50)
    # configurations for reference solutions
    pSolver = SolverParameters(N_grid, N_energy, N_angle, pJFNK, discretization, quadrature)

    fnames = []
    for pStackup in pStackups
        # compute reference uhat, allowing solver to converge
        println("solving reference simultaneously")
        uhat_ref, _, _, converged, _, newton_err = solve_usadel_matsubara(
            tlist,
            qlist,
            1,
            pSolver,
            pStackup,
            false;
            allow_unconverged = false,
        )

        error_simultaneous = zeros(maximum(length.(newton_err) .- 1), length(tlist))
        time_simultaneous = zeros(size(error_simultaneous))

        # use newton/simultaneous method, but don't require solver to converge, and limit
        # number of allowed newton iterations.
        for (ti, t) in enumerate(tlist)
            N_newton_list = 1:(length(newton_err[ti, 1])-1)
            for (n, N_newton) in enumerate(N_newton_list)
                pNewton_cutoff = IterativeParameters(
                    pJFNK.pNewton.err_rel,
                    pJFNK.pNewton.err_abs,
                    N_newton,
                )
                pJFNK_cutoff = JFNKParameters(pNewton_cutoff, pJFNK.pGCR, true)
                pSolver_cutoff = SolverParameters(
                    N_grid,
                    N_energy,
                    N_angle,
                    pJFNK_cutoff,
                    discretization,
                    quadrature,
                )
                uhat_cutoff, _, _, _, _, _ = solve_usadel_matsubara(
                    [t],
                    qlist,
                    1,
                    pSolver_cutoff,
                    pStackup,
                    false;
                    allow_unconverged = true,
                    suppress_warning = true,
                )
                error_simultaneous[n, ti] =
                    norm(uhat_cutoff[:, 1, :] - uhat_ref[:, ti, :], 2)
                println("    err (N=$N_newton, t=$t)\t\t$(error_simultaneous[n, ti])")
                if benchmark
                    tlist_short = [t]
                    b = @benchmarkable solve_usadel_matsubara(
                        $tlist_short,
                        $qlist,
                        1,
                        $pSolver_cutoff,
                        $pStackup,
                        false;
                        allow_unconverged = true,
                        suppress_warning = true,
                        skip_qstepping = true,
                    )
                    run(b, seconds = 1, samples = 1000)
                    result = run(b, seconds = 2, samples = 1000)
                    time_simultaneous[n, ti] = minimum(result).time / 1e9
                    println("    time (N=$N_newton, t=$t)\t\t$(time_simultaneous[n, ti])")
                end
            end
        end

        println(
            "solving reference with fixed point method to determine iterations required for convergence",
        )
        # solve once with fixed point
        _, _, _, newton_err = Usadel.solve_usadel_matsubara_fixed_point(
            tlist,
            qlist,
            10000,
            pSolver,
            pStackup,
            false,
        )

        N_fp_samples = 10
        error_fixed_point = zeros(N_fp_samples, length(tlist))
        time_fixed_point = similar(error_fixed_point)

        # use fixed point solver, limit the number of iterations
        for (ti, t) in enumerate(tlist)
            max_fixed_point = length(newton_err[ti, 1])-1
            N_fixed_point_list =
                unique(Int.(round.(10.0 .^ range(0, log10(max_fixed_point), 10))))
            for (n, N_fixed_point) in enumerate(N_fixed_point_list)
                uhat_cutoff, _, _, _ = Usadel.solve_usadel_matsubara_fixed_point(
                    [t],
                    qlist,
                    N_fixed_point,
                    pSolver,
                    pStackup,
                    false;
                    allow_unconverged = true,
                    suppress_warning = true,
                )
                error_fixed_point[n, ti] =
                    norm(uhat_cutoff[:, 1, :] - uhat_ref[:, ti, :], 2)
                println("    err (N=$N_fixed_point, t=$t)\t\t$(error_fixed_point[n, ti])")
                if benchmark
                    tlist_short = [t]
                    b = @benchmarkable Usadel.solve_usadel_matsubara_fixed_point(
                        $tlist_short,
                        $qlist,
                        $N_fixed_point,
                        $pSolver,
                        $pStackup,
                        false;
                        allow_unconverged = true,
                        suppress_warning = true,
                    )
                    run(b, seconds = 1, samples = 1000)
                    result = run(b, seconds = 2, samples = 1000)
                    time_fixed_point[n, ti] = minimum(result).time / 1e9
                    println(
                        "    time (N=$N_fixed_point, t=$t)\t\t$(time_fixed_point[n, ti])",
                    )
                end
            end
        end
        # nested newton method
        _, _, _, newton_err = Usadel.solve_usadel_matsubara_nested_newton(
            tlist,
            qlist,
            pSolver,
            pStackup,
            false;
            allow_unconverged = false,
        )

        error_nested = zeros(maximum(length.(newton_err) .- 1), length(tlist))
        time_nested = zeros(size(error_nested))
        for (ti, t) in enumerate(tlist)
            N_newton_list = 1:(length(newton_err[ti, 1])-1)
            for (n, N_newton) in enumerate(N_newton_list)
                pNewton_cutoff = IterativeParameters(
                    pJFNK.pNewton.err_rel,
                    pJFNK.pNewton.err_abs,
                    N_newton,
                )
                pJFNK_cutoff = JFNKParameters(pNewton_cutoff, pJFNK.pGCR, true)
                pSolver_cutoff = SolverParameters(
                    N_grid,
                    N_energy,
                    N_angle,
                    pJFNK_cutoff,
                    discretization,
                    quadrature,
                )
                uhat_cutoff, _, _, _ = Usadel.solve_usadel_matsubara_nested_newton(
                    [t],
                    qlist,
                    pSolver_cutoff,
                    pStackup,
                    false;
                    allow_unconverged = true,
                    suppress_warning = true,
                )
                error_nested[n, ti] = norm(uhat_cutoff[:, 1, :] - uhat_ref[:, ti, :], 2)
                println("    err (N=$N_newton, t=$t)\t\t$(error_nested[n, ti])")
                if benchmark
                    tlist_short = [t]
                    b = @benchmarkable Usadel.solve_usadel_matsubara_nested_newton(
                        $tlist_short,
                        $qlist,
                        $pSolver_cutoff,
                        $pStackup,
                        false;
                        allow_unconverged = true,
                        suppress_warning = true,
                    )
                    run(b, seconds = 1, samples = 1000)
                    result = run(b, seconds = 2, samples = 1000)
                    time_nested[n, ti] = minimum(result).time / 1e9
                    println("    time (N=$N_newton, t=$t)\t\t$(time_nested[n, ti])")
                end
            end
        end

        fname = "data/fixed_point_vs_simultaneous_$(Dates.now()).jld2"
        jldsave(
            fname;
            pSolver,
            pStackup,
            tlist,
            qlist,
            error_simultaneous,
            error_fixed_point,
            error_nested,
            time_simultaneous,
            time_fixed_point,
            time_nested,
        )
        push!(fnames, fname)
    end
    return fnames
end

function hash_trial(trial)
    spectral = trial.pSolver.use_spectral
    simultaneous =
        return (spectral, trial.pSolver.sum_type, trial.method == solve_usadel_matsubara)
end

function all_equal(v)
    return all(y -> y == v[1], v)
end

function plot_benchmark(
    p,
    fname,
    benchmarked,
    vs_memory;
    allowed_stackups = :all,
    allowed_quadratures = :all,
    allowed_temps = :all,
    solver_markercycle = (:rect,),
    solver_colorpalettes = (:Blues, :Greens, :Oranges, :Purples, :Reds, :PuRd),
    stackup_linecycle = (:solid, :dash),
)
    if vs_memory
        p2 = plot()
    end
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
        # first get the various different configurations we want to group together
        # based on use_spectral and quadrature rule type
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
            if allowed_stackups != :all
                if !(istack in allowed_stackups)
                    continue
                end
            end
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
                        label_disc = (sweep_key[i][1] ? "US " : "FD ")
                        if !isgridsweep[sweep_key[i]]
                            label_disc =
                                label_disc * "(Ng=$(sweeps[sweep_key[i]][1].N_grid)) "
                        end
                        label_sum = string(sweep_key[i][2]) * " "
                        if isgridsweep[sweep_key[i]]
                            label_sum =
                                label_sum * "(Ne=$(sweeps[sweep_key[i]][1].N_energy)) "
                        end
                        plot!(
                            p,
                            errors[sweep_key[i]],
                            benchmarked ? time[sweep_key[i]] : size[sweep_key[i]],
                            color = ti,
                            linestyle = stackup_linecycle[(istack-1)%length(
                                stackup_linecycle,
                            )+1],
                            palette = colors[(i-1)%length(colors)+1],
                            markershape = solver_markercycle[(i-1)%length(
                                solver_markercycle,
                            )+1],
                            xaxis = :log,
                            yaxis = :log,
                            xticks = 10.0 .^ (-16:4:0),
                            yticks = 10.0 .^ (-3:1:4),
                            label = label_disc * label_sum * "t = $t",
                        )
                        if vs_memory
                            plot!(
                                p2,
                                errors[sweep_key[i]],
                                memory[sweep_key[i]],
                                color = ti,
                                linestyle = stackup_linecycle[(istack-1)%length(
                                    stackup_linecycle,
                                )+1],
                                palette = colors[(i-1)%length(colors)+1],
                                markershape = solver_markercycle[(i-1)%length(
                                    solver_markercycle,
                                )+1],
                                xaxis = :log,
                                yaxis = :log,
                                xticks = 10.0 .^ (-16:4:0),
                                yticks = 10.0 .^ (1:1:6),
                                label = label_disc * label_sum * "t = $t",
                            )
                        end
                    end
                end
            end
        end
        if benchmarked
            ylabel!(p, "runtime [s]")
            if vs_memory
                ylabel!(p2, "allocations [MiB]")
            end
        else
            if all(values(isgridsweep))
                ylabel!(p, L"N_{\rm grid}")
            else
                ylabel!(p, L"N_{\rm energy}")
            end
        end
    end
    xlabel!(p, "error")
    plot!(p, legend = false)
    if vs_memory
        xlabel!(p2, "error")
        plot!(p2, legend = false)
        p3 = plot(p, p2, layout = (2, 1))
    else
        p3 = p
    end
    plot!(p3, title = fname)
    return p3, colors
end

function plot_fixed_point_vs_simultaneous(
    fname;
    markercycle = (:circ, :utriangle, :diamond),
    colorpalettes = (:Blues, :Oranges, :PuRd),
    allowed_temps = (0.01, 0.1, 0.5),
)
    p = plot()
    local colors
    jldopen(fname, "r") do file
        time_simultaneous = file["time_simultaneous"]
        error_simultaneous = file["error_simultaneous"]
        time_fixed_point = file["time_fixed_point"]
        error_fixed_point = file["error_fixed_point"]
        time_nested = file["time_nested"]
        error_nested = file["error_nested"]
        tlist = file["tlist"]
        N = max(Int(ceil(length(tlist) * 1.7)), 3)
        colors = [palette(cgrad(p), N)[(end-length(tlist)):end] for p in colorpalettes]
        for (ti, t) in enumerate(tlist)
            if !(t in allowed_temps)
                continue
            end
            plot!(
                p,
                error_simultaneous[:, ti],
                time_simultaneous[:, ti],
                label = "simultaneous",
                markershape = markercycle[1+(0%length(markercycle))],
                color = ti,
                palette = colors[1+(0%length(colors))],
            )
            plot!(
                p,
                error_fixed_point[:, ti],
                time_fixed_point[:, ti],
                label = "fixed point",
                markershape = markercycle[1+(1%length(markercycle))],
                color = ti,
                palette = colors[1+(1%length(colors))],
            )
            plot!(
                p,
                error_nested[:, ti],
                time_nested[:, ti],
                label = "nested",
                markershape = markercycle[1+(2%length(markercycle))],
                color = ti,
                palette = colors[1+(2%length(colors))],
            )
        end
        xmin = max(minimum(error_simultaneous), 1e-16)
        xmax = max(maximum(error_simultaneous), maximum(error_fixed_point)) * 10
        plot!(p, yaxis = :log, xaxis = :log)
        xlims = [f(l) for (f, l) in zip((floor, ceil), log10.([xmin, xmax]))]
        plot!(p, ylabel = "runtime [s]")
        plot!(p, xlabel = "relative error")
        plot!(p, yminorgrid = true, yminorticks = 10)
        plot!(p, framestyle = :box)
        return plot!(p, title = fname)
    end
    return p, colors
end
