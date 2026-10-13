# benchmark combination of all methods
function benchmark_combined_gendata(benchmark = true)
    tlist = [0.1]
    qlist = [0.2]
    pStackup = make_stackups()[2]

    # solver options (20 Newton iterations, 50 Krylov iterations)
    pJFNK = JFNKParameters(20, 50)
    # configurations for reference solutions
    pSolverRef = SolverParameters(512, 30, 10, pJFNK, :ultraspherical, :monienfrac)
    println("computing reference solution")
    uhat_ref, _, _, _, _, _ =
        solve_usadel_matsubara(tlist, qlist, 1, pSolverRef, pStackup, false)
    # both to achieve accuracy of 1e-4
    # error_combined_2026-10-13T19:11:18.805.jld2
    # for <1e-4 error, pOpt = 6, 4, us, monien; pNaive = 32, 60, fd, unitspace
    #       => 2.42 ms (3.15 MiB); 842 ms (1.89 GiB)
    #       error_combined_2026-10-13T19:11:18.805.jld2
    # for <1e-5 error, pOpt = 9, 5, us, monien; pNaive = 64, 350, fd, unitspace
    #       => 3.90 ms (5.31 MiB); 22.22 s (36.4 GiB)
    #       error_combined_2026-10-13T19:27:09.396.jld2
    pSolverOpt = SolverParameters(9, 5, 10, pJFNK, :ultraspherical, :monien)
    pSolverNaive = SolverParameters(64, 350, 10, pJFNK, :finitedifference, :unitspace)
    N_iter_max = 100000
    error_naive = zeros(length(tlist))
    perf_naive = Array{Any}(nothing, length(tlist))
    error_opt = zeros(length(tlist))
    perf_opt = Array{Any}(nothing, length(tlist))
    for (method, name, pSolver) in zip(
        (Usadel.solve_usadel_matsubara_fixed_point, solve_usadel_matsubara),
        (:naive, :opt),
        (pSolverNaive, pSolverOpt),
    )
        for (ti, t) in enumerate(tlist)
            println("  t=$t, solving $name")
            result = method(
                [t],
                qlist,
                name == :naive ? N_iter_max : 1,
                pSolver,
                pStackup,
                false,
            )
            uhat = result[1]
            error = 0
            norm_ref = 0
            _, _, theta_ref, _ = split_uhat(uhat_ref[:, ti, 1], pSolverRef, pStackup)
            _, _, theta, _ = split_uhat(uhat[:, 1, 1], pSolver, pStackup)
            # only compare first Matsubara frequency
            theta_ref = theta_ref[:, 1, :]
            theta = theta[:, 1, :]
            norm_ref = 0
            theta_to_coeffs!(theta_ref, pSolverRef, pStackup)
            if pSolver.use_spectral
                theta_to_coeffs!(theta, pSolver, pStackup)
                for layer = 1:pStackup.num_layer
                    error = norm(
                        vcat(theta[:, layer], zeros(pSolverRef.N_grid - pSolver.N_grid)) - theta_ref[:, layer],
                        2,
                    )
                    norm_ref += norm(theta_ref[:, layer], 2)
                end
            else
                x_fd = collect(range(-1, 1, pSolver.N_grid))
                for layer = 1:pStackup.num_layer
                    interp_ref = Usadel.chebyshev_interp(theta_ref[:, layer], x_fd)
                    error += norm(interp_ref - theta[:, layer], 2)
                    norm_ref += norm(interp_ref, 2)
                end
            end
            if norm_ref < 1e-20
                error = NaN
            else
                error /= norm_ref
            end
            println("  $name: t=$t error = \t\t$error")
            perf = nothing
            if benchmark
                println("  t=$t, benchmarking $name")
                tlist_short = [t]
                iter = name == :naive ? N_iter_max : 1
                perf = @benchmark $method(
                    $tlist_short,
                    $qlist,
                    $iter,
                    $pSolver,
                    $pStackup,
                    false,
                )
                display(perf)
            end
            if name == :naive
                error_naive[ti] = error
                perf_naive[ti] = perf
            else
                error_opt[ti] = error
                perf_opt[ti] = perf
            end
        end
    end
    fname = "data/error_combined_$(Dates.now()).jld2"
    return jldsave(
        fname;
        pStackup,
        pSolverRef,
        pSolverNaive,
        pSolverOpt,
        tlist,
        qlist,
        error_naive,
        perf_naive,
        error_opt,
        perf_opt,
    )
end
