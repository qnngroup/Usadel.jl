using Revise
using Usadel
using Plots;
gr();
using LaTeXStrings

# benchmarking
using LinearAlgebra
using BenchmarkTools
using Interpolations

# saving
using JLD2
using Dates

using Plots.PlotMeasures

function resize_fig!(p, size)
    dpi = 100 # fixed internal DPI
    cm_to_px = dpi / 2.54
    font_scaling = 0.8333
    fontsize = 10
    plot!(p, fontfamily = "Computer Modern")
    plot!(
        p,
        xtickfontsize = round(fontsize * font_scaling),
        ytickfontsize = round(fontsize * font_scaling),
        xguidefontsize = round(fontsize * font_scaling),
        yguidefontsize = round(fontsize * font_scaling),
        legendfontsize = round(fontsize * font_scaling),
    )
    plot!(p, size = (size[1] * cm_to_px, size[2] * cm_to_px))
    plot!(p, margin = 0mm)
end

function fig1_setup()
    # solver options
    pNewton = IterativeParameters(1e-9, 0, 15)
    pGCR = IterativeParameters(1e-9, 0, 300)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-9, true)
    N_grid = 64
    N_energy = 50
    pSolver = SolverParameters(N_grid, N_energy, pJFNK, :ultraspherical, :monien)
    tlist = [0.09]
    qlist = collect(range(0.0, 0.4, 11))
    # stackup options
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 9.0)
    s1 = Material(6.5e28, 4.0e-6, 4 * s0.xi, 9.0)
    s2 = Material(2.5e28, 1.0e-5, 3 * s0.xi, 4.0)
    n = Material(5.4e29, 4.0e-7, 2 * s0.xi, 0.0)
    pStackup = StackupParameters([s1, n, s2], [0.2, 0.5])
    u, _, _, _, _ = solve_usadel_matsubara(tlist, qlist, 20, pSolver, pStackup, false)
    return u, pSolver, pStackup, tlist, qlist
end

function fig1a(u, pSolver, pStackup, tlist, qlist)
    p = plot()
    for interface in cumsum(pStackup.l[1:(end-1)])
        plot!(
            p,
            [interface; interface],
            [-0.08; 0.08 + pi / 2],
            linestyle = :dash,
            label = "",
            color = :gray,
        )
    end
    n_color = Int(ceil(pSolver.N_energy * 1.3))
    colors = palette(cgrad(:default), n_color, rev = true)[end-pSolver.N_energy:end]
    plot_f_theta!(
        p,
        u,
        tlist,
        qlist,
        length(qlist),
        pSolver,
        pStackup,
        false,
        false,
        plot_def_f_theta,
        L"\Theta(x,\omega_n)",
        colors = colors,
        linewidth = 1,
    )
    plot!(legend = false)
    return p
end

function fig1b(u, pSolver, pStackup, tlist, qlist)
    Elist = collect(range(0.01, 2.5, 40))
    current = calculate_current(u, tlist, qlist, pSolver, pStackup)
    pSolverReAx = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, :ultraspherical)
    theta, _, _ = solve_theta_realaxis(
        u[Usadel.slice_delta(pSolver, pStackup), :, :],
        tlist,
        qlist,
        pSolverReAx,
        pStackup,
        false,
    )
    p = plot()
    plot_dos!(p, theta, current, tlist, qlist, :all, [1], [1], pSolverReAx, pStackup)
    return p
end

function fig1c(u, pSolver, pStackup, tlist, qlist)
    Elist = [
        range(0.001, 0.07, 5)
        range(0.07, 0.15, 20)
        range(0.15, 0.5, 20)
        range(0.5, 0.8, 70)
        range(0.8, 1.7, 50)
        range(1.7, 1.9, 20)
        range(1.9, 5, 50)
    ]
    current = calculate_current(u, tlist, qlist, pSolver, pStackup)
    pSolverReAx = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, :ultraspherical)
    theta, _, _ = solve_theta_realaxis(
        u[Usadel.slice_delta(pSolver, pStackup), :, :],
        tlist,
        qlist,
        pSolverReAx,
        pStackup,
        false,
    )
    p = plot()
    xselect = [1, Int(floor(1.5 * pSolver.N_grid)), 3 * pSolver.N_grid]
    n_color = Int(floor(1.3 * length(qlist)))
    colors = palette(cgrad(:default), n_color, rev = false)[1:length(qlist)]
    plot_dos!(
        p,
        theta,
        current,
        tlist,
        qlist,
        xselect,
        [1],
        :all,
        pSolverReAx,
        pStackup,
        colors = colors,
        linewidth = 1,
    )
    plot!(p, legend = false, framestyle = :box, ymirror = true)
    return p
end

function fig1()
    println("setting up fig1")
    u, pSolver, pStackup, tlist, qlist = fig1_setup()
    println("plotting imaginary theta")
    pa = fig1a(u, pSolver, pStackup, tlist, qlist)
    plot!(pa, xlim = (0, sum(pStackup.l)), xlabel = "", xticks = :none, left_margin = 2mm)
    println("doing analytical continuation and plotting DOS vs x")
    pb = fig1b(u, pSolver, pStackup, tlist, qlist)
    plot!(pb, title = "", colorbar = false, left_margin = 2mm, bottom_margin = 2mm)
    plot!(yticks = ([0:1:2;], [0, 1, 2]))
    println(
        "doing analytical continuation and plotting DOS at a few x for different currents",
    )
    pc = fig1c(u, pSolver, pStackup, tlist, qlist)
    plot!(pc, ylim = (0, 4.7), bottom_margin = 2mm, right_margin = 2mm)
    p = plot(pa, pb, pc, layout = @layout [[a{0.4h}; b{0.6h}] c{0.25w}])
    resize_fig!(p, (14, 7))
    plot!(p, dpi = 600)
    savefig("images/fig1.svg")
    return p
end

function run_benchmark(
    pSolverRef::SolverParameters,
    pSolverTrials::Array{SolverParameters},
    pStackups::Array{StackupParameters},
)::Tuple{String,Array{Any},Array{Float64}}
    for (istack, pStackup) in enumerate(pStackups)
        # compute reference solution
        u_ref, converged, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 20, pSolverRef, pStackup, false)
        if !converged
            println("FATAL ERROR, DID NOT CONVERGE FOR REFERENCE SOLUTION")
            return nothing
        end
        for (isolve, pSolver) in enumerate(pSolverTrials)
            # compute trial solution
            # compute error by comparing Theta(omega_0)
        end
    end
end

function theta_to_coeffs!(
    theta::AbstractArray{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    for ne = 1:pSolver.N_energy
        for layer = 1:pStackup.num_layer
            theta_layer = theta[:, ne, layer]
            reverse!(theta_layer)
            Usadel.chebyshev_coeffs!(theta_layer, pSolver.dct_g2c)
            theta[:, ne, layer] = theta_layer
        end
    end
end

function compare_fd_us(N_energy)
    # grid discretization sweep
    log2_N_grid_list = 2:1:8
    log2_N_grid_US_max = min(7, log2_N_grid_list[end])
    log2_N_grid_FD_min = 3
    # temperature sweep
    tlist = [0.1]
    quadrature = :monien
    # use 100 values of q to get an accurate timing measurement
    N_q = 10
    qlist = collect(range(0, 0.6, N_q))
    # configurations for reference solutions
    pSolverRefUS = SolverParameters(
        2^(log2_N_grid_US_max + 1),
        N_energy,
        pJFNK,
        :ultraspherical,
        quadrature,
    )
    pSolverRefFD = SolverParameters(
        2^(log2_N_grid_list[end] + 1),
        N_energy,
        pJFNK,
        :finitedifference,
        quadrature,
    )
    # allocate arrays for results
    performance = Array{Any}(nothing, 2, length(log2_N_grid_list))
    error = zeros(2, length(log2_N_grid_list), N_q)
    # do comparison
    for (disc_i, discretization) in enumerate((true, false))
        if discretization == :ultraspherical
            println("benchmarking ultraspherical method")
            pSolverRef = pSolverRefUS
        else
            println("benchmarking finite difference method")
            pSolverRef = pSolverRefFD
        end
        u_ref, converged, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 20, pSolverRef, sns_stackup, false)
        if !converged
            println("FATAL ERROR, DID NOT CONVERGE FOR REFERENCE SOLUTION")
            return nothing
        end
        for (n, log2_N) in enumerate(log2_N_grid_list)
            println("    testing N_grid = $(2^log2_N)")
            if (discretization == :finitedifference) & (log2_N < log2_N_grid_FD_min)
                println("[finite difference]: log2_N too small, skipping")
                error[disc_i, n, :] .= NaN
                continue
            end
            if (discretization == :ultraspherical) & (log2_N > log2_N_grid_US_max)
                println("[ultraspherical]: log2_N too big, skipping")
                error[disc_i, n, :] .= NaN
                continue
            end
            pSolver =
                SolverParameters(2^log2_N, N_energy, pJFNK, discretization, quadrature)
            println("    solving once to get solution")
            u, converged, _, _, _ =
                solve_usadel_matsubara(tlist, qlist, 20, pSolver, sns_stackup, false)
            if converged
                println("    benchmarking")
                performance[disc_i, n] = @benchmark solve_usadel_matsubara(
                    $tlist,
                    $qlist,
                    20,
                    $pSolver,
                    $sns_stackup,
                    false,
                )
                display(performance[disc_i, n])
            else
                println("    did not converge, skipping benchmark")
                performance[disc_i, n] = nothing
            end
            # compute error using Theta for the first Matsubara frequency
            for (qi, q) in enumerate(qlist)
                error[disc_i, n, qi] = 0
                norm_ref = 0
                _, theta = split_uhat(u[:, 1, qi], pSolver, sns_stackup)
                _, theta_ref = split_uhat(u_ref[:, 1, qi], pSolverRef, sns_stackup)
                if (discretization == :ultraspherical)
                    theta_to_coeffs!(theta, pSolver, sns_stackup)
                    theta_to_coeffs!(theta_ref, pSolverRef, sns_stackup)
                    for ne = 1:pSolverRef.N_energy
                        for layer = 1:sns_stackup.num_layer
                            error[disc_i, n, qi] += norm(
                                theta_ref[1:(2^log2_N), ne, layer] - theta[:, ne, layer],
                                2,
                            )
                            norm_ref += norm(theta_ref[1:(2^log2_N), ne, layer], 2)
                        end
                    end
                else
                    x_fd = 1:((pSolverRef.N_grid-1)/(pSolver.N_grid-1)):pSolverRef.N_grid
                    for ne = 1:pSolverRef.N_energy
                        for layer = 1:sns_stackup.num_layer
                            interp_ref = interpolate(
                                theta_ref[:, ne, layer],
                                BSpline(Quadratic(Line(OnCell()))),
                            )
                            error[disc_i, n, qi] +=
                                norm(interp_ref.(x_fd) - theta[:, ne, layer], 2)
                            norm_ref += norm(interp_ref.(x_fd), 2)
                        end
                    end
                end
                if norm_ref < 1e-20
                    error[disc_i, n, qi] = NaN
                else
                    error[disc_i, n, qi] /= norm_ref
                end
            end
            println("      min_err_q = ", minimum(error[disc_i, n, :]))
            println("      max_err_q = ", maximum(error[disc_i, n, :]))
        end
    end
    fname = "data/error_results_us_vs_fd$(Dates.now()).jld2"
    jldsave(
        fname;
        log2_N_grid_list,
        log2_N_grid_US_max,
        log2_N_grid_FD_min,
        tlist,
        N_energy,
        quadrature,
        N_q,
        qlist,
        pSolverRefUS,
        pSolverRefFD,
        performance,
        error,
    )
    return performance, error, fname
end

function compare_unit_quad(N_grid, stackup_list)
    #setprecision(1024)
    setprecision(2048) # required for N_energy_ref > 80
    # energy discretization sweep
    N_energy_list = unique(Int.(round.(2 .^ range(0, 7, 12))))
    N_energy_quad_max = 45
    N_energy_ref = 50#90
    # temperature sweep
    tlist = [0.1]
    discretization = :ultraspherical
    # use 100 values of q to get an accurate timing measurement
    N_q = 10
    qlist = collect(range(0, 0.1, N_q))
    # configuration for reference solutions
    println("computing reference configuration, this may take some time")
    pSolverRef = SolverParameters(N_grid, N_energy_ref, pJFNK, discretization, :monien)
    # allocate arrays for results
    performance = Array{Any}(nothing, 3, length(stackup_list), length(N_energy_list))
    error = zeros(3, length(stackup_list), length(N_energy_list), N_q)
    # do comparison
    for (stackup_i, stackup) in enumerate(stackup_list)
        println("computing for stackup $stackup")
        u_ref, converged, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 20, pSolverRef, stackup, false)
        if !converged
            println("FATAL ERROR, DID NOT CONVERGE FOR REFERENCE SOLUTION")
            return nothing
        end
        for (sum_i, quadrature) in enumerate((:monien, :monieneven, :unitspace))
            if quadrature == :monien
                println("benchmarking general quadrature method")
            elseif quadrature == :monieneven
                println("benchmarking even quadrature method")
            else
                println("benchmarking unit-spaced method")
            end
            for (n, N_energy) in enumerate(N_energy_list)
                if (quadrature != :unitspace) & (N_energy > N_energy_quad_max)
                    error[sum_i, stackup_i, n, :] .= NaN
                    continue
                end
                println("    testing N_energy = $(N_energy)")
                pSolver =
                    SolverParameters(N_grid, N_energy, pJFNK, discretization, quadrature)
                println("    solving once to get solution")
                u, converged, _, _, _ =
                    solve_usadel_matsubara(tlist, qlist, 20, pSolver, stackup, false)
                if converged
                    println("    benchmarking")
                    performance[sum_i, stackup_i, n] = @benchmark solve_usadel_matsubara(
                        $tlist,
                        $qlist,
                        20,
                        $pSolver,
                        $stackup,
                        false,
                    )
                    display(performance[sum_i, stackup_i, n])
                else
                    println("    did not converge, skipping benchmark")
                    performance[sum_i, stackup_i, n] = nothing
                end
                for (qi, q) in enumerate(qlist)
                    error[sum_i, stackup_i, n, qi] = 0
                    norm_ref = 0
                    _, delta = split_uhat(u[:, 1, qi], pSolver, stackup)
                    _, delta_ref = split_uhat(u_ref[:, 1, qi], pSolverRef, stackup)
                    for layer = 1:stackup.num_layer
                        error[sum_i, stackup_i, n, qi] +=
                            norm(delta[:, layer] - delta_ref[:, layer], 2)
                        norm_ref += norm(delta_ref[:, layer], 2)
                    end
                    if norm_ref < 1e-20
                        error[sum_i, stackup_i, n, qi] = NaN
                    else
                        error[sum_i, stackup_i, n, qi] /= norm_ref
                    end
                end
                println("      err_q = ", error[sum_i, stackup_i, n, :])
                println("      err_q = ", error[sum_i, stackup_i, n, :])
            end
        end
    end
    fname = "data/error_results_unit_vs_quad_$(Dates.now()).jld2"
    jldsave(
        fname;
        N_energy_list,
        N_energy_quad_max,
        tlist,
        N_grid,
        discretization,
        N_q,
        qlist,
        pSolverRef,
        stackup_list,
        performance,
        error,
    )
    return performance, error, fname
end

function fig2a(fname)
    # compare ultraspherical and finite difference differentation methods
    # good results for N_energy = 32: "data/error_results_us_vs_fd2024-11-10T13:47:50.204.jld2"
    # good results for N_energy = 8: "data/error_results_us_vs_fd2024-11-10T13:53:36.932.jld2"
    # good results for N_energy = 2: "data/error_results_us_vs_fd2024-11-10T13:57:19.072.jld2"
    p = plot()
    jldopen(fname, "r") do file
        performance = file["performance"]
        error = file["error"]
        N_q = file["N_q"]
        log2_N_grid_list = file["log2_N_grid_list"]
        log2_N_grid_US_max = file["log2_N_grid_US_max"]
        log2_N_grid_FD_min = file["log2_N_grid_FD_min"]
        fd_start = sum(log2_N_grid_list .< log2_N_grid_FD_min) + 1
        us_end = sum(log2_N_grid_list .<= log2_N_grid_US_max)
        us_times = getfield.(minimum.(performance[1, 1:us_end]), :time) / 1e9 / N_q
        fd_times = getfield.(minimum.(performance[2, fd_start:end]), :time) / 1e9 / N_q
        plot!(
            p,
            us_times,
            error[1, 1:us_end, 1],
            markershape = :utriangle,
            markersize = 2,
            label = "ultraspherical",
        )
        plot!(
            p,
            fd_times,
            error[2, fd_start:end, 1],
            markershape = :circle,
            markersize = 2,
            label = "finite difference",
        )
        plot!(p, yaxis = :log, xaxis = :log)
        plot!(p, ylim = (1e-16, 1e2), ytick = 10.0 .^ collect(-16:4:0))
        plot!(p, legend = :topright, framestyle = :box)
    end
    xlabel!(p, "runtime [s]")
    ylabel!(p, "relative error")
    plot!(p, size = (300, 200))
    return p
end

function fig2b(fname)
    # compare unit spaced and quadrature Matsubara sum techniques
    # N_grid = 8 -> "data/error_results_unit_vs_quad_2024-11-18T13:21:38.668.jld2"
    # N_grid = 8 -> "data/error_results_unit_vs_quad_2024-11-18T15:15:53.641.jld2"
    #   good visualization for how changing Tc,S' for SS' bilayer destroys the convergence
    p = plot()
    jldopen(fname, "r") do file
        performance = file["performance"]
        error = file["error"]
        N_q = file["N_q"]
        N_energy_list = file["N_energy_list"]
        N_energy_quad_max = file["N_energy_quad_max"]
        qlist = file["qlist"]
        #stackup_list = file["stackup_list"]
        quad_end = sum(N_energy_list .<= N_energy_quad_max)
        for si = 1:size(performance, 2)
            stackup_name = si == 1 ? " (SN)" : " (SS)"
            unit_times = zeros(size(performance, 3))
            quad1_times = zeros(size(performance, 3))
            quad2_times = zeros(size(performance, 3))
            for i = 1:size(performance, 3)
                if !(
                    isnothing(performance[3, si, i]) ||
                    typeof(performance[3, si, i]) == Float64
                )
                    unit_times[i] =
                        getfield(minimum(performance[3, si, i]), :time) / 1e9 / N_q
                end
                if !(
                    isnothing(performance[1, si, i]) ||
                    typeof(performance[1, si, i]) == Float64
                )
                    quad1_times[i] =
                        getfield(minimum(performance[1, si, i]), :time) / 1e9 / N_q
                end
                if !(
                    isnothing(performance[2, si, i]) ||
                    typeof(performance[2, si, i]) == Float64
                )
                    quad2_times[i] =
                        getfield(minimum(performance[2, si, i]), :time) / 1e9 / N_q
                end
            end
            plot!(
                p,
                quad1_times[1:quad_end],
                error[1, si, 1:quad_end, end],
                markershape = :utriangle,
                markersize = 2,
                label = "general quadrature" * stackup_name,
                color = si,
            )
            plot!(
                p,
                quad2_times[1:quad_end],
                error[2, si, 1:quad_end, end],
                markershape = :rect,
                markersize = 2,
                label = "even quadrature" * stackup_name,
                color = si,
            )
            plot!(
                p,
                unit_times,
                error[3, si, :, end],
                markershape = :circle,
                markersize = 2,
                label = "even spaced" * stackup_name,
                color = si,
            )
            plot!(p, yaxis = :log, xaxis = :log)
            plot!(p, ylim = (1e-16, 1e2), ytick = 10.0 .^ collect(-16:4:2))
            plot!(p, legend = :bottomleft, framestyle = :box)
            #plot!(p, legend = false, framestyle = :box)
            mintime = min(
                minimum(quad1_times[quad1_times.>0]),
                minimum(quad2_times[quad2_times.>0]),
                minimum(unit_times[unit_times.>0]),
            )
            maxtime = max(maximum(quad1_times), maximum(quad2_times), maximum(unit_times))
            plot!(p, xlim = (mintime / 2, maxtime * 2))
        end
    end
    xlabel!(p, "runtime [s]")
    ylabel!(p, "relative error")
    #plot!(p, size = (300, 200))
    return p
end

function fig2()
    # N_energy = 8: "data/error_results_us_vs_fd2024-11-10T13:53:36.932.jld2"
    # N_grid = 4: error_results_unit_vs_quad_2024-11-11T14:38:58.886.jld2
    pb = fig2b("data/error_results_unit_vs_quad_2024-11-11T14:38:58.886.jld2")
    pa = fig2a("data/error_results_us_vs_fd2024-11-10T13:53:36.932.jld2")
    plot!(pa, bottom_margin = 3mm, left_margin = 2mm)
    plot!(pb, bottom_margin = 3mm)
    plot!(pa, fontfamily = "Computer Modern")
    plot!(pb, fontfamily = "Computer Modern")
    p = plot(pa, pb, layout = @layout [a{0.5w} b{0.5w}])
    resize_fig!(p, (14, 7))
    plot!(p, dpi = 600)
    savefig("images/fig2.svg")
    return p
end
