using Revise
using Usadel
using Plots
using LaTeXStrings

# benchmarking
using LinearAlgebra
using BenchmarkTools
using Interpolations

# saving
using JLD2
using Dates

using Plots.PlotMeasures

# solver options
pNewton = IterativeParameters(1e-8, 0, 10)
pGCR = IterativeParameters(1e-8, 0, 200)
pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-9, true)

s1 = Material(6.5e28, 4.0e-6, 30e-9, 9.0)
s2 = Material(2.5e28, 1.0e-5, 20e-9, 4.0)
n = Material(5.4e29, 2.0e-6, 10e-9, 0.0)
sns_stackup = StackupParameters([s1, n, s2], [0.2, 0.5])
s_stackup = StackupParameters([s1], [0.0])

dpi = 100 # fixed internal DPI
cm_to_px = dpi / 2.54
font_scaling = 0.8333
fontsize = 10

function resize_fig!(p, size)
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
    N_grid = 32
    N_energy = 16
    use_spectral = true
    use_quadrature = true
    pSolver = SolverParameters(N_grid, N_energy, pJFNK, use_spectral, use_quadrature)
    tlist = [0.09]
    qlist = [0.0]
    u, _, _, _ = solve_usadel_simultaneous(tlist, qlist, 20, pSolver, sns_stackup, false)
    return u, pSolver, tlist, qlist
end

function fig1a()
    u, pSolver, _, _ = fig1_setup()
    p = plot()
    for interface in cumsum(sns_stackup.l[1:end-1])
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
    colors = palette(cgrad(:default), n_color, rev = true)[n_color-pSolver.N_energy:end]
    plot_theta!(p, u, 1, 1, pSolver, sns_stackup, colors = colors)
    resize_fig!(p, (9, 5.5))
    plot!(legend = false)
    xlabel!(p, L"x/\xi_{c,1}")
    savefig("images/fig1a.svg")
    return p
end

function fig1b()
    Elist = collect(range(0.001, 4, 100))
    #Elist = [range(0.001, 0.3, 50)]#; range(0.301, 0.8, 40); range(0.801, 1.5, 10); range(1.501, 2, 30); range(2.01, 5, 10)]
    Elist = [
        range(0.001, 0.07, 5)
        range(0.07, 0.15, 20)
        range(0.15, 0.5, 20)
        range(0.5, 0.8, 70)
        range(0.8, 1.7, 50)
        range(1.7, 1.9, 20)
        range(1.9, 3, 20)
    ]
    u, pSolver, tlist, qlist = fig1_setup()
    pSolverQE = SolverParameters(pSolver.N_grid, pSolver.pJFNK, Elist, pSolver.use_spectral)
    theta, _, _ = solve_theta_quasiparticle_energies(
        u[Usadel.slice_delta(pSolver, sns_stackup), :, :],
        tlist,
        qlist,
        pSolverQE,
        sns_stackup,
        false,
    )
    p = plot()
    xlist = [1, Int(round(1.5 * pSolver.N_grid)), 3 * pSolver.N_grid]
    n_color = 5
    colors =
        palette(cgrad(:grays), n_color)[Int(round(n_color / 2))-1:Int(round(n_color / 2))+1]
    for x_plot in xlist
        plot_dos!(p, theta, 1, 1, x_plot, pSolverQE, sns_stackup, colors = colors)
    end
    resize_fig!(p, (6, 5.5))
    savefig("images/fig1b.svg")
    return p
end

function delta_to_coeffs!(
    delta::AbstractArray{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    for layer = 1:pStackup.num_layer
        delta_layer = delta[:, layer]
        Usadel.chebyshev_coeffs!(delta_layer, pSolver.x_dct_plan_delta)
        delta[:, layer] = delta_layer
    end
end

function compare_fd_us(N_energy)
    # grid discretization sweep
    log2_N_grid_list = 2:1:10
    log2_N_grid_US_max = min(7, log2_N_grid_list[end])
    log2_N_grid_FD_min = 3
    # temperature sweep
    tlist = [0.1]
    use_quadrature = true
    # use 100 values of q to get an accurate timing measurement
    N_q = 10
    qlist = collect(range(0, 0.6, N_q))
    # configurations for reference solutions
    pSolverRefUS =
        SolverParameters(2^(log2_N_grid_US_max + 1), N_energy, pJFNK, true, use_quadrature)
    pSolverRefFD = SolverParameters(
        2^(log2_N_grid_list[end] + 1),
        N_energy,
        pJFNK,
        false,
        use_quadrature,
    )
    # allocate arrays for results
    performance = Array{Any}(nothing, 2, length(log2_N_grid_list))
    error = zeros(2, length(log2_N_grid_list), N_q)
    # do comparison
    for (disc_i, spectral) in enumerate((true, false))
        if spectral
            println("benchmarking ultraspherical method")
            pSolverRef = pSolverRefUS
        else
            println("benchmarking finite difference method")
            pSolverRef = pSolverRefFD
        end
        u_ref, _, _, _ =
            solve_usadel_simultaneous(tlist, qlist, 20, pSolverRef, sns_stackup, false)
        for (n, log2_N) in enumerate(log2_N_grid_list)
            println("    testing N_grid = $(2^log2_N)")
            if !spectral & (log2_N < log2_N_grid_FD_min)
                println("[finite difference]: log2_N too small, skipping")
                error[disc_i, n, :] .= NaN
                continue
            end
            if spectral & (log2_N > log2_N_grid_US_max)
                println("[ultraspherical]: log2_N too big, skipping")
                error[disc_i, n, :] .= NaN
                continue
            end
            pSolver = SolverParameters(2^log2_N, N_energy, pJFNK, spectral, use_quadrature)
            println("    solving once to get solution")
            u, _, _, _ =
                solve_usadel_simultaneous(tlist, qlist, 20, pSolver, sns_stackup, false)
            println("    benchmarking")
            performance[disc_i, n] = @benchmark solve_usadel_simultaneous(
                $tlist,
                $qlist,
                20,
                $pSolver,
                $sns_stackup,
                false,
            )
            for (qi, q) in enumerate(qlist)
                error[disc_i, n, qi] = 0
                norm_ref = 0
                _, delta = split_uhat(u[:, 1, qi], pSolver, sns_stackup, false)
                _, delta_ref = split_uhat(u_ref[:, 1, qi], pSolverRef, sns_stackup, false)
                if spectral
                    delta_to_coeffs!(delta, pSolver, sns_stackup)
                    delta_to_coeffs!(delta_ref, pSolverRef, sns_stackup)
                    for layer = 1:sns_stackup.num_layer
                        error[disc_i, n, qi] +=
                            norm(delta_ref[1:2^log2_N, layer] - delta[:, layer], 2)
                        norm_ref += norm(delta_ref[1:2^log2_N, layer], 2)
                    end
                else
                    x_fd = 1:(pSolverRef.N_grid-1)/(pSolver.N_grid-1):pSolverRef.N_grid
                    for layer = 1:sns_stackup.num_layer
                        interp_ref = interpolate(
                            delta_ref[:, layer],
                            BSpline(Quadratic(Line(OnCell()))),
                        )
                        error[disc_i, n, qi] += norm(interp_ref.(x_fd) - delta[:, layer], 2)
                        norm_ref += norm(interp_ref.(x_fd), 2)
                    end
                end
                if norm_ref < 1e-20
                    error[disc_i, n, qi] = NaN
                else
                    error[disc_i, n, qi] /= norm_ref
                end
            end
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
        use_quadrature,
        N_q,
        qlist,
        pSolverRefUS,
        pSolverRefFD,
        performance,
        error,
    )
    return performance, error, fname
end

function compare_unit_quad(N_grid)
    setprecision(4096)
    # energy discretization sweep
    N_energy_list = Int.(round.(2 .^ range(0, 7, 15)))[2:end]
    N_energy_quad_max = 64
    # temperature sweep
    tlist = [0.01]
    use_spectral = true
    # use 100 values of q to get an accurate timing measurement
    N_q = 10
    qlist = collect(range(0, 0.6, N_q))
    # configuration for reference solutions
    println("computing reference configuration, this may take some time")
    pSolverRef = SolverParameters(N_grid, 2 * N_energy_quad_max, pJFNK, use_spectral, true)
    # allocate arrays for results
    performance = Array{Any}(nothing, 2, length(N_energy_list))
    error = zeros(2, length(N_energy_list), N_q)
    # do comparison
    u_ref, _, _, _ =
        solve_usadel_simultaneous(tlist, qlist, 20, pSolverRef, sns_stackup, false)
    for (sum_i, quadrature) in enumerate((true, false))
        if quadrature
            println("benchmarking quadrature method")
        else
            println("benchmarking unit-spaced method")
        end
        for (n, N_energy) in enumerate(N_energy_list)
            if quadrature & (N_energy > N_energy_quad_max)
                error[sum_i, n, :] .= NaN
                continue
            end
            println("    testing N_energy = $(N_energy)")
            pSolver = SolverParameters(N_grid, N_energy, pJFNK, use_spectral, quadrature)
            println("    solving once to get solution")
            u, _, _, _ =
                solve_usadel_simultaneous(tlist, qlist, 20, pSolver, sns_stackup, false)
            println("    benchmarking")
            performance[sum_i, n] = @benchmark solve_usadel_simultaneous(
                $tlist,
                $qlist,
                20,
                $pSolver,
                $sns_stackup,
                false,
            )
            for (qi, q) in enumerate(qlist)
                error[sum_i, n, qi] = 0
                norm_ref = 0
                _, delta = split_uhat(u[:, 1, qi], pSolver, sns_stackup, false)
                _, delta_ref = split_uhat(u_ref[:, 1, qi], pSolverRef, sns_stackup, false)
                for layer = 1:sns_stackup.num_layer
                    error[sum_i, n, qi] += norm(delta[:, layer] - delta_ref[:, layer], 2)
                    norm_ref = norm(delta_ref[:, layer], 2)
                end
                error[sum_i, n, qi] /= norm_ref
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
        use_spectral,
        N_q,
        qlist,
        pSolverRef,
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
            markershape = :circle,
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
        plot!(yaxis = :log, xaxis = :log)
    end
    xlabel!("runtime [s]")
    ylabel!("relative error")
    return p
end

function fig2b(fname)
    # compare unit spaced and quadrature Matsubara sum techniques
    p = plot()
    jldopen(fname, "r") do file
        performance = file["performance"]
        error = file["error"]
        N_q = file["N_q"]
        N_energy_list = file["N_energy_list"]
        N_energy_quad_max = file["N_energy_quad_max"]
        qlist = file["qlist"]
        quad_end = sum(N_energy_list .<= N_energy_quad_max)
        quad_times = getfield.(minimum.(performance[1, 1:quad_end]), :time) / 1e9 / N_q
        unit_times = getfield.(minimum.(performance[2, :]), :time) / 1e9 / N_q
        plot!(
            p,
            quad_times,
            error[1, 1:quad_end, 1:end],
            markershape = :utriangle,
            markersize = 2,
            label = qlist',
        )
        plot!(
            p,
            unit_times,
            error[2, :, 1:end],
            markershape = :circle,
            markersize = 2,
            label = qlist',
        )
        plot!(yaxis = :log, xaxis = :log)
    end
    xlabel!("runtime [s]")
    ylabel!("relative error")
    return p
end
