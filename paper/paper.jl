using Revise
using Usadel
using Plots
gr()
using LaTeXStrings

using SparseArrays

# benchmarking
using LinearAlgebra
using BenchmarkTools
using ProgressMeter

# saving
using JLD2
using Dates

using Plots.PlotMeasures

function make_stackups()
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    s1 = Material(s0.n, s0.rho, 3 * s0.xi, s0.Tc)
    s2 = Material(0.125 * s0.n, 2 * s0.rho, 2 * s0.xi, 0.5 * s0.Tc)
    n = Material(8 * s0.n, 0.25 * s0.rho, 2 * s0.xi, 0.0)
    s1s = Material(s1.n, s1.rho, s0.xi, s1.Tc)
    s2s = Material(s2.n, s2.rho, s0.xi, s2.Tc)
    ns = Material(s0.n, s0.rho, 2 * s0.xi, 0.1 * s0.Tc)
    pStackups = [
        StackupParameters([s1, n, s2], [1.0, 2.0], [1.0, 1.0], :inplane),
        StackupParameters([s1s, s2s], [1.0], [1.0], :inplane),
        StackupParameters([s0], [0.0], [1.0], :inplane),
        StackupParameters([s1, ns], [1.0], [0.1], :inplane),
        #StackupParameters([s1], [0.0], [0.0], :inplane),
    ]
    return pStackups
end

function resize_fig!(p, size)
    dpi = 100 # fixed internal DPI
    cm_to_px = dpi / 2.54
    font_scaling = 0.8333
    fontsize = 9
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
    return plot!(p, margin = 0mm)
end

function fig1_setup()
    # solver options
    pNewton = IterativeParameters(1e-9, 0, 15)
    pGCR = IterativeParameters(1e-9, 0, 100)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-9, true)
    N_grid = 64
    N_energy = 10
    N_angle = 10
    pSolver =
        SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monienfrac)
    tlist = [0.1]
    qlist = collect(range(0.0, 0.4, 11))
    # stackup options
    stackups = make_stackups()
    pStackup = stackups[1]
    println("solving on imaginary axis")
    u, _, _, _, _ = solve_usadel_matsubara(tlist, qlist, 20, pSolver, pStackup, false)
    Elist = [
        range(0.001, 0.07, 5)
        range(0.07, 0.15, 20)
        range(0.15, 0.5, 20)
        range(0.5, 0.8, 70)
        range(0.8, 1.7, 50)
        range(1.7, 2.5, 70)
        range(2.5, 5, 50)
    ]
    println("solving on real axis")
    pSolverReAx = SolverParameters(
        pSolver.N_grid,
        pSolver.N_angle,
        pSolver.pJFNK,
        Elist,
        :ultraspherical,
    )
    theta, _, _ = solve_theta_realaxis(
        u[Usadel.slice_delta(pSolver, pStackup), :, :],
        tlist,
        qlist,
        pSolverReAx,
        pStackup,
        false,
    )
    return u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist
end

function fig1a(u, pSolver, pStackup, tlist, qlist)
    p = plot()
    for interface in cumsum(pStackup.l[1:(end-1)])
        plot!(
            p,
            [interface; interface],
            [-0.08; 0.08 + pi / 2],
            linestyle = :dash,
            linewidth = 0.5,
            label = "",
            color = :gray,
        )
    end
    colors = palette(cgrad(:OrRd), pSolver.N_energy, rev = true)[1:pSolver.N_energy]
    plot_f!(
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
        L"\Theta(z,i\omega_n)",
        colors = colors,
        linewidth = 1,
    )
    annotate!(
        p,
        7.7,
        1.2,
        text(L"i\omega_n\uparrow", pointsize = 8, halign = :hcenter, valign = :bottom),
    )
    quiver!(p, [7.5], [1.2], quiver = ([0.5], [-0.7]), linewidth = 0.5, color = :black)
    annotate!(
        p,
        -1.7,
        1.7,
        text(
            L"\mathbf{a}",
            pointsize = 10,
            color = :black,
            halign = :right,
            valign = :vcenter,
        ),
    )
    plot!(legend = false)
    return p
end

function fig1b(u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist)
    current = calculate_current(u, tlist, qlist, pSolver, pStackup)
    p = plot()
    plot!(p, yticks = [0, 1, 2])
    plot!(p, ylim = (0, 2.5))
    annotate!(
        p,
        1.5,
        1.1,
        text(L"S", pointsize = 9, color = :white, halign = :hcenter, valign = :bottom),
    )
    annotate!(
        p,
        4.7,
        1.1,
        text(L"N", pointsize = 9, color = :white, halign = :hcenter, valign = :bottom),
    )
    annotate!(
        p,
        8,
        1.15,
        text(
            L"S^{\prime}",
            pointsize = 9,
            color = :white,
            halign = :hcenter,
            valign = :bottom,
        ),
    )
    annotate!(
        p,
        -1.7,
        2.3,
        text(
            L"\mathbf{b}",
            pointsize = 10,
            color = :black,
            halign = :right,
            valign = :bottom,
        ),
    )
    plot_dos!(
        p,
        theta,
        current,
        tlist,
        qlist,
        :all,
        [1],
        [1],
        pSolverReAx,
        pStackup,
        colors = :inferno,
    )
    return p
end

function fig1c(u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist)
    p = plot()
    current = calculate_current(u, tlist, qlist, pSolver, pStackup)
    xselect = [1, Int(floor(1.5 * pSolver.N_grid)), 3 * pSolver.N_grid]
    n_color = Int(floor(1.3 * length(qlist)))
    colors = palette(cgrad(:ice), n_color, rev = false)[1:length(qlist)]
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
    plot!(xticks = [0, 2, 4])
    annotate!(
        p,
        2.2,
        2.1,
        text(L"q\uparrow", pointsize = 8, halign = :left, valign = :bottom),
    )
    quiver!(p, [2.3], [2.1], quiver = ([-0.8], [-0.3]), linewidth = 0.5, color = :black)
    annotate!(p, 2.2, 1.7, text(L"z=0", pointsize = 7, halign = :left, valign = :top))
    annotate!(
        p,
        1.6,
        0.75,
        text(L"z=9\xi_{c0}", pointsize = 7, halign = :left, valign = :top),
    )
    annotate!(
        p,
        1.6,
        0.35,
        text(L"z=5\xi_{c0}", pointsize = 7, halign = :left, valign = :top),
    )
    annotate!(
        p,
        -1.7,
        4.5,
        text(
            L"\mathbf{c}",
            pointsize = 10,
            color = :black,
            halign = :left,
            valign = :bottom,
        ),
    )
    plot!(p, legend = false, framestyle = :box, ymirror = false)
    return p
end

function fig1()
    println("setting up fig1")
    u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist = fig1_setup()
    println("plotting imaginary theta")
    pa = fig1a(u, pSolver, pStackup, tlist, qlist)
    plot!(
        pa,
        xlim = (0, sum(pStackup.l)),
        xlabel = "",
        xticks = :none,
        left_margin = -2mm,
        yticks = ([0, pi / 4, pi / 2], [L"0", L"\frac{\pi}{4}", L"\frac{\pi}{2}"]),
    )
    println("plotting DOS vs x")
    pb = fig1b(u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist)
    plot!(pb, title = "", colorbar = false, left_margin = -2mm, bottom_margin = -2mm)
    println("plotting DOS at a few x for different currents")
    pc = fig1c(u, theta, pSolver, pSolverReAx, pStackup, tlist, qlist, Elist)
    plot!(pc, ylim = (0, 4.7), bottom_margin = -2mm, left_margin = -2mm)
    p = plot(pa, pb, pc, layout = @layout [[a{0.4h}; b{0.6h}] c{0.37w}])
    resize_fig!(p, (6, 8))
    plot!(p, dpi = 600)
    savefig("images/fig1.pdf")
    return p
end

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

function chebyshev_arb_values(uhat_k::Vector{<:Number}, grid::Vector{Float64})
    u_n = Array{eltype(uhat_k)}(undef, length(grid))
    for (n, x) in enumerate(grid)
        u_n[n] = 0
        for (k, uhk) in enumerate(uhat_k)
            u_n[n] += uhk * cos((k - 1) * acos(x))
        end
    end
    return u_n
end

function run_benchmark(
    pSolverRef::SolverParameters,
    pSolverTrials::Array{SolverParameters},
    pStackups::Array{StackupParameters},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    benchmark::Bool,
)::Tuple{Array{Float64},Array{Any}}
    err = zeros(length(pStackups), length(pSolverTrials), length(tlist), length(qlist))
    performance =
        Array{Any}(nothing, length(pStackups), length(pSolverTrials), length(tlist))
    if !pSolverRef.use_spectral
        error("non-spectral method for reference solution not implemented yet")
    end
    for (istack, pStackup) in enumerate(pStackups)
        # compute reference solution
        println("computing benchmark for stackup $(istack)/$(length(pStackups))")
        println(pSolverRef.N_grid)
        println(pSolverRef.N_energy)
        u_ref, converged, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 20, pSolverRef, pStackup, false)
        if !converged
            error("FATAL ERROR, DID NOT CONVERGE FOR REFERENCE SOLUTION")
        end
        for (isolve, pSolver) in enumerate(pSolverTrials)
            # compute trial solution
            println("    solving once to get solution")
            println("    N_grid = $(pSolver.N_grid), N_energy = $(pSolver.N_energy)")
            println("    spectral = $(pSolver.use_spectral)")
            println(
                "    weights, nodes = [$(pSolver.matsubara_weights[1])...$(pSolver.matsubara_weights[end])], [$(pSolver.energies[1])...$(pSolver.energies[end])], ",
            )
            try
                u, converged, _, _, _ =
                    solve_usadel_matsubara(tlist, qlist, 20, pSolver, pStackup, false)
                # compute err by comparing Theta(omega_0)
                println("      computing err")
                for (ti, t) in enumerate(tlist)
                    for (qi, q) in enumerate(qlist)
                        _, theta_ref = split_uhat(u_ref[:, ti, qi], pSolverRef, pStackup)
                        _, theta = split_uhat(u[:, ti, qi], pSolver, pStackup)
                        # only compare first Matsubara frequency
                        theta_ref = theta_ref[:, 1, :]
                        theta = theta[:, 1, :]
                        norm_ref = 0
                        theta_to_coeffs!(theta_ref, pSolverRef, pStackup)
                        if pSolver.use_spectral
                            # compare coefficients
                            theta_to_coeffs!(theta, pSolver, pStackup)
                            N = pSolver.N_grid
                            for layer = 1:pStackup.num_layer
                                err[istack, isolve, ti, qi] += norm(
                                    theta_ref[1:pSolver.N_grid, layer] - theta[:, layer],
                                    2,
                                )
                                norm_ref += norm(theta_ref[1:pSolver.N_grid, layer], 2)
                            end
                        else
                            # interpolate reference onto grid by directly evaluating Chebyshev expansion of reference
                            x_fd = collect(range(-1, 1, pSolver.N_grid))
                            for layer = 1:pStackup.num_layer
                                interp_ref = chebyshev_arb_values(theta_ref[:, layer], x_fd)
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
                    println(
                        "      maximum err (t=$t) $(maximum(err[istack, isolve, ti, :]))",
                    )
                    println(
                        "      minimum err (t=$t) $(minimum(err[istack, isolve, ti, :]))",
                    )
                end
                # benchmark
                if benchmark
                    println("      benchmarking")
                    for (ti, t) in enumerate(tlist)
                        tlist_short = [t]
                        performance[istack, isolve, ti] = @benchmark solve_usadel_matsubara(
                            $tlist_short,
                            $qlist,
                            20,
                            $pSolver,
                            $pStackup,
                            false,
                        )
                        display(performance[istack, isolve, ti])
                    end
                end
            catch TaskFailedException
                println("  FAILED TO CONVERGE")
                err[istack, isolve, :, :] .= NaN
                performance[istack, isolve, :] .= nothing
            end
        end
    end
    return err, performance
end

function compare_discretization(
    pStackups,
    tlist,
    qlist,
    N_energy,
    N_angle,
    quadrature,
    benchmark,
)
    # grid discretization sweep
    N_grid_US = 2 .^ (2:1:7)
    N_grid_FD = 2 .^ (3:1:9)
    # solver options
    pNewton = IterativeParameters(1e-9, 0, 20)
    pGCR = IterativeParameters(1e-9, 0, 150)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-9, true)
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
    pSolverTrials = Array{SolverParameters}(undef, length(N_grid_US) + length(N_grid_FD))
    n = 1
    for N in N_grid_US
        pSolverTrials[n] =
            SolverParameters(N, N_energy, N_angle, pJFNK, :ultraspherical, quadrature)
        n += 1
    end
    for N in N_grid_FD
        pSolverTrials[n] =
            SolverParameters(N, N_energy, N_angle, pJFNK, :finitedifference, quadrature)
        n += 1
    end
    error, performance =
        run_benchmark(pSolverRef, pSolverTrials, pStackups, tlist, qlist, benchmark)
    fname = "data/error_discretization_$(Dates.now()).jld2"
    jldsave(fname; pSolverRef, pSolverTrials, pStackups, tlist, qlist, error, performance)
    return fname, error, performance
end

function compare_quadrature(
    pStackups,
    tlist,
    qlist,
    N_grid,
    N_energy_max,
    N_energy_ref,
    N_angle,
    discretization,
    benchmark,
)
    # energy discretization sweep
    log2_max = log2(N_energy_max)
    N_unitspace = unique(Int.(round.(2 .^ range(1, log2_max, 7))))
    N_monieneven = unique(Int.(round.(2 .^ range(1, log2_max, 7))))
    N_monien = unique(Int.(round.(2 .^ range(1, log2_max, 7))))
    N_monienfrac = unique(Int.(round.(2 .^ range(1, log2_max, 7))))
    # solver options
    pNewton = IterativeParameters(1e-9, 0, 20)
    pGCR = IterativeParameters(1e-9, 0, 1000)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-9, true)
    # configurations for reference solutions
    pSolverRef =
        SolverParameters(N_grid, N_energy_ref, N_angle, pJFNK, discretization, :monienfrac)
    # generate solver trials
    pSolverTrials = Array{SolverParameters}(
        undef,
        length(N_monienfrac) +
        length(N_monien) +
        length(N_monieneven) +
        length(N_unitspace),
    )
    n = 1
    for N in N_monienfrac
        pSolverTrials[n] =
            SolverParameters(N_grid, N, N_angle, pJFNK, discretization, :monienfrac)
        n += 1
    end
    for N in N_monien
        pSolverTrials[n] =
            SolverParameters(N_grid, N, N_angle, pJFNK, discretization, :monien)
        n += 1
    end
    for N in N_monieneven
        pSolverTrials[n] =
            SolverParameters(N_grid, N, N_angle, pJFNK, discretization, :monieneven)
        n += 1
    end
    for N in N_unitspace
        pSolverTrials[n] =
            SolverParameters(N_grid, N, N_angle, pJFNK, discretization, :unitspace)
        n += 1
    end
    error, performance =
        run_benchmark(pSolverRef, pSolverTrials, pStackups, tlist, qlist, benchmark)
    fname = "data/error_quadrature_$(Dates.now()).jld2"
    jldsave(fname; pSolverRef, pSolverTrials, pStackups, tlist, qlist, error, performance)
    return fname, error, performance
end

function hash_solver(pSolver)
    spectral = pSolver.use_spectral
    return (spectral, pSolver.sum_type)
end

function all_equal(v)
    return all(y -> y == v[1], v)
end

function plot_benchmark(fname, benchmarked, vs_memory)
    p = plot()
    if vs_memory
        p2 = plot()
    end
    markercycle = [:rect, :circ, :utriangle]
    jldopen(fname, "r") do file
        pSolverTrials = file["pSolverTrials"]
        pStackups = file["pStackups"]
        tlist = file["tlist"]
        qlist = file["qlist"]
        error = file["error"]
        performance = file["performance"]
        N = max(Int(ceil(length(tlist) * 1.7)), 3)
        palettes = [:GnBu, :OrRd, :RdPu, :BuPu]
        colors = [palette(cgrad(p), N)[(end-length(tlist)):end] for p in palettes]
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
            for (ti, t) in enumerate(tlist)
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
                            length(tlist) / length(qlist),
                        )
                        push!(
                            memory[key],
                            performance[istack, isolve, ti].memory / (1024)^2 /
                            length(tlist) / length(qlist),
                        )
                    end
                    for i = 1:length(sweeps)
                        plot!(
                            p,
                            errors[sweep_key[i]],
                            benchmarked ? time[sweep_key[i]] : size[sweep_key[i]],
                            color = ti,
                            palette = colors[(i-1)%length(colors)+1],
                            markershape = markercycle[(istack-1)%length(markercycle)+1],
                            xaxis = :log,
                            yaxis = :log,
                            xticks = 10.0 .^ (-16:4:0),
                            yticks = 10.0 .^ (-3:1:4),
                        )
                        if vs_memory
                            plot!(
                                p2,
                                errors[sweep_key[i]],
                                memory[sweep_key[i]],
                                color = ti,
                                linestyle = :dash,
                                palette = colors[(i-1)%length(colors)+1],
                                markershape = markercycle[(istack-1)%length(markercycle)+1],
                                xaxis = :log,
                                yaxis = :log,
                                xticks = 10.0 .^ (-16:4:0),
                                yticks = 10.0 .^ (1:1:6),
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
        return plot(p, p2, layout = (2, 1))
    else
        return p
    end
end

function fig2_gendata(benchmark = true)
    N_energy = 5
    quadrature = :monienfrac
    compare_discretization(
        [make_stackups()[1]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_energy,
        quadrature,
        benchmark,
    )
    N_energy = 20
    quadrature = :monienfrac
    compare_discretization(
        [make_stackups()[1]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_energy,
        quadrature,
        benchmark,
    )
    N_energy = 5
    quadrature = :monienfrac
    compare_discretization(
        [make_stackups()[2]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_energy,
        quadrature,
        benchmark,
    )
    N_energy = 32
    quadrature = :monienfrac
    return compare_discretization(
        [make_stackups()[2]],
        [0.01, 0.1, 0.5],
        [0.0],
        N_energy,
        quadrature,
        benchmark,
    )
end

function fig2()
    # compare discretization (ultraspherical spectral vs finite difference)
    p = plot_benchmark("data/error_discretization_2025-06-22T14:43:09.069.jld2", true, true)
    #resize_fig!(p, (6, 8))
    #plot!(p, dpi = 600)
    #savefig("images/fig2.pdf")
    return p
end

function fig3_gendata(benchmark = true)
    discretization = :ultraspherical
    # larger N_grid doesn't work, presumably since it needs larger Matsubara
    # frequency to see roll-off near interface
    N_grid = 128
    compare_quadrature(
        [make_stackups()[1]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        20,
        24,
        discretization,
        benchmark,
    )
    # can do up to 512
    N_grid = 512
    compare_quadrature(
        [make_stackups()[2]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        32,
        40,
        discretization,
        benchmark,
    )
    N_grid = 4
    return compare_quadrature(
        [make_stackups()[3]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        40,
        50,
        discretization,
        benchmark,
    )
end

function fig4()
    # stackup config
    pStackup = make_stackups()[4]
    # solver config
    N_grid = 256
    N_energy = 10
    N_angle = 10
    pNewton = IterativeParameters(1e-9, 0, 20)
    pGCR = IterativeParameters(1e-9, 0, 500)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-7, 1e-9, true)
    pSolver =
        SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monienfrac)
    # solve
    u, converged, _, _, _ =
        solve_usadel_matsubara([0.9], [0.0], 20, pSolver, pStackup, false)
    theta = u[Usadel.slice_theta(pSolver, pStackup)]
    p = plot()
    N = Int(ceil(pSolver.N_energy * 1.2))
    colors = palette(cgrad(:default), N, rev = true)[(end-pSolver.N_energy):end]
    for ne = pSolver.N_energy:-1:1
        ne_slice = Usadel.slice_theta_ne(pSolver, pStackup, ne)
        # just do first layer
        thetahat = theta[ne_slice[Usadel.slice_theta_layer(pSolver, 1)]]
        plot!(p, abs.(thetahat ./ thetahat[1]), color = ne, palette = colors, yaxis = :log)
    end
    xlabel!(p, L"k")
    ylabel!(p, L"\hat\Theta_k(\omega_n)/\hat\Theta_k(\omega_0)")
    plot!(p, legend = false, yticks = 10.0 .^ (-20:4:0), ylim = (1e-21, 1e1))
    p2 = plot()
    plot_f!(
        p2,
        u,
        [0.1],
        [0.0],
        1,
        pSolver,
        pStackup,
        false,
        false,
        plot_def_f_theta,
        L"\Theta(x,\omega_n)",
        colors = colors,
    )
    plot!(p2, legend = false)
    return plot(p, p2)
end

function unitspace(N)
    Usadel._unit_space_setup(N)
    return nothing
end
function expprune(N, N_max)
    Usadel._exp_prune_setup(N, N_max)
    return nothing
end
function sparseir(N, accuracy)
    ir_basis, _ = Usadel._sparse_ir_est_accuracy(N, accuracy)
    Usadel._sparse_ir_setup(ir_basis)
    return nothing
end
#function monieneven(N)
#    Usadel.monien_general(N, 2.0, 2.0)
#    nothing
#end
function monien(N)
    Usadel.monien_general(N, 2.0, 1.0)
    return nothing
end
function monienfrac(N)
    Usadel.monien_general(N, 1.5, 0.5)
    return nothing
end

function monieneven(N::Int)
    mu_0 = (pi^2) / 6

    # construct Jacobi matrix
    a_n = (2 * pi^2) ./ ((1:4:(4*N-3)) .* (5:4:(4*N+1)))
    a_n[1] = pi^2 / 15
    b_n = (pi^4) ./ ((3:4:(4*N-5)) .* ((5:4:(4*N-3)) .^ 2) .* (7:4:(4*N-1)))
    J = spdiagm(-1 => sqrt.(b_n), 0 => a_n, 1 => sqrt.(b_n))

    # not necessarily the fastest way, but it gets the job done
    lambda, v = eigen(Array(J))

    # normal Golub-Welsh:
    # x_k = lambda
    # w_k = mu_0 .* (v[1, :]) .^ 2
    #
    # however, because p_n(z) are orthogonal polynomials in z = 1/k^2,
    # x_k = 1/sqrt(lambda)
    # w_k are scaled as well by 1/lambda (1/sqrt(lambda)^2)

    x_k = 1 ./ sqrt.(lambda)
    w_k = (mu_0 ./ lambda) .* (v[1, :]) .^ 2
    # abscissae in increasing order
    reverse!(x_k)
    reverse!(w_k)
    # don't actually return anything since we're just benchmarking
    return nothing
end

function benchmark_matsubara_setups(N_list)
    # time each technique for setting up quadratures
    time = Array{Float64}(undef, length(N_list), 6)
    memory = Array{Float64}(undef, length(N_list), 6)
    progress = Progress(length(N_list) * 6; dt = 0.1, showspeed = true)
    f_list = [unitspace; expprune; sparseir; monieneven; monien; monienfrac]
    for (n, N) in enumerate(N_list)
        N_max = Usadel.monien_general(max(1, Int(round(log(N)))), 2.0, 1.0)[1][end]
        for (i, f) in zip(1:6, f_list)
            if i == 2
                f(N, N_max)
                b = @benchmarkable $f($N, $N_max)
            elseif i == 3
                _, accuracy = Usadel._sparse_ir_est_accuracy(N, 1e-2)
                f(N, accuracy)
                b = @benchmarkable $f($N, $accuracy)
            else
                f(N)
                b = @benchmarkable $f($N)
            end
            result = run(b, seconds = 0.01, samples = 1)
            time[n, i] = minimum(result).time / 1e9
            memory[n, i] = median(result).memory
            next!(progress)
        end
    end
    fname = "data/quadrature_setup_$(Dates.now()).jld2"
    func_names = ["$(f)" for f in f_list]
    jldsave(fname; N_list, time, memory, func_names)
    return fname
end

function plot_matsubara_setups(fname)
    p_time = plot()
    p_memory = plot()
    markers = [:rect, :hexagon, :dtriangle, :diamond, :circ, :utriangle]
    jldopen(fname, "r") do file
        N_list = file["N_list"]
        func_names = file["func_names"]
        time = file["time"]
        memory = file["memory"]
        for (i, f) in zip(1:6, func_names)
            plot!(p_time, N_list, time[:, i], label = f, markershape = markers[i])
            plot!(
                p_memory,
                N_list,
                memory[:, i] / 2^20,
                label = f,
                markershape = markers[i],
            )
        end
        plot!(p_time, yaxis = :log)
        lims = [f(l) for (f, l) in zip((floor, ceil), log10.(ylims(p_time)))]
        plot!(
            p_time,
            yaxis = :log,
            yticks = 10.0 .^ (lims[1]:1:lims[2]),
            ylabel = "runtime [s]",
            legend = :bottomright,
        )
        plot!(p_memory, yaxis = :log)
        lims = [f(l) for (f, l) in zip((floor, ceil), log10.(ylims(p_memory)))]
        return plot!(
            p_memory,
            yticks = 10.0 .^ (lims[1]:1:lims[2]),
            ylabel = "memory [MiB]",
            legend = :bottomright,
        )
    end
    return plot(p_time, p_memory)
end

function benchmark_fixed_point_vs_simultaneous()
    N_grid = 16
    N_energy = 4
    pNewton = IterativeParameters(1e-11, 0, 20)
    pGCR = IterativeParameters(1e-10, 0, 200)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-9, 1e-10, true)
    pSolver = SolverParameters(N_grid, N_energy, pJFNK, :ultraspherical, :monienfrac)
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    n = Material(1.5 * s0.n, 0.2 * s0.rho, s0.xi, 0.0)
    s1 = Material(s0.n, s0.rho, 4 * s0.xi, s0.Tc)
    s1a = Material(s0.n, s0.rho, 4 * s0.xi, 0.8 * s0.Tc)
    pStackup = StackupParameters([s1, n, s1a], [1.0, 1.0], [1.0, 1.0], :inplane)

    qlist = [0.5]
    tlist = [0.1]

    # compute reference uhat, allowing solver to converge
    uhat_ref, _, converged, _, _, newton_err = solve_usadel_matsubara(
        tlist,
        qlist,
        1,
        pSolver,
        pStackup,
        false;
        allow_unconverged = false,
    )

    N_newton_list = 1:length(newton_err[1, 1])-1
    error_simultaneous = zeros(length(N_newton_list))
    time_simultaneous = similar(error_simultaneous)

    for (n, N_newton) in enumerate(N_newton_list)
        pNewton_cutoff = IterativeParameters(1e-9, 0, N_newton)
        pJFNK_cutoff = JFNKParameters(pNewton_cutoff, pGCR, 1e-9, 1e-10, true)
        pSolver_cutoff =
            SolverParameters(N_grid, N_energy, pJFNK_cutoff, :ultraspherical, :monienfrac)
        uhat_cutoff, _, _, _, _, _ = solve_usadel_matsubara(
            tlist,
            qlist,
            1,
            pSolver_cutoff,
            pStackup,
            false;
            allow_unconverged = true,
            suppress_warning = true,
        )
        error_simultaneous[n] = norm(uhat_cutoff - uhat_ref, 2)
        b = @benchmarkable solve_usadel_matsubara(
            $tlist,
            $qlist,
            1,
            $pSolver_cutoff,
            $pStackup,
            false;
            allow_unconverged = true,
            suppress_warning = true,
        )
        result = run(b, seconds = 2, samples = 1000)
        time_simultaneous[n] = minimum(result).time / 1e9
    end

    # solve once with fixed point
    _, _, _, newton_err = Usadel.solve_usadel_matsubara_fixed_point(
        tlist,
        qlist,
        1000,
        pSolver,
        pStackup,
        false,
    )
    max_fixed_point = length(newton_err[1, 1])
    N_fixed_point_list = unique(Int.(round.(10.0 .^ range(0, log10(max_fixed_point), 10))))
    error_fixed_point = zeros(length(N_fixed_point_list))
    time_fixed_point = similar(error_fixed_point)

    for (n, N_fixed_point) in enumerate(N_fixed_point_list)
        uhat_cutoff, _, _, newton_err = Usadel.solve_usadel_matsubara_fixed_point(
            tlist,
            qlist,
            N_fixed_point,
            pSolver,
            pStackup,
            false;
            allow_unconverged = true,
            suppress_warning = true,
        )
        error_fixed_point[n] = norm(uhat_cutoff - uhat_ref, 2)
        b = @benchmarkable Usadel.solve_usadel_matsubara_fixed_point(
            $tlist,
            $qlist,
            $N_fixed_point,
            $pSolver,
            $pStackup,
            false;
            allow_unconverged = true,
            suppress_warning = true,
        )
        result = run(b, seconds = 2, samples = 1000)
        time_fixed_point[n] = minimum(result).time / 1e9
    end
    fname = "data/fixed_point_vs_simultaneous_$(Dates.now()).jld2"
    jldsave(
        fname;
        pStackup,
        N_grid,
        N_energy,
        time_simultaneous,
        error_simultaneous,
        time_fixed_point,
        error_fixed_point,
    )
    return fname
end

function plot_fixed_point_vs_simultaneous(fname)
    p = plot()
    jldopen(fname, "r") do file
        time_simultaneous = file["time_simultaneous"]
        error_simultaneous = file["error_simultaneous"]
        time_fixed_point = file["time_fixed_point"]
        error_fixed_point = file["error_fixed_point"]
        plot!(
            p,
            time_simultaneous * 1e3,
            error_simultaneous,
            label = "simultaneous",
            markershape = :circ,
        )
        plot!(
            p,
            time_fixed_point * 1e3,
            error_fixed_point,
            label = "fixed point",
            markershape = :rect,
        )
        plot!(p, yaxis = :log)
        lims = [f(l) for (f, l) in zip((floor, ceil), log10.(ylims(p)))]
        print(lims)
        plot!(p, ylim = 10.0 .^ lims, yticks = 10.0 .^ (lims[1]:2:lims[2]))
        plot!(p, xlabel = "runtime [ms]")
        return plot!(p, ylabel = "relative error")
    end
    return p
end

function quadrature_distribution(N_energy)
    pNewton = IterativeParameters(1e-9, 0, 20)
    pGCR = IterativeParameters(1e-9, 0, 500)
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-9, 1e-10, true)
    markers = [:rect; :hexagon; :dtriangle; :diamond; :circ; :utriangle]
    techniques = [:unitspace; :expprune; :sparseir; :monieneven; :monien; :monienfrac]
    p = plot()
    for (marker, technique) in zip(markers, techniques)
        pSolver = SolverParameters(4, N_energy, pJFNK, :finitedifference, technique)
        plot!(p, 2 * pSolver.energies .- 1, label = "$(technique)", markershape = marker)
    end
    plot!(p, xlabel = L"k", ylabel = L"\omega_k/\pi t")
    plot!(p, yaxis = :log)
    lims = [f(l) for (f, l) in zip((floor, ceil), log10.(ylims(p)))]
    plot!(p, yticks = 10.0 .^ (lims[1]:1:lims[2]), legend = :left)
    return p
end
