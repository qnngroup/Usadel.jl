function setup_intro_fig_mkid()
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    s1 = Material(s0.n, s0.rho, 5 * s0.xi, s0.Tc)
    pStackups = [StackupParameters(s0, :inplane)]
    U_0 = 2.4e-28
    for t2 in (0.1, 0.3, 1)
        s2 = Material(1.0 * s0.n, 0.1 * s0.rho, t2 * s0.xi, 0.2 * s0.Tc)
        push!(pStackups, StackupParameters([s1, s2], [U_0], :inplane))
    end
    pJFNK = JFNKParameters(20, 50)
    pSolver = SolverParameters(16, 10, 10, pJFNK, :ultraspherical, :monien)
    N_color = Int(ceil(length(pStackups) * 1.3))
    p = palette(cgrad(:default), N_color + 3, rev = true)[(end-N_color):(end-2)]
    tlist = [0.1]
    return pStackups, pSolver, tlist, p
end

function intro_fig_mkid_jq()
    p = plot()
    pStackups, pSolver, tlist, palette = setup_intro_fig_mkid()
    plot!(p, palette = palette)
    qlist = collect(range(0.0, 1.0, 51))
    progress = Progress(length(pStackups); dt = 0.1, showspeed = true)
    for (istack, pStackup) in enumerate(pStackups)
        uhat, _, _, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 10, pSolver, pStackup, false)
        current = calculate_current(uhat, tlist, qlist, pSolver, pStackup)[1, :]
        plot!(
            p,
            qlist,
            current,
            label = L"d_{S^{\prime}} = %$(pStackup.num_layer == 1 ? 0 : pStackup.l[end])",
            color = istack,
            markershape = :circ,
            markersize = 2,
        )
        next!(progress)
    end
    plot!(p, xlabel = L"q\xi_{c0}")
    plot!(p, ylabel = L"j/j_{d,S}")
    plot!(p, xlim = (-0.02, 1.02))
    plot!(p, ylim = (-0.02, 1.02))
    plot!(p, framestyle = :box)
    plot!(
        p,
        legend = false,
        xticks = [0, 1],
        yticks = [0, 1],
        xminorgrid = true,
        yminorgrid = true,
    )
    resize_fig!(p, (3.6, 3.0))
    savefig(p, "images/intro_fig_jq.pdf")
    return p
end

function intro_fig_mkid_gap(p)
    pStackups, pSolver, tlist, colors = setup_intro_fig_mkid()
    qlist = collect(range(0.0, 0.1, 5))
    # create new palette
    new_palette = Vector{RGBA{Float64}}()
    for color in colors
        grad = cgrad([color, RGBA(0.5, 0.5, 0.5)], [0.1, 0.7, 0.9])
        new_colors = palette(grad, length(qlist) + 1, rev = true)[2:end]
        for p in new_colors
            push!(new_palette, p)
        end
    end
    plot!(p, palette = new_palette)
    progress = Progress(length(pStackups); dt = 0.1, showspeed = true)
    for (istack, pStackup) in enumerate(pStackups)
        pSolverReAx = SolverParameters(pSolver, collect(range(0.001, 2, 51)))
        uhat, qtilde, _, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 10, pSolver, pStackup, false)
        dos = zeros(length(qlist), pSolverReAx.N_energy)
        uhat_reax, _, _, _, _ = solve_usadel_realaxis(
            uhat,
            qtilde,
            tlist,
            qlist,
            20,
            pSolverReAx,
            pStackup,
            false,
        )
        for (ne, E) in enumerate(pSolverReAx.energies)
            s_theta = Usadel.slice_theta(pSolverReAx, pStackup)
            s_theta = s_theta[Usadel.slice_greens_func_energy(pSolverReAx, pStackup, ne)]
            s_theta =
                s_theta[Usadel.slice_greens_func_layer(pSolverReAx, pStackup.num_layer)]
            # get greens function on exterior surface of S' layer
            # or top of S layer if S' layer is absent
            for qi = 1:length(qlist)
                theta_sprime = pSolver.dirichlet[2]' * uhat_reax[s_theta, 1, qi]
                dos[qi, ne] = Float64(real(cos(theta_sprime)))
            end
        end
        for qi = 1:length(qlist)
            if qi == length(qlist)
                label =
                    L"d_{S^{\prime}} = %$(pStackup.num_layer == 1 ? 0 : pStackup.l[end])"
            else
                label = ""
            end
            plot!(
                p,
                dos[qi, :],
                pSolverReAx.energies / 1.76,
                label = label,
                color = (istack - 1) * length(qlist) + qi,
                markershape = :circ,
                markersize = 2,
            )
        end
        next!(progress)
    end
    plot!(p, xlabel = L"N_{qp}(\omega,z=d_{S^{\prime}})/N_{qp,0}")
    plot!(p, ylabel = L"\hbar\omega/\Delta_0")
    plot!(p, xlim = (-0.05, 6.05))
    plot!(p, ylim = (-0.01, 1.1))
    plot!(p, framestyle = :box)
    return p
end

function intro_fig_mkid_gap_vs_j(p)
    # plot energy gap vs bias current for different thicknesses of SS' layer
    # goes from plain S to SS' with thick S'
    pStackups, pSolver, tlist, palette = setup_intro_fig_mkid()
    plot!(p, palette = palette)
    N_q = 30
    qdep = 1.0
    last_gap = 1.8
    progress = Progress(length(pStackups); dt = 0.1, showspeed = true)
    for (istack, pStackup) in enumerate(pStackups)
        pSolverReAx =
            SolverParameters(pSolver, collect(range(0.001 * last_gap, last_gap, 80)))
        # first solve over qlist so we can get the depairing current
        qlist = collect(range(0, 1.1 * qdep, N_q))
        uhat, _, _, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 10, pSolver, pStackup, false)
        current = calculate_current(uhat, tlist, qlist, pSolver, pStackup)[1, :]
        depairing_index = argmax(current)
        idep = current[depairing_index]
        # update depairing momentum
        qdep = qlist[depairing_index]
        # now solve up to depairing momentum with coarse qlist to get the gapless current
        qlist = collect(range(0, qdep, N_q))
        local dos, gap
        q_gapless = qdep
        s_theta = Usadel.slice_theta(pSolverReAx, pStackup)
        s_theta = s_theta[Usadel.slice_greens_func_energy(pSolverReAx, pStackup, 2)]
        s_theta = s_theta[Usadel.slice_greens_func_layer(pSolverReAx, pStackup.num_layer)]
        for i = 1:2
            uhat, qtilde, _, _, _, _ =
                solve_usadel_matsubara(tlist, qlist, 10, pSolver, pStackup, false)
            current = calculate_current(uhat, tlist, qlist, pSolver, pStackup)[1, :]
            dos = zeros(length(qlist), pSolverReAx.N_energy)
            gap = -1 * ones(length(qlist))
            num_q_done = 0
            for (ne, E) in enumerate(pSolverReAx.energies)
                pSolverReAxSingle = SolverParameters(pSolver, [0.01, E])
                uhat_reax, _, _, _, _ = solve_usadel_realaxis(
                    uhat,
                    qtilde,
                    tlist,
                    qlist[1:(end-num_q_done)],
                    20,
                    pSolverReAxSingle,
                    pStackup,
                    false,
                )
                for qi = 1:(length(qlist)-num_q_done)
                    # get greens function on exterior surface of S' layer
                    # or top of S layer if S' layer is absent
                    theta_sprime = pSolver.dirichlet[2]' * uhat_reax[s_theta, 1, qi]
                    dos[qi, ne] = Float64(real(cos(theta_sprime)))
                end
                if dos[end-num_q_done, ne] > 1e-10
                    num_q_done += 1
                end
                if num_q_done == length(qlist)
                    break
                end
            end
            for (ne, E) in enumerate(pSolverReAx.energies)
                for qi = 1:length(qlist)
                    if (gap[qi] < 0) & (dos[qi, ne] > 1e-10)
                        gap[qi] = pSolverReAx.energies[max(1, ne - 1)]
                    end
                end
            end
            for qi = length(qlist):-1:1
                if gap[qi] < 1e-2
                    q_gapless = qlist[qi]
                end
            end
            q0 = min(q_gapless, qdep)
            if q0 < qdep
                qlist = [collect(range(0, q0, N_q)); collect(range(q0, qdep, div(N_q, 2)))]
            else
                qlist = collect(range(0, qdep, N_q))
            end
            pSolverReAx =
                SolverParameters(pSolver, collect(range(0.001 * last_gap, last_gap, 80)))
        end
        last_gap = abs(gap[1])
        plot!(
            p,
            current/idep,
            gap / 1.76,
            label = L"d_{S^{\prime}} = %$(pStackup.num_layer == 1 ? 0 : pStackup.l[end])",
            color = istack,
            markershape = :circ,
            markersize = 2,
        )
        next!(progress)
    end
    plot!(p, xlabel = L"j/j_{d,0}")
    plot!(p, ylabel = L"\hbar\omega_g(z=d_{S^{\prime}})/\Delta_0")
    plot!(p, xlim = (-0.01, 1.01))
    plot!(p, ylim = (-0.01, 1.1))
    plot!(p, framestyle = :box)
    return p
end

function intro_fig()
    println("plotting DOS for different stackups")
    pStackups, _, _, colors = setup_intro_fig_mkid()
    pa = plot()
    intro_fig_mkid_gap(pa)
    plot!(pa, legend = false)
    plot!(
        pa,
        legend = false,
        xticks = [0, 2, 4, 6],
        yticks = [0, 1],
        yminorgrid = true,
        xminorgrid = true,
        xminorticks = 2,
        yminorticks = 5,
    )
    quiver!(pa, [0.8], [0.40], quiver = ([0.0], [-0.2]), color = :black)
    annotate!(
        pa,
        1.2,
        0.15,
        text(
            L"j\uparrow",
            pointsize = 7,
            halign = :left,
            valign = :bottom,
            color = :black,
            family = "Computer Modern",
        ),
    )
    plot!(
        pa,
        Shape([(3.5, 0.1), (5.8, 0.1), (5.8, 0.73), (3.5, 0.73)]),
        fillcolor = :white,
        linewidth = 0.5,
    )
    for (istack, pStackup) in enumerate(pStackups)
        grad = cgrad([colors[istack], RGBA(0.5, 0.5, 0.5)], [0.1, 0.7, 0.9])
        new_colors = palette(grad, 5 + 1, rev = true)[2:end]
        plot!(
            pa,
            [4.0, 4.25, 4.5],
            (0.6-0.1*istack)*ones(3),
            palette = new_colors,
            color = [1, 3, 5],
            markershape = :circ,
            markersize = 2,
        )
        annotate!(
            pa,
            4.8,
            0.6-0.1*istack,
            text(
                L"%$(round(pStackup.num_layer == 1 ? 0 : pStackup.l[end], sigdigits=2))",
                pointsize = 6,
                halign = :left,
                valign = :vcenter,
                color = :black,
                family = "Computer Modern",
            ),
        )
    end
    annotate!(
        pa,
        4.7,
        0.64,
        text(
            L"d_{S^{\prime}}/\xi_{c0}",
            pointsize = 7,
            halign = :hcenter,
            valign = :vcenter,
            color = :black,
            family = "Computer Modern",
        ),
    )
    println("plotting gap vs. current for different stackups")
    pb = plot()
    intro_fig_mkid_gap_vs_j(pb)
    plot!(
        pb,
        legend = false,
        xticks = [0, 1],
        yticks = [0, 1],
        xminorgrid = true,
        yminorgrid = true,
    )
    p = plot(pa, pb)
    resize_fig!(p, (7, 4))
    savefig(p, "images/intro_fig.pdf")
    return p
end
