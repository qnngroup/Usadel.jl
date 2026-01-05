function setup_intro_fig_mkid()
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    s1 = Material(s0.n, s0.rho, 5 * s0.xi, s0.Tc)
    pStackups = [StackupParameters(s1, :inplane)]
    for t2 in (0.1, 0.3, 1, 3)
        s2 = Material(1.0 * s0.n, 0.1 * s0.rho, t2 * s0.xi, 0.1 * s0.Tc)
        push!(pStackups, StackupParameters([s1, s2], [1.0], [1e9], :inplane))
    end
    pJFNK = JFNKParameters(20, 100)
    pSolver = SolverParameters(32, 8, pJFNK, :ultraspherical, :monienfrac)
    N_color = Int(ceil(length(pStackups) * 1.3))
    p = palette(cgrad(:default), N_color + 3, rev = true)[(end-N_color):(end-2)]
    return pStackups, pSolver, p
end

function intro_fig_mkid_jq(p)
    pStackups, pSolver, palette = setup_intro_fig_mkid()
    plot!(p, palette = palette)
    tlist = [0.2]
    qlist = collect(range(0.0, 1.0, 51))
    progress = Progress(length(pStackups); dt = 0.1, showspeed = true)
    for (istack, pStackup) in enumerate(pStackups)
        uhat, _, _, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 10, pSolver, pStackup, false)
        current = calculate_current(uhat, tlist, qlist, pSolver, pStackup)[:, 1]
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
    plot!(p, ylabel = L"j/j_{d,0}")
    plot!(p, framestyle = :box)
    return p
end

function intro_fig_mkid_gap(p)
    pStackups, pSolver, colors = setup_intro_fig_mkid()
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
    tlist = [0.1]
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
    plot!(p, xlabel = L"N_{qp}(\omega)/N_{qp,0}")
    plot!(p, ylabel = L"\omega/\Delta_0")
    plot!(p, xlim = (-0.05, 5.05))
    plot!(p, ylim = (-0.01, 1.01))
    plot!(p, framestyle = :box)
    return p
end

function intro_fig_mkid_gap_vs_j(p)
    # plot energy gap vs bias current for different thicknesses of SS' layer
    # goes from plain S to SS' with thick S'
    pStackups, pSolver, palette = setup_intro_fig_mkid()
    plot!(p, palette = palette)
    N_q = 51
    qlist = collect(range(0.0, 1.0, N_q))
    tlist = [0.1]
    last_gap = 1.8
    progress = Progress(length(pStackups); dt = 0.1, showspeed = true)
    for (istack, pStackup) in enumerate(pStackups)
        pSolverReAx =
        #SolverParameters(pSolver, collect(range(0.001 * last_gap, last_gap, 801)))
            SolverParameters(pSolver, collect(range(0.001 * last_gap, last_gap, 201)))
        uhat, qtilde, _, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 10, pSolver, pStackup, false)
        current = calculate_current(uhat, tlist, qlist, pSolver, pStackup)[:, 1]
        gap = -1 * ones(length(qlist))
        dos = zeros(length(qlist), pSolverReAx.N_energy)
        gapless_index = 1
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
            s_theta = Usadel.slice_theta(pSolverReAxSingle, pStackup)
            s_theta =
                s_theta[Usadel.slice_greens_func_energy(pSolverReAxSingle, pStackup, 2)]
            s_theta = s_theta[Usadel.slice_greens_func_layer(
                pSolverReAxSingle,
                pStackup.num_layer,
            )]
            for qi = 1:(length(qlist)-num_q_done)
                # get greens function on exterior surface of S' layer
                # or top of S layer if S' layer is absent
                theta_sprime = pSolver.dirichlet[2]' * uhat_reax[s_theta, 1, qi]
                dos[qi, ne] = Float64(real(cos(theta_sprime)))
            end
            if dos[end-num_q_done, ne] > 1e-10
                num_q_done += 1
                if num_q_done == length(qlist)
                    break
                end
            end
        end
        for (ne, E) in enumerate(pSolverReAx.energies)
            for qi = 1:length(qlist)
                if (gap[qi] < 0) & (dos[qi, ne] > 1e-10)
                    gap[qi] = pSolverReAx.energies[max(1, ne - 1)]
                    gapless_index = max(qi, gapless_index)
                end
            end
        end
        depairing_index = argmax(current)
        idep = current[depairing_index]
        qdep = qlist[depairing_index]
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
        # update qlist
        qlist = collect(range(0.0, qdep, N_q))
        next!(progress)
    end
    plot!(p, xlabel = L"j/j_{d,0}")
    plot!(p, ylabel = L"\omega_g/\Delta_0")
    plot!(p, xlim = (-0.01, 1.01))
    plot!(p, ylim = (-0.01, 1.01))
    plot!(p, framestyle = :box)
    return p
end

function intro_fig() end
