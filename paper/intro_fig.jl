function intro_fig_mkid(p)
    # plot energy gap vs bias current for different thicknesses of SS' layer
    # goes from plain S to SS' with thick S'
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    s1 = Material(s0.n, s0.rho, 5 * s0.xi, s0.Tc)
    pStackups = [StackupParameters(s1, :inplane)]
    for t2 in (0.5, 1, 2, 5)
        s2 = Material(2.0 * s0.n, 0.03 * s0.rho, t2 * s0.xi, 0.0)
        push!(pStackups, StackupParameters([s1, s2], [0.1], [1e6], :inplane))
    end
    pJFNK = JFNKParameters(20, 100)
    pSolver = SolverParameters(32, 8, pJFNK, :ultraspherical, :monienfrac)
    N_q = 101
    qlist = collect(range(0.0, 1.0, N_q))
    tlist = [0.1]
    last_gap = 1.8
    N_color = Int(ceil(length(pStackups) * 1.3))
    plot!(
        p,
        palette = palette(cgrad(:default), N_color + 3, rev = true)[(end-N_color):(end-2)],
    )
    for (istack, pStackup) in enumerate(pStackups)
        println(pStackup.l)
        pSolverReAx =
            SolverParameters(pSolver, collect(range(0.001 * last_gap, last_gap, 801)))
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
            );
            for qi = 1:(length(qlist)-num_q_done)
                s_theta = Usadel.slice_theta(pSolverReAxSingle, pStackup)
                s_theta =
                    s_theta[Usadel.slice_greens_func_energy(pSolverReAxSingle, pStackup, 2)]
                s_theta = s_theta[Usadel.slice_greens_func_layer(
                    pSolverReAxSingle,
                    pStackup.num_layer,
                )]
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
            gap ./ gap[1],
            label = L"d_N = %$(pStackup.num_layer == 1 ? 0 : pStackup.l[end])",
            color = istack,
            markershape = :circ,
            markersize = 2,
        )
        plot!(p, current/idep, qlist, linestyle = :dash, label = "", color = istack)
        # update qlist
        qlist = collect(range(0.0, qdep, N_q))
    end
    plot!(p, xlabel = L"j/j_{d,0}")
    plot!(p, ylabel = L"\omega_g/\omega_{g,0}")
    return p
end

function intro_fig() end
