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
    N_q = 51
    qlist = collect(range(0.0, 1.0, N_q))
    tlist = [0.1]
    last_gap = 1.8
    for pStackup in pStackups
        println(pStackup.l)
        pSolverReAx =
            SolverParameters(pSolver, collect(range(0.001 * last_gap, last_gap, 101)))
        uhat, qtilde, _, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 10, pSolver, pStackup, false)
        current = calculate_current(uhat, tlist, qlist, pSolver, pStackup)[:, 1]
        #plot!(p, qlist, current)
        uhat_reax, _, _, _, _ = solve_usadel_realaxis(
            uhat,
            qtilde,
            tlist,
            qlist,
            20,
            pSolverReAx,
            pStackup,
            false,
        );
        gap = -1 * ones(length(qlist))
        dos = zeros(pSolverReAx.N_energy)
        for qi = 1:length(qlist)
            for (ne, E) in enumerate(pSolverReAx.energies)
                s_theta = Usadel.slice_theta(pSolverReAx, pStackup)
                s_theta =
                    s_theta[Usadel.slice_greens_func_energy(pSolverReAx, pStackup, ne)]
                s_theta =
                    s_theta[Usadel.slice_greens_func_layer(pSolverReAx, pStackup.num_layer)]
                # get greens function on exterior surface of S' layer
                # or top of S layer if S' layer is absent
                theta_sprime = pSolver.dirichlet[2]' * uhat_reax[s_theta, 1, qi]
                dos[ne] = Float64(real(cos(theta_sprime)))
                if (gap[qi] < 0) & (dos[ne] > 1e-10)
                    gap[qi] = pSolverReAx.energies[max(1, ne - 1)]
                end
            end
        end
        depairing_index = argmax(current)
        idep = current[depairing_index]
        qdep = qlist[depairing_index]
        last_gap = abs(gap[1])
        plot!(p, current/idep, gap ./ gap[1])
        plot!(p, current/idep, qlist)
        # update qlist
        qlist = collect(range(0.0, qdep, N_q))
    end
    plot!(p, xlabel = L"j/j_{d,0}")
    plot!(p, ylabel = L"\omega_g/\omega_{g,0}")
    return p
end

function intro_fig() end
