function intro_fig_mkid(p)
    # plot energy gap vs bias current for different thicknesses of SS' layer
    # goes from plain S to SS' with thick S'
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    s1 = Material(s0.n, s0.rho, 2 * s0.xi, s0.Tc)
    pStackups = [StackupParameters(s1, :inplane)]
    for t2 in (0.5, 1)#, 2, 5)
        s2 = Material(1.2 * s0.n, 0.5 * s0.rho, t2 * s0.xi, 0.1 * s0.Tc)
        push!(pStackups, StackupParameters([s1, s2], [0.1], [1e6], :inplane))
    end
    pJFNK = JFNKParameters(20, 50)
    pSolver = SolverParameters(32, 8, pJFNK, :ultraspherical, :monienfrac)
    pSolverReAx = SolverParameters(pSolver, collect(range(0.01, 1.8, 51)))
    qlist = collect(range(0.0, 1.0, 51))
    tlist = [0.1]
    current = zeros(length(qlist))
    gap = similar(current)
    for pStackup in pStackups
        uhat, qtilde, _, _, _, _ =
            solve_usadel_matsubara(tlist, qlist, 10, pSolver, pStackup, false)
        current = calculate_current(uhat, tlist, qlist, pSolver, pStackup)[:, 1]
        uhat_reax, _, _, _, _ = solve_usadel_realaxis(
            uhat,
            qtilde,
            tlist,
            qlist,
            10,
            pSolverReAx,
            pStackup,
            false,
        );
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
                dos = Float64(real(cos(theta_sprime)))
                if dos > 1e-6
                    gap[qi] = E
                    break
                end
            end
        end
        plot!(p, current, gap ./ gap[1])
    end
    return p
end

function intro_fig() end
