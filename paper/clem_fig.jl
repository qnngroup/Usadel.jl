# Model depairing current as a function of temperature
# from Clem, et. al. PRB 1987 (10.1103/PhysRevB.35.6637)

#extracted from Clem paper's plot
clem_t = [
    0.12446351931330471,
    0.1313304721030043,
    0.17682403433476396,
    0.18798283261802576,
    0.24120171673819746,
    0.2978540772532189,
    0.3133047210300429,
    0.32789699570815456,
    0.3373390557939915,
    0.3493562231759657,
    0.3570815450643777,
    0.3716738197424893,
    0.3991416309012876,
    0.4266094420600859,
    0.4412017167381975,
    0.4763948497854078,
    0.4909871244635194,
    0.5304721030042919,
    0.5682403433476395,
    0.6257510729613736,
    0.6618025751072962,
    0.6892703862660945,
    0.7030042918454937,
    0.7630901287553649,
    0.8,
    0.8223175965665237,
    0.8386266094420602,
    0.8609442060085839,
    0.8832618025751073,
    0.9012875536480689,
    0.9184549356223177,
    0.9356223175965668,
    0.945922746781116,
    0.9570815450643779,
    0.9682403433476396,
    0.9776824034334766,
    0.9845493562231762,
    0.9905579399141633,
    1.0000000000000002,
    1.001716738197425,
]
clem_j = [
    0.9957983193277311,
    0.9873949579831933,
    0.9831932773109244,
    0.9823529411764707,
    0.9764705882352942,
    0.9764705882352942,
    0.9722689075630252,
    0.9689075630252101,
    0.9663865546218487,
    0.9638655462184874,
    0.9554621848739496,
    0.9495798319327732,
    0.9361344537815126,
    0.9302521008403362,
    0.9109243697478991,
    0.8966386554621849,
    0.8823529411764706,
    0.8428571428571429,
    0.8134453781512605,
    0.7554621848739496,
    0.6966386554621848,
    0.6621848739495798,
    0.6327731092436975,
    0.5310924369747899,
    0.45882352941176474,
    0.41008403361344536,
    0.37899159663865545,
    0.33613445378151263,
    0.28991596638655465,
    0.24537815126050422,
    0.2092436974789916,
    0.16050420168067228,
    0.13949579831932774,
    0.10588235294117648,
    0.07899159663865546,
    0.0546218487394958,
    0.04201680672268908,
    0.023529411764705882,
    0.015966386554621848,
    0.0042016806722689065,
]

function plot_jdep_vs_temp_clem()
    # setting base parameters for solver (copied)
    N_grid = 16
    N_energy = 10
    pJFNK = JFNKParameters(20, 200)
    pSolver = SolverParameters(N_grid, N_energy, pJFNK, :ultraspherical, :monienfrac)
    bulkSolver = SolverParameters(4, N_energy, pJFNK, :ultraspherical, :monienfrac) # smaller Ngrid for speed

    # material properties
    tlist = collect(range(0.01, 0.99, 21))
    Tc = 11.9
    s0 = Material(3e28, 1.45e-6, 22.5e-9, Tc)

    # model infinite-length contacts for JJ
    s_layer = Material(s0.n, s0.rho, Inf, s0.Tc)

    # boundary parameters
    gamma = [3.0]
    Z = [1.0]

    #creating stackups for the current
    pStackup = StackupParameters([s_layer, s_layer], gamma, Z, :normal)
    bulkStackup = StackupParameters(s0, :inplane)

    jc_jj = zeros(length(tlist))
    # Loop over all temperatures manually since solver will not converge when we attempt to go past depairing current.
    qdep_last = 0.4
    # jphi = plot()
    for (ti, t) in enumerate(tlist)
        # concentrate values near expected depairing current so we get a better estimate
        qlist = qdep_last * (1 .- 0.1 .^ range(0, 4, 21))
        # actual solve step
        uhat, _, _, _, _, _ = solve_usadel_matsubara(
            [t],
            qlist,
            10,
            pSolver,
            pStackup,
            false;
            allow_unconverged = true,
            suppress_warning = true,
        )
        j_jj = Usadel.calculate_current(uhat, [t], qlist, pSolver, pStackup)[1, :]
        # plot_jdphi!(jphi, uhat, [t], qlist, pSolver, pStackup)
        qdep_last = qlist[argmax(j_jj)]
        jc_jj[ti] = maximum(j_jj)
        println("t = $t, j_dep = $(jc_jj[ti]), q_dep = $(qdep_last)")
    end
    jc_jj ./= jc_jj[1]

    # Assigning zero lists for data processing.
    N_dense = 101
    tlist_dense = range(0.01, 0.99, N_dense)
    jc_bardeen = (1 .- (tlist_dense .^ 2)) .^ (3/2)
    gap = tanh.(2.1 * sqrt.((1 ./ tlist_dense) .- 1))
    jc_ab = gap .* tanh.(2.1 .* gap ./ (2 * tlist_dense))
    # Generate the bulk current using the bulkStackup.
    qlist = collect(range(0, 1.0, 101))
    u_bulk, qtilde_bulk, converged, q_steps, gcr_iter, newton_err =
        solve_usadel_matsubara(tlist_dense, qlist, 10, bulkSolver, bulkStackup, false)
    j_bulk = Usadel.calculate_current(u_bulk, tlist_dense, qlist, bulkSolver, bulkStackup)
    jc_bulk = similar(tlist_dense)
    for ti = 1:N_dense
        jc_bulk[ti] = maximum(j_bulk[ti, :])
    end

    jd_vs_t = plot()
    plot!(jd_vs_t, xlabel = L"T/T_c", ylabel = L"j_d(T)/j_d(0)")

    colors = (palette(:Oranges), palette(:Blues), palette(:Purples))
    plot!(
        jd_vs_t,
        clem_t,
        clem_j .^ (3/2),
        shape = [:utriangle],
        seriestype = :scatter,
        label = "Experiment",
        color = :black,
    )
    plot!(
        jd_vs_t,
        tlist,
        jc_jj,
        ylims = [0, 1.1],
        xlims = [0, 1.1],
        label = "Usadel - SIS",
        color = colors[2][end-2],
    )
    plot!(
        jd_vs_t,
        tlist_dense,
        jc_bulk,
        label = "Usadel - Bulk",
        color = colors[2][5],
        linestyle = :dot,
    )
    plot!(
        jd_vs_t,
        tlist_dense,
        jc_bardeen,
        label = "Bardeen",
        color = colors[1][end-2],
        linestyle = :dash,
    )
    plot!(
        jd_vs_t,
        tlist_dense,
        jc_ab,
        label = "Ambegaokar-Baratoff",
        color = colors[1][5],
        linestyle = :dashdot,
    )
    plot!(jd_vs_t, framestyle = :box)
    plot!(
        jd_vs_t,
        legend = :bottomleft,
        foreground_color_legend = nothing,
        background_color_legend = nothing,
    )

    resize_fig!(jd_vs_t, (5.5, 7))
    savefig(jd_vs_t, "images/clem_fig.pdf")

    return jd_vs_t
end
