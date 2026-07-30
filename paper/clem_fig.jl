# Model depairing current as a function of temperature
# using model from Clem, et. al. PRB 1987 (10.1103/PhysRevB.35.6637)
# and data from Salvoni, et. al. PRA 18 (2022), IEEE Instrumentation & Measurement (2021)

include("salvoni_data.jl")
include("clem_data.jl")

function plot_jdep_vs_temp_clem()
    # setting base parameters for solver (copied)
    N_grid = 16
    N_energy = 10
    N_angle = 10
    pJFNK = JFNKParameters(20, 200)
    pSolver =
        SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monienfrac)
    bulkSolver = SolverParameters(4, N_energy, N_angle, pJFNK, :ultraspherical, :monienfrac) # smaller Ngrid for speed

    # material properties
    tlist = collect(range(0.05, 0.99, 21))
    # MoSi for Salvoni
    s_mosi = Material(mosi_n, mosi_rho, 10e-9, mosi_tc)
    # NbN for Clem: model infinite-length contacts for JJ
    s_nbn = Material(nbn_n, nbn_rho, Inf, nbn_Tc)

    # create stackups
    U_0 = 8e-28 # 5 eV * nm
    jjStackup = StackupParameters([s_nbn, s_nbn], [U_0], :normal)
    bulkStackup = StackupParameters(s_mosi, :inplane)

    jc_jj = zeros(length(tlist))
    # first figure out rough depairing momentum at low temperature.
    qlist = collect(range(0, 0.4, 101))
    # actual solve step
    uhat, _, _, _, _, _ = solve_usadel_matsubara(
        [tlist[1]],
        qlist,
        10,
        pSolver,
        jjStackup,
        false;
        allow_unconverged = true,
        suppress_warning = true,
    )
    j_jj = Usadel.calculate_current(uhat, [tlist[1]], qlist, pSolver, jjStackup)[1, :]
    # plot_jdphi!(jphi, uhat, [t], qlist, pSolver, jjStackup)
    qdep_last = qlist[min(argmax(j_jj) + 1, length(j_jj))]
    # jphi = plot()
    # Loop over all temperatures manually since solver will not converge when we attempt to go past depairing current.
    for (ti, t) in enumerate(tlist)
        # concentrate values near expected depairing current so we get a better estimate
        qlist = qdep_last * (1 .- 0.1 .^ range(0, 4, 21))
        # actual solve step
        uhat, _, _, _, _, _ = solve_usadel_matsubara(
            [t],
            qlist,
            10,
            pSolver,
            jjStackup,
            false;
            allow_unconverged = true,
            suppress_warning = true,
        )
        j_jj = Usadel.calculate_current(uhat, [t], qlist, pSolver, jjStackup)[1, :]
        # plot_jdphi!(jphi, uhat, [t], qlist, pSolver, jjStackup)
        qdep_last = qlist[argmax(j_jj)]
        jc_jj[ti] = maximum(j_jj)
        println(
            "t = $t, j_dep = $(jc_jj[ti]), q_dep = $(qdep_last) ($(argmax(j_jj))/$(length(qlist)))",
        )
    end
    jc_jj ./= jc_jj[1]

    # Assigning zero lists for data processing.
    N_dense = 101
    tlist_dense = range(0.01, 0.99, N_dense)
    jc_bardeen = (1 .- (tlist_dense .^ 2)) .^ (3/2)
    gap = tanh.(1.76 * sqrt.((1 ./ tlist_dense) .- 1))
    jc_ab = gap .* tanh.(1.76 .* gap ./ (2 * tlist_dense))
    e0 = 0.16
    e_clem = e0 * gap ./ (1 .- (tlist_dense .^ 2)) .^ 2 .* tanh.(1.76 * gap ./ 2)
    cos_phi_clem =
        (sqrt.(1 .- 2 * e_clem .+ 9 * e_clem .^ 2) .- 1 .+ e_clem) ./ (4 * e_clem)
    sin_phi_clem = sin.(acos.(cos_phi_clem))
    g_clem = (1 .- e_clem .* (1 .- cos_phi_clem)) .* sin_phi_clem
    jc_clem = jc_ab .* g_clem
    # normalize
    jc_clem ./= jc_clem[1]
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
    plot!(jd_vs_t, xlabel = L"T/T_c", ylabel = L"j_c(T)/j_c(0)")

    colors = (palette(:Oranges), palette(:Blues), palette(:Purples))
    plot!(
        jd_vs_t,
        mosi_t/mosi_tc,
        mosi_j/mosi_jc0,
        shape = [:utriangle],
        markersize = 3,
        seriestype = :scatter,
        label = "MoSi",
        color = :black,
    )
    plot!(
        jd_vs_t,
        nbn_t,
        nbn_j .^ (3/2),
        shape = [:circle],
        markersize = 3,
        seriestype = :scatter,
        label = "NbN",
        color = :black,
    )
    plot!(
        jd_vs_t,
        tlist,
        jc_jj,
        label = "Usadel - SIS",
        color = colors[2][end-2],
        linestyle = :solid,
    )
    plot!(
        jd_vs_t,
        tlist_dense,
        jc_clem,
        label = "Clem",
        color = colors[2][5],
        linestyle = :dot,
    )
    plot!(
        jd_vs_t,
        tlist_dense,
        jc_bulk,
        label = "Usadel - Bulk",
        color = colors[1][9],
        linestyle = :solid,
    )
    plot!(
        jd_vs_t,
        tlist_dense,
        jc_bardeen,
        label = "Bardeen",
        color = colors[1][7],
        linestyle = :dot,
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

    plot!(xlims = (0.0, 1.0), ylims = (-0.05, 1.05))

    resize_fig!(jd_vs_t, (5.5, 6))
    savefig(jd_vs_t, "images/clem_fig.pdf")

    return jd_vs_t
end
