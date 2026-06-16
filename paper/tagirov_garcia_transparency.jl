# compute T = 1/(1 + gamma_b) for different stackups
#
# NbCu: 
#  [1] A. Tesauro, A. Aurigemma, C. Cirillo, et al., Supercond. Sci. Technol. 18 (2005) 1.
#       https://doi.org/10.1088/0953-2048/18/1/001
#
# NbPd: 
#  [2] C. Cirillo, S.L. Prischepa, M. Salvato, C. Attanasio, Eur. Phys. J. B 38 (2004) 59.
#       https://doi.org/10.1140/epjb/e2004-00099-7
#
# [3] H.R. Kerchner, D.K. Christen, S.T. Sekula, Phys. Rev. B 24, 1200 (1981)
# [4] L. Dumoulin, P. Nedellec, P.M. Chaikin, Phys. Rev. Lett. 47, 208 (1981)
# [5] Ashcroft N W and Mermin N D 1976 Solid State Physics
#       (Washington, DC: International Thomson Publishing)
#
# Nb/Cu (MBE)
# Texp = 0.3
# Nb:
# v_F = 2.73e7 cm/s [3]
# rho = 3.6e-6 Ohm * cm [1]
# Cu:
# v_F = 1.57e8 cm/s [5]
# rho = 1.3e-6 Ohm * cm [1]
#
# Nb/Ag (MBE)
# Texp = 0.33
# Nb:
# v_F = 2.73e7 cm/s [3]
# rho = 7.3e-6 Ohm * cm [1]
# Tc = 9.2 K [1]
# Ag:
# v_F = 1.39e8 cm/s [5]
# rho = 4e-6 Ohm * cm [1]
#
# Nb/Pd (Sputter)
# Texp = 0.46
# Nb:
# v_F = 2.73e7 cm/s [3]
# rho = 2.5e-6 Ohm * cm [2]
# Tc = 8.8 K [2]
# Pd:
# v_F = 2e7 cm/s [4]
# rho = 5e-6 Ohm * cm [2]

# data
NbCu_dNb_nm = [
    18.936535658573934
    29.91423330197037
    49.948534955989125
    60.37735588315453
    65.04288334901482
    92.21268281789902
    108.67923556448505
    150.12006835204838
]
NbCu_Tc_K = [
    4.1225623444846615
    5.972143994356882
    7.665738133145229
    7.487464797460597
    7.97771621557177
    8.31197808242654
    8.423398024653954
    8.846797069394173
]
NbAg_dNb_nm = [
    10.21276570239863
    20.163657626046646
    30.114561536959094
    40.065465447871546
    50.27823115027017
    80.13093089574309
    100.03272673030355
    149.78723429760137
]
NbAg_Tc_K = [
    3.477333984375
    5.397333984375
    6.784
    7.7866669921875005
    8.0426669921875
    8.704
    8.8746669921875
    9.0026669921875
]
NbPd_dNb_nm = [
    21.426082672753836
    32.626078660355844
    37.73912200293176
    43.095651030282696
    47.965208688083585
    54.05217247865966
    64.52173370303653
    75.72172969063854
    80.83478417876442
    86.43477659979044
    91.54781994236636
    96.9043489697173
    107.61738473331923
    118.33042049692116
    129.2869419452981
]
NbPd_Tc_K = [
    3.8918921837128346
    5.346437147468522
    5.680588906822028
    6.250614719296371
    6.722358326631837
    6.840294453411015
    7.233415175935351
    7.469287429493704
    7.095823327953391
    7.587223556272881
    7.587223556272881
    7.6855039618492755
    7.6855039618492755
    7.783783467644429
    7.783783467644429
]

data_dS = [NbCu_dNb_nm, NbAg_dNb_nm, NbPd_dNb_nm]
data_Tc = [NbCu_Tc_K, NbAg_Tc_K, NbPd_Tc_K]

function n_from_vf(vf)
    # vf = (hbar / me) * (3 * pi * n)^(1/3)
    return (vf * Usadel.me / Usadel.hbar)^3 / (3 * pi)
end

rho = [ # Ohm * m
    [3.6e-8 1.3e-8], # Nb/Cu (MBE)
    [7.3e-8 4e-8],  # Nb/Ag (MBE)
    [2.5e-8 5e-8],  # Nb/Pd (sputtered)
]

vf = [ # m/s
    [2.73e5 1.57e6], # Nb/Cu (MBE)
    [2.73e5 1.39e6],  # Nb/Ag (MBE)
    [2.73e5 2.00e5],  # Nb/Pd (sputtered)
]

Tc = [ # K
    9.2 # NbCu_Nb (MBE)
    9.2 # NbAg_Nb (MBE)
    8.8 # NbPd_Nb (sputtered)
]

U_0 = [ # eV * nm * (1e-9 * e) = J * m
    0 * (1e-9 * Usadel.e),
    0 * (1e-9 * Usadel.e),
    0 * (1e-9 * Usadel.e),
]

dN = 150e-9 # 1500 A/150 nm

function make_NSN(N::Material, S::Material, dN::Float64, dS::Float64, U_0::Float64)
    Np = Material(N.n, N.rho, dN, N.Tc)
    Sp = Material(S.n, S.rho, dS, S.Tc)
    return StackupParameters([Np, Sp, Np], [U_0, U_0], :inplane)
end

function transparency(phi::Float64, kf_ratio::Float64)
    # assume Z = U_0 = 0
    x1 = kf_ratio * cos(phi)
    x2 = sqrt(1 - kf_ratio^2 * sin(phi)^2)
    return D = 4 * x1 * x2/(x1 + x2)^2
end

function kupriyanov_lukichev_ARb(vf1::Float64, vf2::Float64, N_angle::Int)
    weights, angles = Usadel._tn_quadrature_setup(N_angle)
    weights *= 2 # symmetric integral [0, pi/2] -> [-pi/2, pi/2]
    weights /= 2 # fermi surface average (2*pi portion already averaged out)
    x1D_R = 0
    kf_ratio = vf1/vf2
    x1_func = phi -> cos(phi)
    if kf_ratio > 1
        kf_ratio = 1/kf_ratio
        x1_func = phi -> sqrt(1 - kf_ratio^2 * sin(phi)^2)
    end
    for (weight, phi) in zip(weights, angles)
        x1 = x1_func(phi)
        D = transparency(phi, kf_ratio)
        x1D_R += weight * cos(phi) * x1 * D / (1 - D)
    end
    kf1 = (vf1 * Usadel.me) / Usadel.hbar
    Gq = 2 * Usadel.e^2 / (2 * pi * Usadel.hbar) # conductance quantum
    return (2 * pi / (Gq * kf1^2)) / x1D_R
end

function tagirov_garcia_ARb(vf1::Float64, vf2::Float64, N_angle::Int)
    weights, angles = Usadel._tn_quadrature_setup(N_angle)
    weights *= 2 # symmetric integral [0, pi/2] -> [-pi/2, pi/2]
    weights /= 2 # fermi surface average (2*pi portion already averaged out)
    denominator = 0
    numerator = 0
    kf_ratio = vf1/vf2
    x1_func = phi -> cos(phi)
    x2_func = phi -> sqrt(1 - kf_ratio^2 * sin(phi)^2)
    if kf_ratio > 1
        kf_ratio = 1/kf_ratio
        x1_func, x2_func = x2_func, x1_func
    end
    for (weight, phi) in zip(weights, angles)
        x1 = x1_func(phi)
        x2 = x2_func(phi)
        D = transparency(phi, kf_ratio)
        numerator +=
            weight * cos(phi) * (2 * x1 * x1 - x1 * x1 * D - kf_ratio^2 * x1 * x2 * D)
        denominator += weight * cos(phi) * (x1 * D)
    end
    kf1 = (vf1 * Usadel.me) / Usadel.hbar
    Gq = 2 * Usadel.e^2 / (2 * pi * Usadel.hbar) # conductance quantum
    return (3 * pi/(Gq * kf1^2)) * numerator / denominator
end

tg_fig1_tg_v2gv1 = [
    [
        0.09670316256009615
        0.03296696589543269
        0.2
        0.3098900428185096
        0.42857136149982833
        0.5758241758241759
        0.6681318681318682
        0.7714285043569713
        0.8549449208018545
        0.9098900428185097
        0.9472526131095469
        0.9736262394831732
    ],
    [
        2.4435804258433675
        4.509225279979289
        1.543370126601465
        1.1018654629875466
        0.7513314165941922
        0.4463414896923252
        0.2997218837757626
        0.1649282084401626
        0.0827866139202649
        0.04030152005297098
        0.016833095447331674
        0.0052555822006635335
    ],
]

tg_fig1_tg_v1gv2 = [
    [
        0.9831169985218893
        0.9694805836847131
        0.9422077540103604
        0.8876623449767393
        0.7474025429509394
        0.8233766753901475
        0.5876623449767395
        0.4396103595400712
        0.3714285356692739
        0.24480514848065027
        0.1084415007390556
        0.04415583115246344
    ],
    [
        0.0033526679573334696
        0.0085052551881874
        0.024362330477231974
        0.06792521700658007
        0.2689598430405632
        0.1426581749159529
        0.7299298476482983
        1.639999166073489
        2.3927987156678276
        5.232990650689516
        20.169143976583218
        77.73649828603126
    ],
]

tg_fig1_kl_v2gv1 = [
    [
        0.9032467117984764
        0.7922076914315896
        0.624675310046521
        0.44545446580883696
        0.3246753100465212
        0.18441550802072107
        0.10259739447028965
        0.03246749345738981
        0.012986972351447523
    ],
    [
        0.0038369336963288815
        0.018853431292128343
        0.0707309328101851
        0.1893841440587432
        0.338295936530229
        0.7299298476482983
        1.2863970233396707
        2.9693148029593885
        5.751293706811762
    ],
]
tg_fig1_kl_v1gv2 = [
    [
        0.9110390203668868
        0.8292207816589132
        0.6655843042429659
        0.5233765502326053
        0.3558441688475369
        0.22922078165891352
        0.11818176129202662
        0.06558430424296616
        0.038311599726155526
        0.43766228239796856
        0.7590910058035552
    ],
    [
        0.0035866369565506484
        0.015399257335089712
        0.0831613748617834
        0.24472134719449334
        0.8353623037055761
        2.4916344664503445
        9.733772540144951
        27.881265804484414
        66.11689702739737
        0.4491007011415501
        0.03459889915320559
    ],
]

function plot_tagirov_garcia_ARb()
    E_ratio = range(0.001, 0.999, 200)
    kf_ratio = sqrt.(E_ratio)
    Gq = 2 * Usadel.e^2 / (2 * pi * Usadel.hbar) # conductance quantum
    tg_v1_lt_v2 = [
        tagirov_garcia_ARb(r, 1.0, 50) * (r * Usadel.me / Usadel.hbar)^2 / (2 * pi / Gq) for r in kf_ratio
    ]
    kl_v1_lt_v2 = [
        kupriyanov_lukichev_ARb(r, 1.0, 50) * (r * Usadel.me / Usadel.hbar)^2 /
        (2 * pi / Gq) for r in kf_ratio
    ]
    tg_v1_gt_v2 = [
        tagirov_garcia_ARb(1.0, r, 50) * (1.0/r * Usadel.me / Usadel.hbar)^2 /
        (2 * pi / Gq) for r in kf_ratio
    ]
    kl_v1_gt_v2 = [
        kupriyanov_lukichev_ARb(1.0, r, 50) * (1.0/r * Usadel.me / Usadel.hbar)^2 /
        (2 * pi / Gq) for r in kf_ratio
    ]
    p = plot()
    plot!(p, kf_ratio .^ 2, tg_v1_lt_v2, color = :blue)
    plot!(p, kf_ratio .^ 2, kl_v1_lt_v2, linestyle = :dash, color = :blue)
    plot!(p, kf_ratio .^ 2, tg_v1_gt_v2, color = :red)
    plot!(p, kf_ratio .^ 2, kl_v1_gt_v2, linestyle = :dash, color = :red)
    plot!(
        p,
        tg_fig1_tg_v2gv1[1],
        tg_fig1_tg_v2gv1[2],
        shape = [:circ],
        color = :blue,
        markersize = 2,
        seriestype = :scatter,
    )
    plot!(
        p,
        tg_fig1_kl_v2gv1[1],
        tg_fig1_kl_v2gv1[2],
        shape = [:rect],
        color = :blue,
        markersize = 2,
        seriestype = :scatter,
    )
    plot!(
        p,
        tg_fig1_tg_v1gv2[1],
        tg_fig1_tg_v1gv2[2],
        shape = [:circ],
        color = :red,
        markersize = 2,
        seriestype = :scatter,
    )
    plot!(
        p,
        tg_fig1_kl_v1gv2[1],
        tg_fig1_kl_v1gv2[2],
        shape = [:rect],
        color = :red,
        markersize = 2,
        seriestype = :scatter,
    )
    plot!(p, yaxis = :log, xlim = (0, 1), ylim = (3e-3, 1e2))
    return p
end

function tagirov_garcia_transparency()
    qlist = [0.0]
    # calculate Tc for each structure as a function of S layer thickness
    N_grid = 8
    N_energy = 4
    N_angle = 5
    pSolver = SolverParameters(
        N_grid,
        N_energy,
        N_angle,
        JFNKParameters(),
        :ultraspherical,
        :monien,
    )
    p = plot()
    colors = (palette(:Oranges), palette(:Blues), palette(:Purples))
    for (system, label) in zip(1:3, ("NbCu", "NbAg", "NbPd"))
        S = Material(n_from_vf(vf[system][1]), rho[system][1], Inf, Tc[system])
        N = Material(n_from_vf(vf[system][2]), rho[system][2], Inf, 0.0)
        dS_list = 150e-9 * range(0.1, 0.999, 51) .^ 2
        for bc_method in (:KL, :TG, :TN)
            Tc_dS = zeros(length(dS_list))
            Tc_min = 0.001
            for (dSi, dS) in zip(1:length(dS_list), dS_list)
                pStackup = make_NSN(N, S, dN, dS, U_0[system])
                ref_layer = pStackup.layers[argmax(layer.Tc for layer in pStackup.layers)]
                if bc_method == :KL
                    for i = 1:2
                        ARb = kupriyanov_lukichev_ARb(
                            pStackup.layers[i].vf,
                            pStackup.layers[i+1].vf,
                            20,
                        )
                        kf_ratio = pStackup.kf_ratio[i]
                        if pStackup.layers[i].vf > pStackup.layers[i+1].vf
                            kf_ratio = 1/kf_ratio
                        end
                        pStackup.gamma[i] =
                            ARb / (pStackup.layers[i].rho * ref_layer.xi) * kf_ratio
                        pStackup.Z[i] = 1e12
                        pStackup.gamma[i] *= Usadel.tanaka_nazarov_I_avg(
                            0,
                            pStackup.kf_ratio[i],
                            pStackup.Z[i],
                            pSolver.tn_weights,
                            pSolver.tn_angles,
                        )
                    end
                end
                if bc_method == :TG
                    for i = 1:2
                        ARb = tagirov_garcia_ARb(
                            pStackup.layers[i].vf,
                            pStackup.layers[i+1].vf,
                            20,
                        )
                        kf_ratio = pStackup.kf_ratio[i]
                        if pStackup.layers[i].vf > pStackup.layers[i+1].vf
                            kf_ratio = 1/kf_ratio
                        end
                        pStackup.gamma[i] =
                            ARb / (pStackup.layers[i].rho * ref_layer.xi) / kf_ratio
                        pStackup.Z[i] = 1e3
                        pStackup.gamma[i] *= Usadel.tanaka_nazarov_I_avg(
                            0,
                            pStackup.kf_ratio[i],
                            pStackup.Z[i],
                            pSolver.tn_weights,
                            pSolver.tn_angles,
                        )
                    end
                end
                if dSi == 1
                    println(
                        "bc_method = $bc_method, gamma = $(pStackup.gamma), Z = $(pStackup.Z), kf_ratio = $(pStackup.kf_ratio)",
                    )
                end
                s_delta = Usadel.slice_delta(pSolver, pStackup)
                # get Tc using bisection search
                Tc_max = 1
                while (Tc_max - Tc_min) > 1e-4
                    tlist = [(Tc_max + Tc_min) / 2]
                    uhat, qtilde, converged, _, _, _ = solve_usadel_matsubara(
                        tlist,
                        qlist,
                        1,
                        pSolver,
                        pStackup,
                        false;
                        allow_unconverged = true,
                        suppress_warning = true,
                    )
                    delta_norm = norm(uhat[s_delta, 1, 1], 2)
                    if (delta_norm < 1e-9) | (!converged)
                        Tc_max = tlist[1]
                    else
                        Tc_min = tlist[1]
                        Tc_max = Tc_max
                        if bc_method == :TN
                            p = plot()
                            plot_f_uhat!(
                                p,
                                uhat[:, 1, 1],
                                qtilde[:, 1, 1],
                                tlist,
                                qlist,
                                1,
                                1,
                                pSolver,
                                pStackup,
                                false,
                                false,
                                plot_def_f_theta;
                                colors = Usadel.color_coordinates(
                                    :default,
                                    pSolver,
                                    pStackup,
                                ),
                            )
                            return p
                        end
                    end
                end
                Tc_dS[dSi] = (Tc_max + Tc_min) / 2
            end
            plot!(
                p,
                dS_list * 1e9,
                Tc_dS * Tc[system],
                color = colors[system][end-2],
                linestyle = bc_method == :TN ? :solid : (bc_method == :KL ? :dash : :dot),
                label = "$label - sim ($bc_method)",
            )
        end
        plot!(
            p,
            data_dS[system],
            data_Tc[system],
            shape = [:circle],
            markersize = 3,
            seriestype = :scatter,
            color = colors[system][end-2],
            label = "$label - expt",
        )
        plot!(p, xlabel = L"d_{Nb}~" * "(nm)", ylabel = L"T_c~" * "(K)", framestyle = :box)
    end
    return p
end
