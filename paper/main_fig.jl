function main_fig_discretization_gendata(benchmark = true)
    quadrature = :monienfrac
    tlist = [0.001, 0.01, 0.1, 0.5]
    qlist = [0.0]
    lgN_max_US = 9
    lgN_max_FD = 10
    return [
        compare_discretization(
            [make_stackups()[2]],
            tlist,
            qlist,
            N_energy,
            lgN_max_US,
            lgN_max_FD,
            quadrature,
            benchmark,
        ) for N_energy in [30]
    ]
end

function main_fig_quadrature_gendata(benchmark = true)
    discretization = :ultraspherical
    stackups = make_stackups()
    tlist = [0.001, 0.01, 0.1, 0.5]
    qlist = [0.0]
    N_grid = 512
    N_max = 30
    N_ref = 32
    proximitized = compare_quadrature(
        stackups[2:3],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        N_max,
        N_ref,
        discretization,
        benchmark,
    )
    # no spatial derivative, e.g. comparing different methods
    # for solving 0D Usadel equation on imaginary axis
    N_grid = 4
    N_max = 40
    N_ref = 50
    monolayer = compare_quadrature(
        [stackups[4]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        N_max,
        N_ref,
        discretization,
        benchmark,
    )
    return proximitized, monolayer
end

function plot_quadrature_comparison()
    fname = "data/error_quadrature_2025-12-13T11:01:53.450.jld2"
    # compare monienfrac, monien, sparseir, unitspace, expprune
    # only SN bilayer (stackup index 2)
    p = plot_benchmark(
        fname,
        true,
        false;
        allowed_stackups = (2,),
        allowed_quadratures = (:monienfrac, :sparseir, :unitspace),
        allowed_temps = (0.01, 0.1, 0.5),
        solver_markercycle = (:rect, :circ, :star, :utriangle, :dtriangle, :diamond),
        solver_colorpalettes = (:Blues, :Greens, :Oranges, :Purples, :Reds, :PuRd),
        stackup_linecycle = (:solid,),
    )
    plot!(p, xlims = (1e-16, 1e0))
    plot!(p, title = "")
    plot!(p, xlabel = "relative error")
    return p
end
