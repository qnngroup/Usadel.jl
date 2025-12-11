function main_fig_discretization_gendata(benchmark = true)
    quadrature = :monienfrac
    tlist = [0.001, 0.01, 0.1, 0.5]
    qlist = [0.0]
    lgN_max_US = 10
    lgN_max_FD = 11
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
        ) for N_energy in [5, 30]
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
