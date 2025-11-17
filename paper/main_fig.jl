function main_fig_discretization_gendata(benchmark = true)
    quadrature = :monienfrac
    return [
        compare_discretization(
            [make_stackups()[2]],
            [0.001, 0.01, 0.1, 0.5],
            [0.0],
            N_energy,
            8,
            9,
            quadrature,
            benchmark,
        ) for N_energy in [5, 32]
    ]
end

function main_fig_quadrature_gendata(benchmark = true)
    discretization = :ultraspherical
    N_grid = 512
    compare_quadrature(
        make_stackups()[2:3],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        30,
        35,
        discretization,
        benchmark,
    )
    # no spatial derivative, e.g. comparing different methods
    # for solving 0D Usadel equation on imaginary axis
    N_grid = 4
    return compare_quadrature(
        [make_stackups()[4]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        40,
        50,
        discretization,
        benchmark,
    )
end
