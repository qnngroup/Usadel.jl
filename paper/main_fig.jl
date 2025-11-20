function main_fig_discretization_gendata(benchmark = true)
    quadrature = :monienfrac
    return [
        compare_discretization(
            [make_stackups()[2]],
            [0.001, 0.01, 0.1, 0.5],
            [0.0],
            N_energy,
            9,
            9,
            quadrature,
            benchmark,
        ) for N_energy in [5, 20, 30]
    ]
end

function main_fig_quadrature_gendata(benchmark = true)
    discretization = :ultraspherical
    stackups = make_stackups()
    N_grid = 512
    [
        compare_quadrature(
            stackups[2:3],
            [0.001, 0.01, 0.1, 0.5],
            [0.0],
            N_grid,
            30,
            32,
            discretization,
            benchmark,
        ) for N_grid in [32, 128, 512]
    ]
    # no spatial derivative, e.g. comparing different methods
    # for solving 0D Usadel equation on imaginary axis
    N_grid = 4
    return compare_quadrature(
        [stackups[4]],
        [0.001, 0.01, 0.1, 0.5],
        [0.0],
        N_grid,
        40,
        50,
        discretization,
        benchmark,
    )
end
