####################
# Setup
####################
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

####################
# Plotting
####################

function plot_quadrature_comparison()
    fname = "data/error_quadrature_2025-12-13T11:01:53.450.jld2"
    # compare monienfrac, monien, sparseir, unitspace, expprune
    # only SS' bilayer (stackup index 1)
    p = plot()
    p, colors = plot_benchmark(
        p,
        fname,
        true,
        false;
        allowed_stackups = (1,),
        allowed_quadratures = (:monienfrac, :sparseir, :unitspace),
        allowed_temps = (0.01, 0.1, 0.5),
        solver_markercycle = (:circ, :rect, :star, :utriangle, :dtriangle, :diamond),
        solver_colorpalettes = (:Blues, :Greens, :Purples, :Oranges, :Reds, :PuRd),
        stackup_linecycle = (:solid,),
    )
    plot!(p, xlims = (1e-16, 1e0))
    annotate!(
        p,
        1e-14,
        3.5e0,
        text(
            "monienfrac",
            pointsize = 8,
            halign = :left,
            valign = :vcenter,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        2e-8,
        3.5e1,
        text(
            "sparseir",
            pointsize = 8,
            halign = :hcenter,
            valign = :vcenter,
            color = colors[6][end],
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        2e-5,
        8e1,
        text(
            "unitspace",
            pointsize = 8,
            halign = :right,
            valign = :vcenter,
            color = colors[4][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [2e-15], [3.5e0], markershape = :circ, color = colors[1][end])
    plot!(p, [1e-10], [3.5e1], markershape = :diamond, color = colors[6][end])
    plot!(p, [1e-9], [8e1], markershape = :utriangle, color = colors[4][end])
    plot!(p, title = "")
    plot!(p, xlabel = "relative error")
    plot!(
        p,
        framestyle = :box,
        yminorgrid = true,
        xticks = 10.0 .^ (-16:4:0),
        xminorgrid = false,
    )
    resize_fig!(p, (7, 9))
    return p
end

function plot_discretization_comparison()
    fname = "data/error_discretization_2025-12-14T09:02:53.460.jld2"
    # compare monienfrac, monien, sparseir, unitspace, expprune
    # only SS' bilayer (stackup index 1)
    p = plot()
    p, colors = plot_benchmark(
        p,
        fname,
        true,
        false;
        allowed_stackups = (1,),
        allowed_quadratures = :all,
        allowed_temps = (0.01, 0.1, 0.5),
        solver_markercycle = (:circ, :utriangle),
        solver_colorpalettes = (:Blues, :Oranges),
        stackup_linecycle = (:solid,),
    )
    plot!(p, xlims = (1e-16, 1e0))
    annotate!(
        p,
        5e-9,
        6e0,
        text(
            "ultraspherical",
            pointsize = 8,
            halign = :left,
            valign = :vcenter,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    annotate!(
        p,
        3e-7,
        1.5e0,
        text(
            "finite difference",
            pointsize = 8,
            halign = :left,
            valign = :vcenter,
            color = colors[2][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [1e-9], [6e0], markershape = :circ, color = colors[1][end])
    plot!(p, [5e-8], [1.5e0], markershape = :utriangle, color = colors[2][end])
    plot!(p, title = "")
    plot!(p, xlabel = "relative error")
    plot!(
        p,
        framestyle = :box,
        yminorgrid = true,
        xticks = 10.0 .^ (-16:4:0),
        xminorgrid = false,
    )
    resize_fig!(p, (7, 9))
    return p
end

function plot_matsubara_setup_comparison() end
