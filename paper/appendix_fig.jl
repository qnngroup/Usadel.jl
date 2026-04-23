function plot_matsubara_method_comparison()
    fname = "data/quadrature_method_2026-01-05T18:09:36.370.jld2"
    # pick out nice colors
    colors = [palette(cgrad(p), 7)[end-2] for p in (:Oranges, :PuRd, :Blues, :Purples)]
    p = plot_matsubara_method_comparison(
        fname;
        markercycle = (:utriangle, :rect, :diamond, :dtriangle, :star, :circ),
        colorcycle = (colors[1], :black, colors[2], colors[4], :black, colors[3]),
        allowed_methods = (:monienfrac, :monieneven, :sparseir, :unitspace),
        layout = @layout[a{0.45w} b{0.55w}],
    )
    plot!(p, title = "", suptitle = "", legend = false)
    annotate!(
        p[1],
        14,
        2e-3,
        text(
            "monienfrac",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[3],
            family = "Computer Modern",
        ),
    )
    plot!(p[1], [11], [2e-3], markershape = :circ, color = colors[3])
    annotate!(
        p[1],
        7,
        2e-4,
        text(
            "monieneven",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[4],
            family = "Computer Modern",
        ),
    )
    plot!(p[1], [4], [2e-4], markershape = :dtriangle, color = colors[4])
    annotate!(
        p[1],
        12,
        2e0,
        text(
            "sparseir",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[2],
            family = "Computer Modern",
        ),
    )
    plot!(p[1], [9], [2e0], markershape = :diamond, color = colors[2])
    annotate!(
        p[1],
        14,
        2e-6,
        text(
            "unitspace",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[1],
            family = "Computer Modern",
        ),
    )
    plot!(p[1], [11], [2e-6], markershape = :utriangle, color = colors[1])
    annotate!(
        p[1],
        1,
        5e1,
        text(
            L"\textbf{(a)}",
            pointsize = 10,
            halign = :left,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    annotate!(
        p[2],
        1,
        5e1,
        text(
            L"\textbf{(b)}",
            pointsize = 10,
            halign = :left,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    plot!(p[1], ylabel = "time [s]")
    plot!(p[2], ylabel = "")
    plot!(p[2], left_margin = -5mm)
    plot!(p, titlefontsize = 7)
    plot!(p, ylim = (1e-8, 1e2), yticks = 10.0 .^ collect(-8:2:2))
    plot!(p, xlim = (-2, 32), xticks = 0:5:30)
    plot!(p[2], yticks = (10.0 .^ (-8:2:2), repeat([""], 6)))
    resize_fig!(p, (6, 6))
    savefig(p, "images/quadrature_setup.pdf")
    return p
end

function plot_monien_methods()
    fname = "data/error_quadrature_2026-01-15T15:35:50.074.jld2"
    # compare monienfrac, monien, sparseir, unitspace, expprune
    # only SS' bilayer (stackup index 1)
    p = plot()
    p, colors = plot_benchmark(
        p,
        fname,
        true,
        false;
        allowed_stackups = (1,),
        allowed_quadratures = (:monienfrac, :monien, :monieneven, :sparseir),
        allowed_temps = (0.1,),
        solver_markercycle = (:circ, :rect, :dtriangle, :utriangle, :star, :diamond),
        solver_colorpalettes = (:Blues, :Greens, :Purples, :Oranges, :Reds, :PuRd),
        stackup_linecycle = (:solid,),
    )
    plot!(p, title = "")
    plot!(p, xlabel = "relative error")
    plot!(
        p,
        framestyle = :box,
        yminorgrid = true,
        xlim = (1e-17, 1e1),
        xticks = 10.0 .^ (-16:8:0),
        xminorgrid = true,
        xminorticks = 1,
    )
    annotate!(
        p,
        5e-14,
        1.2e-1,
        text(
            L"a=\frac{3}{2},b=\frac{1}{2}",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[1][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [1e-14], [1.2e-1], markershape = :circ, markersize = 3, color = colors[1][2])
    annotate!(
        p,
        5e-10,
        5e-2,
        text(
            L"a=2,b=1",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[2][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [1e-10], [5e-2], markershape = :rect, markersize = 3, color = colors[2][2])
    annotate!(
        p,
        5e-6,
        2e0,
        text(
            L"a=b=2",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[3][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [1e-6], [2e0], markershape = :dtriangle, markersize = 3, color = colors[3][2])
    annotate!(
        p,
        5e-11,
        4e0,
        text(
            "sparseir",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[6][end],
            family = "Computer Modern",
        ),
    )
    plot!(p, [1e-11], [4e0], markershape = :diamond, markersize = 3, color = colors[6][2])
    plot!(p, ylim = (2e-2, 1e1))
    resize_fig!(p, (6, 5))
    savefig(p, "images/monien_ab.pdf")
    return p
end
