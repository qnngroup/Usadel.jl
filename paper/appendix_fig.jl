function plot_matsubara_method_comparison()
    fname = "data/quadrature_method_2026-01-05T18:09:36.370.jld2"
    # pick out nice colors
    colors = [palette(cgrad(p), 7)[end-2] for p in (:Oranges, :PuRd, :Blues)]
    p = plot_matsubara_method_comparison(
        fname;
        markercycle = (:utriangle, :rect, :diamond, :rect, :rect, :circ),
        colorcycle = (colors[1], :black, colors[2], :black, :black, colors[3]),
        allowed_methods = (:monienfrac, :sparseir, :unitspace),
        layout = @layout[a{0.45w} b{0.55w}],
    )
    plot!(p, title = "", suptitle = "", legend = false)
    annotate!(
        p[1],
        14,
        1e-3,
        text(
            "monienfrac",
            pointsize = 6,
            halign = :left,
            valign = :vcenter,
            color = colors[3],
            family = "Computer Modern",
        ),
    )
    annotate!(
        p[1],
        6,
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
    plot!(p[1], [11], [1e-3], markershape = :circ, color = colors[3])
    plot!(p[1], [3], [2e0], markershape = :diamond, color = colors[2])
    plot!(p[1], [11], [2e-6], markershape = :utriangle, color = colors[1])
    plot!(p[1], ylabel = "time [s]")
    plot!(p[2], ylabel = "")
    plot!(p[2], left_margin = -5mm)
    plot!(p, titlefontsize = 7)
    plot!(p[1], title = "Setup")
    plot!(p[2], title = "Application")
    plot!(p, ylim = (1e-8, 1e2), yticks = 10.0 .^ collect(-8:2:2))
    plot!(p, xlim = (-2, 32), xticks = 0:5:30)
    plot!(p[2], yticks = (10.0 .^ (-8:2:2), repeat([""], 6)))
    resize_fig!(p, (6, 6))
    savefig(p, "images/quadrature_setup.pdf")
    return p
end
