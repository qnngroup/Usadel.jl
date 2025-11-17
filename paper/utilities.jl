function make_stackups()
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    s1 = Material(s0.n, s0.rho, 4 * s0.xi, s0.Tc)
    s2 = Material(0.5 * s0.n, 8 * s0.rho, 2 * s0.xi, 0.5 * s0.Tc)
    n = Material(2 * s0.n, 0.125 * s0.rho, 2 * s0.xi, 0.0)
    pStackups = [
        StackupParameters([s1, n, s2], [0.1], [100.0], :normal),
        StackupParameters([s1, s2], [1.0], [1.0], :inplane),
        StackupParameters([s1, n], [1.0], [1.0], :inplane),
        StackupParameters([s0], [0.0], [1.0], :inplane),
    ]
    return pStackups
end

function resize_fig!(p, size)
    dpi = 100 # fixed internal DPI
    cm_to_px = dpi / 2.54
    font_scaling = 0.8333
    fontsize = 9
    plot!(p, fontfamily = "Computer Modern")
    plot!(
        p,
        xtickfontsize = round(fontsize * font_scaling),
        ytickfontsize = round(fontsize * font_scaling),
        xguidefontsize = round(fontsize * font_scaling),
        yguidefontsize = round(fontsize * font_scaling),
        legendfontsize = round(fontsize * font_scaling),
    )
    plot!(p, size = (size[1] * cm_to_px, size[2] * cm_to_px))
    return plot!(p, margin = 0mm)
end
