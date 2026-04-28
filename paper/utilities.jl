function make_stackups()
    s0 = Material(6.5e28, 4.0e-6, 30e-9, 10.0)
    s1 = Material(s0.n, s0.rho, 4 * s0.xi, s0.Tc)
    s2 = Material(0.5 * s0.n, 8 * s0.rho, 2 * s0.xi, 0.5 * s0.Tc)
    n = Material(2 * s0.n, 0.125 * s0.rho, 2 * s0.xi, 0.0)
    pStackups = [
        StackupParameters([s1, n, s2], [0.1], [100.0], :normal),
        StackupParameters([s1, s2], [1.0], [1e6], :inplane),
        StackupParameters([s1, n], [1.0], [1e6], :inplane),
        StackupParameters(s0, :inplane),
    ]
    return pStackups
end

function resize_fig!(p, size)
    dpi = 100 # fixed internal DPI
    cm_to_px = dpi / 2.54
    font_scaling = 0.8333
    fontsize = 8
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

function plot_arrow_loglog!(
    p,
    start_point,
    end_point;
    dydx = 1,
    angle = pi/6,
    arrowsize = 0.07,
    linewidth = 0.5,
    color = :black,
)
    # quiver doesn't work properly on loglog plot
    # do math on logscale
    xi = start_point[1]
    yi = start_point[2]
    xf = end_point[1]
    yf = end_point[2]
    plot!(p, [xi, xf], [yi, yf], linewidth = linewidth, color = color, label = "")
    logxi = log10(xi)
    logyi = log10(yi)
    logxf = log10(xf)
    logyf = log10(yf)
    x = logxi
    y = logyi
    u = logxf - logxi
    v = logyf - logyi
    v4, v5 = make_arrow(x, y, u, v, angle, arrowsize, dydx)
    plot!(
        p,
        [xf, 10.0^(x+u-v5[1])],
        [yf, 10.0^(y+v-v5[2])],
        linewidth = linewidth,
        color = color,
        label = "",
    )
    plot!(
        p,
        [xf, 10.0^(x+u-v4[1])],
        [yf, 10.0^(y+v-v4[2])],
        linewidth = linewidth,
        color = color,
        label = "",
    )
    return p
end

function plot_arrow_semilogy!(
    p,
    start_point,
    end_point;
    dydx = 1,
    angle = pi/6,
    arrowsize = 0.07,
    linewidth = 1,
    color = :black,
)
    # quiver doesn't work properly on loglog plot
    # do math on logscale
    xi = start_point[1]
    yi = start_point[2]
    xf = end_point[1]
    yf = end_point[2]
    plot!(p, [xi, xf], [yi, yf], linewidth = linewidth, color = color, label = "")
    logyi = log10(yi)
    logyf = log10(yf)
    x = xi
    y = logyi
    u = xf - xi
    v = logyf - logyi
    v4, v5 = make_arrow(x, y, u, v, angle, arrowsize, dydx)
    plot!(
        p,
        [xf, x+u-v5[1]],
        [yf, 10.0^(y+v-v5[2])],
        linewidth = linewidth,
        color = color,
        label = "",
    )
    plot!(
        p,
        [xf, x+u-v4[1]],
        [yf, 10.0^(y+v-v4[2])],
        linewidth = linewidth,
        color = color,
        label = "",
    )
    return p
end

function plot_arrow_lin!(
    p,
    start_point,
    end_point;
    dydx = 1,
    angle = pi/6,
    arrowsize = 0.07,
    linewidth = 1,
    color = :black,
)
    xi = start_point[1]
    yi = start_point[2]
    xf = end_point[1]
    yf = end_point[2]
    plot!(p, [xi, xf], [yi, yf], linewidth = linewidth, color = color, label = "")
    x = xi
    y = yi
    u = xf - xi
    v = yf - yi
    v4, v5 = make_arrow(x, y, u, v, angle, arrowsize, dydx)
    plot!(
        p,
        [xf, x+u-v5[1]],
        [yf, y+v-v5[2]],
        linewidth = linewidth,
        color = color,
        label = "",
    )
    plot!(
        p,
        [xf, x+u-v4[1]],
        [yf, y+v-v4[2]],
        linewidth = linewidth,
        color = color,
        label = "",
    )
    return p
end

function make_arrow(x, y, u, v, angle, arrowsize, dydx)
    # taken from https://discourse.julialang.org/t/how-to-draw-a-line-with-an-arrow-in-plot-jl/55974/9
    v *= dydx
    nuv = sqrt(u^2 + v^2)
    v1, v2 = [u; v] / nuv, [-v; u] / nuv
    v4 = cos(angle)*v1 + sin(angle)*v2
    v4 /= sqrt(v4[1]^2 + v4[2]^2)
    v5 = v4 - 2*(v4'*v2)*v2
    v4, v5 = arrowsize*nuv*v4, arrowsize*nuv*v5
    v4[2] /= dydx
    v5[2] /= dydx
    # aspect ratio matters...
    return v4, v5
end

function custom_legend!(
    p;
    xmarker,
    xlabel,
    box_xmin,
    box_xmax,
    labels,
    shapes,
    ys,
    textcolors,
    markercolors,
    box_excess = 0.7,
    skip_box = false,
    box_ymin = :auto,
    box_ymax = :auto,
)
    if !skip_box
        b_ymin = (box_ymin == :auto) ? ys[end]*box_excess : box_ymin
        b_ymax = (box_ymax == :auto) ? ys[1]/box_excess : box_ymax
        plot!(
            p,
            Shape([
                (box_xmin, b_ymin),
                (box_xmax, b_ymin),
                (box_xmax, b_ymax),
                (box_xmin, b_ymax),
            ]),
            fillcolor = :white,
            linewidth = 0.5,
        )
    end
    xmarkers = (xmarker isa Number) ? [xmarker] : xmarker
    for (label, shape, y, textcolor, markercolor) in
        zip(labels, shapes, ys, textcolors, markercolors)
        annotate!(
            p,
            xlabel,
            y,
            text(
                label,
                pointsize = 5,
                halign = :left,
                valign = :vcenter,
                color = textcolor,
                family = "Computer Modern",
            ),
        )
        plot!(
            p,
            xmarkers,
            y*ones(length(xmarkers)),
            markershape = shape,
            markersize = 3,
            color = markercolor,
        )
    end
end
