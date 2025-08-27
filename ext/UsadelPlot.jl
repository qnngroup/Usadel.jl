module UsadelPlot

using Usadel
using Plots
using LaTeXStrings

"""
    function Usadel.plot_def_f_theta(
        delta::Array{Float64},
        theta::Array{Float64},
        t::Float64,
        ie::Int,
        layer::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Array{Float64}

Function for use with [Usadel.plot\\_f\\_theta!](@ref). Returns ``\\Theta``
"""
function Usadel.plot_def_f_theta(
    delta::Array{Float64},
    theta::Array{Float64},
    t::Float64,
    ie::Int,
    layer::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    return theta
end

"""
    function Usadel.plot_def_f_sin_theta(
        delta::Array{Float64},
        theta::Array{Float64},
        t::Float64,
        ie::Int,
        layer::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Array{Float64}

Function for use with [Usadel.plot\\_f\\_theta!](@ref). Returns ``\\sin\\Theta``
"""
function Usadel.plot_def_f_sin_theta(
    delta::Array{Float64},
    theta::Array{Float64},
    t::Float64,
    ie::Int,
    layer::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    return sin.(theta)
end

"""
    function Usadel.plot_def_f_delta(
        delta::Array{Float64},
        theta::Array{Float64},
        t::Float64,
        ie::Int,
        layer::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Array{Float64}

Function for use with [Usadel.plot\\_f\\_theta!](@ref). Returns ``\\Delta``
"""
function Usadel.plot_def_f_delta(
    delta::Array{Float64},
    theta::Array{Float64},
    t::Float64,
    ie::Int,
    layer::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    return delta
end

"""
    function Usadel.plot_def_f_d2_theta(
        delta::Array{Float64},
        theta::Array{Float64},
        t::Float64,
        ie::Int,
        layer::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Array{Float64}

Function for use with [Usadel.plot\\_f\\_theta!](@ref). Returns ``\\partial_x^2\\Theta``
"""
function Usadel.plot_def_f_d2_theta(
    delta::Array{Float64},
    theta::Array{Float64},
    t::Float64,
    ie::Int,
    layer::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    temp = zeros(pSolver.N_grid)
    if pSolver.use_spectral
        temp = theta
        Usadel.chebyshev_coeffs!(temp, pSolver.dct_g2c)
        temp = pSolver.S1S0 \ (pSolver.D2 * (temp .* (2 / pStackup.l[layer])^2))
        Usadel.chebyshev_values!(temp, pSolver.dct_c2g)
    else
        temp =
            (-2 .* theta .+ [theta[2:end]; 0] .+ [0; theta[1:(end-1)]]) .*
            ((pSolver.N_grid - 1) / pStackup.l[layer])^2.0
    end
    return temp
end

"""
    function Usadel.plot_def_f_sc_summand(
        delta::Array{Float64},
        theta::Array{Float64},
        t::Float64,
        ie::Int,
        layer::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Array{Float64}

Function for use with [Usadel.plot\\_f\\_theta!](@ref). Returns ``\\partial_x^2\\Theta``
"""
function Usadel.plot_def_f_sc_summand(
    delta::Array{Float64},
    theta::Array{Float64},
    t::Float64,
    ie::Int,
    layer::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    omega_n = pi * t * (2 * pSolver.energies[ie] - 1)
    weight = pSolver.matsubara_weights[ie]
    temp = Vector{Float64}(undef, pSolver.N_grid)
    temp .= NaN
    if pStackup.is_N[layer]
        return temp
    end
    for nx = 1:pSolver.N_grid
        #temp[nx] = weight * (delta[nx] / omega_n - sin.(theta[nx]))
        #temp[nx] = (delta[nx] / omega_n - sin.(theta[nx]))
        temp[nx] = delta[nx] - omega_n * sin.(theta[nx])
    end
    return temp
end

"""
    function Usadel.plot_f!(
        p::Plots.Plot,
        u::Array{Float64},
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        qselect::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        vs_energy::Bool,
        logscale::Bool,
        f::Function,
        custom_ylabel::Union{String,LaTeXString};
        colors = :default,
        linewidth = 1.5,
    )::Nothing

General function to plot functions of the unknown vector `u`.
Pass in an instance of a plot `p`, a solution `u`, list of temperatures and superfluid momenta
`tlist` and `qlist`, solver parameters `pSolver`, stackup parameters `pStackup`.
If `vs_energy`, will use ``\\omega_n`` for the x axis, otherwise uses ``x``.
If `logscale`, will logscale the y axis. `f` must be a function with the following signature:

`(Array{Float64}, Array{Float64}, Float64, Int, Int, SolverParameters, StackupParameters) -> Array{Float64}`

See [plot\\_def\\_f\\_sc\\_summand](@ref) for an example. Set the ylabel with `custom_ylabel`,
and set the color palette with `colors`.
"""
function Usadel.plot_f!(
    p::Plots.Plot,
    u::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    qselect::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    vs_energy::Bool,
    logscale::Bool,
    f::Function,
    custom_ylabel::Union{String,LaTeXString};
    colors = :default,
    linewidth = 1.5,
)::Nothing
    t_plot = 1
    t = tlist[t_plot]
    sol_delta, sol_theta = split_uhat(u[:, t_plot, qselect], pSolver, pStackup)
    plot_qty = zeros(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    x_n =
        pSolver.use_spectral ? chebyshev_nodes(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    xlist = []
    xoffset = 0
    markercycle = [:circle, :rect, :diamond, :utriangle]
    for layer = 1:pStackup.num_layer
        xlist = (pStackup.l[layer] / 2) .* (x_n .+ 1) .+ xoffset
        xoffset += pStackup.l[layer]
        for ie = 1:pSolver.N_energy
            plot_qty[:, ie, layer] = f(
                sol_delta[:, layer],
                sol_theta[:, ie, layer] .% (2 * pi),
                t,
                ie,
                layer,
                pSolver,
                pStackup,
            )
        end
        if vs_energy
            for ix = 1:length(xlist)
                label = L"f\circ\Theta(%$(round(xlist[ix],sigdigits=2)),n)"
                plot!(
                    p,
                    pSolver.energies,
                    logscale ? abs.(plot_qty[ix, :, layer]) : plot_qty[ix, :, layer],
                    linewidth = linewidth,
                    label = label,
                    legend = :bottomleft,
                    yaxis = logscale ? :log : :identity,
                    xaxis = :log,
                    color = ix,
                    palette = colors[((layer-1)*length(xlist)+1):(layer*length(xlist))],
                    framestyle = :box,
                    markershape = markercycle[layer%4],
                    markersize = 1,
                )
            end
        else
            for ie = 1:pSolver.N_energy
                label = L"f\circ\Theta(x,%$(round(pSolver.energies[ie], sigdigits=3)))"
                plot!(
                    p,
                    xlist,
                    logscale ? abs.(plot_qty[:, ie, layer]) : plot_qty[:, ie, layer],
                    linewidth = linewidth,
                    label = label,
                    legend = :bottomleft,
                    yaxis = logscale ? :log : :identity,
                    color = ie,
                    palette = colors,
                    framestyle = :box,
                )
            end
        end
    end
    xlabel!(p, vs_energy ? L"n" : L"x/\xi_{c0}")
    ylabel!(p, custom_ylabel)
    nothing
end

"""
    function Usadel.plot_dos!(
        p::Plots.Plot,
        u::Array{ComplexF64},
        current::Array{Float64},
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        xselect::Union{Symbol,Vector{Int}},
        tselect::Union{Symbol,Vector{Int}},
        iselect::Union{Symbol,Vector{Int}},
        pSolver::SolverParameters,
        pStackup::StackupParameters;
        colors = :default,
        linewidth = 1.5,
    )::Nothing

Function to plot local density of states (DOS) for quasiparticles.
Can plot either multiple series on a normal line plot, or can plot a heatmap.
Pass in an instance of a plot `p`, a solution `u`, current array `current`,
list of temperatures and superfluid momenta `tlist` and `qlist`.
`xselect`, `tselect`, and `iselect` can either be `:all` or a vector of indices
over which to plot the DOS. If one of the selects is `:all` and the other vectors only
have one element, then a heatmap will be generated. Otherwise a regular
lineplot will be generated and the various curves will be overlaid.
Also provide solver parameters `pSolver`, stackup parameters `pStackup`.
Set the color palette with `colors`.
"""
function Usadel.plot_dos!(
    p::Plots.Plot,
    u::Array{ComplexF64},
    current::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    xselect::Union{Symbol,Vector{Int}},
    tselect::Union{Symbol,Vector{Int}},
    iselect::Union{Symbol,Vector{Int}},
    pSolver::SolverParameters,
    pStackup::StackupParameters;
    colors = :default,
    linewidth = 1.5,
)::Nothing
    heatmap_mode = :none
    size_theta = pStackup.num_layer * pSolver.N_grid
    if xselect == :all
        xselect = collect(1:size_theta)
        if !(iselect isa Symbol) & !(tselect isa Symbol)
            if (length(iselect) == 1) & (length(tselect) == 1)
                # heatmap for x
                heatmap_mode = :position
                ptitle = L"z/\xi_{c0}"
            end
        end
    end
    if iselect == :all
        iselect = collect(1:length(qlist))
        if !(tselect isa Symbol)
            if (length(xselect) == 1) & (length(tselect) == 1)
                # heatmap for current
                heatmap_mode = :current
                ptitle = L"I/I_{\rm dep}(t=0)"
            end
        end
    end
    if tselect == :all
        tselect = collect(1:length(tlist))
        if (length(xselect) == 1) & (length(iselect) == 1)
            # heatmap for temperature
            heatmap_mode = :temperature
            ptitle = L"t"
        end
    end
    # get list of x coordinates
    xlist = []
    xoffset = 0
    for layer = 1:pStackup.num_layer
        xlist = vcat(
            xlist,
            (pStackup.l[layer] / 2) .* (Usadel.chebyshev_nodes(pSolver.N_grid) .+ 1) .+
            xoffset,
        )
        xoffset = xlist[end]
    end
    # trim xlist, ilist, tlist
    xlist = xlist[xselect]
    ilist = vec(current[iselect, tselect])
    tlist = tlist[tselect]
    if length(iselect) > 1
        qend = length(iselect)
        while (qend > 1) & (ilist[qend] < ilist[qend-1])
            qend -= 1
        end
        ilist = ilist[1:qend]
        iselect = iselect[1:qend]
    end
    # create array of theta[:,xsel,tsel,isel]
    theta = Array{ComplexF64}(
        undef,
        pSolver.N_energy,
        length(xlist),
        length(tlist),
        length(ilist),
    )
    for (ti, tsel) in enumerate(tselect)
        for (ii, isel) in enumerate(iselect)
            theta_x = split_thetahat(u[:, tsel, isel], pSolver, pStackup)
            for (xi, xsel) in enumerate(xselect)
                xmod = ((xsel - 1) % pSolver.N_grid) + 1
                layer = 1 + Int(floor((xsel - 1) / pSolver.N_grid))
                theta[:, xi, ti, ii] = theta_x[xmod, :, layer]
            end
        end
    end
    dos = real.(cos.(theta))

    if heatmap_mode == :none
        # just loop over everything and plot it
        for (xi, x) in enumerate(xlist)
            for (ti, t) in enumerate(tlist)
                for (ii, i) in enumerate(ilist)
                    label =
                        L"z=%$(round(x,sigdigits=3)), t=%$(round(t,sigdigits=3)), i=%$(round(i,sigdigits=3))"
                    plot!(
                        p,
                        dos[:, xi, ti, ii],
                        pSolver.energies,
                        linewidth = linewidth,
                        label = label,
                        color = ii,
                        palette = colors,
                    )
                end
            end
        end
    else
        # heatmap
        if heatmap_mode == :position
            x = xlist
            dos_slice = dos[:, :, 1, 1]
        elseif heatmap_mode == :temperature
            x = tlist
            dos_slice = dos[:, 1, :, 1]
        elseif heatmap_mode == :current
            x = vec(ilist)
            dos_slice = dos[:, 1, 1, :]
        end
        heatmap!(p, x, pSolver.energies, dos_slice, color = colors)
        # create colorbar (hacky cause GR doesn't support rotation)
    end
    plot!(p, framestyle = :box)
    if heatmap_mode == :none
        ylabel!(p, L"\hbar\omega/k_BT_{c0}")
        xlabel!(p, L"N_{\rm qp}(\hbar\omega)/N_{\rm qp,0}")
    else
        ylabel!(p, L"\hbar\omega/k_BT_{c0}")
        xlabel!(p, ptitle)
        title!(p, L"N_{\rm qp}(\hbar\omega)/N_{\rm qp,0}")
    end
    if heatmap_mode != :none
        crange = range(0, maximum(dos_slice), length = 50)
        println(crange)
        xticks = [0, floor(crange[end])]
        heatmap!(
            p,
            crange,
            [0],
            crange',
            colorbar = false,
            yticks = nothing,
            xticks = xticks,
            xlabel = L"N_{qp}",
            xguidefontcolor = :white,
            xtickfontcolor = :white,
            framestyle = :box,
            color = colors,
            bg_inside = nothing,
            inset = (1, bbox(0.03, 0.03, 0.5, 0.05, :top, :right)),
            subplot = 2,
        )
    end
    nothing
end

"""
    function Usadel.plot_iq!(
        p::Plots.Plot,
        u::Array{Float64},
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Nothing

Plots the current-momentum relation. Provide a plot handle `p`,
a solution `u`, list of temperatures and momenta `tlist`, `qlist`,
and solver/stackup parameters `pSolver`, `pStackup`.
"""
function Usadel.plot_iq!(
    p::Plots.Plot,
    u::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Nothing
    current = calculate_current(u, tlist, qlist, pSolver, pStackup)
    for (ti, t) in enumerate(tlist)
        plot!(
            p,
            qlist,
            current[:, ti],
            markershape = :circle,
            markersize = 2,
            label = L"t = %$(t)",
        )
    end
    xlabel!(p, L"q\xi_c")
    ylabel!(p, L"I/I_{\rm dep}(t=0)")
    nothing
end

end
