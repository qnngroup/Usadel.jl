"""
    function Usadel.color_energies(gradient::Symbol, pSolver::SolverParameters)

Generate a color palette for coloring over energies/Matsubara frequencies.
"""
function Usadel.color_energies(gradient::Symbol, pSolver::SolverParameters)
    N = Int(ceil(pSolver.N_energy * 1.3))
    return palette(cgrad(gradient), N, rev = true)[(end-pSolver.N_energy):end]
end

"""
    function Usadel.color_coordinates(
        gradient::Symbol,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )

Generate a color palette for coloring over coordinates.
"""
function Usadel.color_coordinates(
    gradient::Symbol,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)
    N = Int(ceil(pSolver.N_grid * pStackup.num_layer * 1.1))
    return palette(cgrad(gradient), N, rev = true)[(end-pSolver.N_grid*pStackup.num_layer):end]
end

"""
    function Usadel.plot_f_uhat!(
        p::Plots.Plot,
        uhat::Array{<:Number},
        qtilde::Array{Float64},
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        tselect::Int,
        qselect::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        vs_energy::Bool,
        logscale::Bool,
        f::Function;
        colors = Usadel.color_energies(:default, pSolver),
        linewidth = 1.5,
    )::Nothing

General function to plot functions of the unknown vector `u`.
Pass in an instance of a plot `p`, a solution `u`, list of temperatures and superfluid momenta
`tlist` and `qlist`, solver parameters `pSolver`, stackup parameters `pStackup`.
Select which value of ``q`` and ``t`` at which the solution should be plotted with `qselect` and `tselect`.
If `vs_energy` is `true`, will use ``\\omega_n`` (or ``\\omega``) for the x axis, otherwise uses ``z``.
If `logscale` is `true`, will logscale the y axis.
`f` must be a function with the following signature:

`(Vector{<:Number}, Vector{Float64}, Float64, Float64, SolverParameters, StackupParameters) -> Tuple{Array{<:Number}, LaTeXString}`

See [`plot_def_f_matsubara_summand`](@ref) for an example. Set the color palette with `colors`.
See [`color_energies`](@ref) and [`color_coordinates`](@ref) for examples of how to generate a color palette.
"""
function Usadel.plot_f_uhat!(
    p::Plots.Plot,
    uhat::Array{<:Number},
    qtilde::Array{Float64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    tselect::Int,
    qselect::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    vs_energy::Bool,
    logscale::Bool,
    f::Function;
    colors = Usadel.color_energies(:default, pSolver),
    linewidth = 1.5,
)::Nothing
    t = tlist[tselect]
    q = qlist[qselect]
    omega_n = pi * t * (2 * pSolver.energies .- 1)
    plot_qty, ylabel =
        f(uhat[:, tselect, qselect], qtilde[:, tselect, qselect], t, q, pSolver, pStackup)
    z_0 = 0
    x_n =
        pSolver.use_spectral ? chebyshev_nodes(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    z_n = (1 .+ x_n) ./ (1 .- x_n)
    if size(plot_qty) != (pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
        if vs_energy
            error("can't plot non-energy dependent quantity vs energy")
        end
    end
    markercycle = [:circle, :rect, :diamond, :utriangle]
    for layer = 1:pStackup.num_layer
        if isinf(pStackup.l[layer])
            z = (layer == 1) ? -z_n : z_n .+ z_0
        else
            z = pStackup.l[layer] * (x_n ./ 2 .+ 0.5) .+ z_0
        end
        if !isinf(pStackup.l[layer])
            z_0 += pStackup.l[layer]
        end
        if vs_energy
            for nx = 1:length(z)
                label = L"z = %$(round(z[nx],sigdigits=2))"
                plot!(
                    p,
                    pSolver.realaxis ? pSolver.energies : omega_n,
                    logscale ? abs.(plot_qty[nx, :, layer]) : plot_qty[nx, :, layer],
                    linewidth = linewidth,
                    label = label,
                    legend = :bottomleft,
                    yaxis = logscale ? :log : :identity,
                    color = nx,
                    palette = colors[((layer-1)*length(z)+1):(layer*length(z))],
                    framestyle = :box,
                    markershape = markercycle[layer%4],
                    markersize = 1,
                )
            end
        else
            if size(plot_qty) != (pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
                Elist = [1]
                E_series = false
            else
                Elist = 1:pSolver.N_energy
                E_series = true
            end
            for ne in Elist
                if pSolver.realaxis
                    label = L"\omega = %$(round(pSolver.energies[ne],sigdigits=3))"
                else
                    label = L"i\omega_n = i%$(round(omega_n[ne],sigdigits=3))"
                end
                if layer != 1
                    label = ""
                end
                plot!(
                    p,
                    z,
                    E_series ?
                    (logscale ? abs.(plot_qty[:, ne, layer]) : plot_qty[:, ne, layer]) :
                    (logscale ? abs.(plot_qty[:, layer]) : plot_qty[:, layer]),
                    linewidth = linewidth,
                    label = E_series ? label : "",
                    legend = :bottomleft,
                    yaxis = logscale ? :log : :identity,
                    color = ne,
                    palette = colors,
                    framestyle = :box,
                )
            end
        end
    end
    if vs_energy
        if pSolver.realaxis
            xlabel!(p, L"\hbar\omega/k_BT_{c0}")
        else
            xlabel!(p, L"\hbar\omega_n/k_BT_{c0}")
        end
    else
        xlabel!(p, L"x/\xi_{c0}")
    end
    ylabel!(p, ylabel)
    return nothing
end
