module UsadelPlot

using Usadel
using Plots
using LaTeXStrings

function Usadel.plot_def_f_theta(
    delta::Array{Float64},
    theta::Array{Float64},
    t::Float64,
    ie::Int,
    layer::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    return theta[2:end-1]
end

function Usadel.plot_def_f_sin_theta(
    delta::Array{Float64},
    theta::Array{Float64},
    t::Float64,
    ie::Int,
    layer::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    return sin.(theta[2:end-1])
end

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
            (-2 .* theta .+ [theta[2:end]; 0] .+ [0; theta[1:end-1]]) .*
            ((pSolver.N_grid - 1) / pStackup.l[layer])^2.0
    end
    return temp[2:end-1]
end

function Usadel.plot_def_f_sc_summand(
    delta::Array{Float64},
    theta::Array{Float64},
    t::Float64,
    ie::Int,
    layer::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    temp = delta / (pi * 0.1 * (2 * pSolver.energies[ie] - 1)) - sin.(theta[2:end-1])
    temp[delta.==0] .= NaN
    return temp
end

function Usadel.plot_def_f_nondiffusive_sc_summand(
    delta::Array{Float64},
    theta::Array{Float64},
    t::Float64,
    ie::Int,
    layer::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    temp = delta / (pi * 0.1 * (2 * pSolver.energies[ie] - 1)) - sin.(theta[2:end-1])
    temp[delta.==0] .= NaN
    return temp
end

function Usadel.plot_f_theta!(
    p::Plots.Plot,
    u::Array{Float64},
    t::Float64,
    t_plot::Int,
    q_plot::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    vs_energy::Bool,
    logscale::Bool,
    f::Function,
    title::Union{String,LaTeXString};
    colors = :default,
)::Nothing
    sol_theta, sol_delta = split_uhat(u[:, t_plot, q_plot], pSolver, pStackup, true)
    plot_qty = zeros(pSolver.N_grid - 2, pSolver.N_energy, pStackup.num_layer)
    x_n =
        pSolver.use_spectral ? chebyshev_nodes(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    x_n = x_n[2:end-1]
    xlist = []
    xoffset = 0
    for layer = 1:pStackup.num_layer
        xlist = (pStackup.l[layer] / 2) .* (x_n .+ 1) .+ xoffset
        xoffset = xlist[end]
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
        if any(isnan, plot_qty[:, :, layer])
            continue
        end
        if vs_energy
            for ix = 1:length(xlist)
                label = L"\partial_x^2\Theta(%$(round(xlist[ix],sigdigits=2)),n)"
                plot!(
                    p,
                    pSolver.energies,
                    logscale ? abs.(plot_qty[ix, :, layer]) : plot_qty[ix, :, layer],
                    linewidth = 1.5,
                    label = label,
                    legend = :bottomleft,
                    yaxis = logscale ? :log : :identity,
                    xaxis = :log,
                    color = ix,
                    palette = layer % 2 == 0 ? colors : reverse(colors),
                    framestyle = :box,
                )
            end
        else
            for ie = 1:pSolver.N_energy
                label =
                    L"\partial_x^2\Theta(x,%$(round(pSolver.energies[ie], sigdigits=3)))"
                plot!(
                    p,
                    xlist,
                    logscale ? abs.(plot_qty[:, ie, layer]) : plot_qty[:, ie, layer],
                    linewidth = 1.5,
                    label = label,
                    legend = :bottomleft,
                    yaxis = logscale ? :log : :identity,
                    color = ie,
                    palette = layer % 2 == 0 ? colors : reverse(colors),
                    framestyle = :box,
                )
            end
        end
    end
    xlabel!(p, vs_energy ? L"n" : L"x")
    ylabel!(p, title)
    nothing
end

function Usadel.plot_dos!(
    p::Plots.Plot,
    u::Array{ComplexF64},
    t_plot::Int,
    q_plot::Int,
    x_plot::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters;
    colors = :default,
)::Nothing
    theta = split_thetahat(u[:, t_plot, q_plot], pSolver, pStackup, true)
    dos =
        real.(
            cos.(
                theta[
                    ((x_plot-1)%pSolver.N_grid)+1,
                    :,
                    1+Int(floor((x_plot - 1) / pSolver.N_grid)),
                ]
            )
        )
    plot!(p, pSolver.energies, dos, linewidth = 1.5, label = "", palette = colors)
    plot!(p, framestyle = :box)
    xlabel!(p, L"E/k_BT_{c0}")
    ylabel!(p, L"N(E)/N(0)")
    nothing
end

function Usadel.plot_dos!(
    p::Plots.Plot,
    u::Array{ComplexF64},
    t_plot::Int,
    q_plot::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Nothing
    theta = split_thetahat(u[:, t_plot, 1], pSolver, pStackup, true)
    x_n =
        pSolver.use_spectral ? chebyshev_nodes(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    xlist = []
    xoffset = 0
    for layer = 1:pStackup.num_layer
        xlist = vcat(xlist, (pStackup.l[layer] / 2) .* (x_n .+ 1) .+ xoffset)
        xoffset = xlist[end]
    end
    dos = real.(cos.(theta[:, :, 1]))
    for layer = 2:pStackup.num_layer
        dos = vcat(dos, real.(cos.(theta[:, :, layer])))
    end
    heatmap!(p, xlist, pSolver.energies, dos', colorbar = true)
    xlabel!(p, L"x/\xi_c")
    ylabel!(p, L"E/k_BT_{c0}")
    title!(L"N_{\rm qp}(E)/N_{\rm qp, 0}")
    nothing
end

function Usadel.plot_dos!(
    p::Plots.Plot,
    u::Array{ComplexF64},
    t_plot::Int,
    ilist::Vector{Float64},
    x_plot::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Nothing
    dos = Array{Float64}(undef, size(pSolver.energies, 1), size(ilist, 1))
    for ii = 1:size(ilist, 1)
        theta = split_thetahat(u[:, t_plot, ii], pSolver, pStackup, true)
        dos[:, ii] =
            real.(
                cos.(
                    theta[
                        ((x_plot-1)%pSolver.N_grid)+1,
                        :,
                        1+Int(floor((x_plot - 1) / pSolver.N_grid)),
                    ]
                )
            )
    end
    heatmap!(p, ilist, pSolver.energies, dos)
    xlabel!(p, L"I/I_{\rm dep}(t=0)")
    ylabel!(p, L"E/k_BT_{c0}")
    title!(L"N_{\rm qp}(E)/N_{\rm qp}(0)")
    nothing
end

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
