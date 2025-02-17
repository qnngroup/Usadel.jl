module UsadelPlot

using Usadel
using Plots
using LaTeXStrings

function Usadel.plot_theta!(
    p::Plots.Plot,
    u::Array{Float64},
    t_plot::Int,
    q_plot::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters;
    colors = :default,
)::Nothing
    sol_theta, sol_delta = split_uhat(u[:, t_plot, q_plot], pSolver, pStackup, true)
    x_n =
        pSolver.use_spectral ? chebyshev_extrema(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    xlist = []
    xoffset = 0
    for layer = 1:pStackup.num_layer
        xlist = (pStackup.l[layer] / 2) .* (x_n .+ 1) .+ xoffset
        xoffset = xlist[end]
        for ie = 1:pSolver.N_energy
            thetalist = sol_theta[:, ie, layer] .% (2 * pi)
            label = ie < 7 ? L"\Theta(x,\omega_{%$(ie)})" : ""
            plot!(
                p,
                xlist,
                thetalist,
                #markershape = :circle,
                #markersize = 1.5,
                #markerstrokewidth = 0.5,
                linewidth = 1.5,
                label = label,
                legend = :bottomleft,
                ylim = (-0.1, 0.1 + pi / 2),
                color = ie,
                palette = colors,
                framestyle = :box,
                #yticks = ([0:(pi/4):(pi/2);], ["0", "\\pi/4", "\\pi/2"]),
            )
        end
    end
    xlabel!(p, L"x/\xi_c")
    ylabel!(p, L"\Theta")
    nothing
end

function Usadel.plot_d2_theta!(
    p::Plots.Plot,
    u::Array{Float64},
    t_plot::Int,
    q_plot::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters;
    colors = :default,
)::Nothing
    sol_theta, sol_delta = split_uhat(u[:, t_plot, q_plot], pSolver, pStackup, true)
    d2_theta = zeros(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    temp = zeros(pSolver.N_grid)
    x_n =
        pSolver.use_spectral ? chebyshev_extrema(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    xlist = []
    xoffset = 0
    for layer = 1:pStackup.num_layer
        xlist = (pStackup.l[layer] / 2) .* (x_n .+ 1) .+ xoffset
        xoffset = xlist[end]
        for ie = 1:pSolver.N_energy
            thetalist = sol_theta[:, ie, layer] .% (2 * pi)
            temp = thetalist
            if pSolver.use_spectral
                Usadel.chebyshev_coeffs!(temp, pSolver.x_dct_plan_theta)
                temp = pSolver.S1S0 \ (pSolver.D2 * (temp .* (2 / pStackup.l[layer])^2))
                Usadel.chebyshev_values!(temp, pSolver.x_dct_plan_theta)
            else
                temp =
                    (-2 .* thetalist .+ thetalist[2:end] .+ thetalist[1:end-1]) .*
                    ((pSolver.N_grid - 1) / pStackup.l[layer])^2.0
            end
            d2_theta[:, ie, layer] = temp
        end
        #for ie = 1:pSolver.N_energy
        #    label = L"\partial_x^2\Theta(x,%$(pSolver.energies[ie]))"
        #    plot!(
        #        p,
        #        xlist,
        #        d2_theta[:, ie, layer],
        #        linewidth = 1.5,
        #        label = label,
        #        legend = :bottomleft,
        #        #ylim = (1e-10, 1e1),
        #        color = ie,
        #        palette = colors,
        #        framestyle = :box,
        #    )
        #end
        for ix = 1:length(xlist)
            label = L"\partial_x^2\Theta(%$(xlist[ix]),n)"
            plot!(
                p,
                pSolver.energies,
                abs.(d2_theta[ix, :, layer]),
                linewidth = 1.5,
                label = label,
                legend = :bottomleft,
                yaxis = :log,
                xaxis = :log,
                ylim = (1e-10, 1e1),
                color = ix,
                palette = colors,
                framestyle = :box,
            )
        end
    end
    #xlabel!(p, L"x")
    xlabel!(p, L"n")
    ylabel!(p, L"\partial_x^2\Theta")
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
        pSolver.use_spectral ? chebyshev_extrema(pSolver.N_grid) :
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
