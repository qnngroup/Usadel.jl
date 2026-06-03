# monolayer with Dirichlet boundary conditions
function f_usadel_monolayer(
    uhat::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    f = Usadel.f_usadel(uhat, t, q, pSolver, pStackup)
    s_theta = Usadel.slice_theta(pSolver, pStackup)
    # replace boundary conditions with Dirichlet so we force a gradient
    for ne = 1:(pSolver.N_energy)
        s_theta_energy = s_theta[Usadel.slice_greens_func_energy(pSolver, pStackup, ne)]
        for layer = 1:(pStackup.num_layer)
            s_theta_layer = s_theta_energy[Usadel.slice_greens_func_layer(pSolver, layer)]
            f[s_theta_layer[pSolver.bc_idx[1]]] =
                pSolver.dirichlet[1]' * uhat[s_theta_layer]
            f[s_theta_layer[pSolver.bc_idx[2]]] = pSolver.neumann[2]' * uhat[s_theta_layer]
        end
    end
    return f
end

function plot_chebyshev_magnitude_monolayer()
    t = 0.1
    q = 0.0
    # stackup config
    pStackup = make_stackups()[4]
    # solver config
    N_grid = 100
    N_angle = 10
    pJFNK = JFNKParameters(20, 50)
    pSolvers = []
    for N_energy in [4, 8]
        pSolver =
            SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monienfrac)
        push!(pSolvers, pSolver)
    end
    E_max = pSolvers[1].energies[end]
    p = plot()
    for (pSolver, markershape, colorscheme) in zip(
        pSolvers,
        [:circ, :rect],
        [:linear_blue_5_95_c73_n256, :linear_kry_0_97_c73_n256],
    )
        # solution is not in the same coordinate system as what generate_uinit_vortex uses,
        # but this should give roughly the right shape
        uinit = Usadel.generate_uinit(t, q, pSolver, pStackup)
        # use incorrect jacobian
        qtilde_init = Usadel.get_qtilde(uinit, q, pSolver, pStackup)
        Jf_usadel =
            Usadel.jf_approx(uinit, qtilde_init, t, q, pSolver.N_grid, pSolver, pStackup)
        lu_Jf = lu(Jf_usadel)
        preconditioner = (output, input) -> output[:] = lu_Jf \ input
        converged, gcr_iter, newton_err, u = Usadel.newton(
            (uh_t) -> f_usadel_monolayer(uh_t, t, q, pSolver, pStackup),
            preconditioner,
            uinit,
            pSolver.pJFNK,
        )
        if (!converged)
            error_msg = "did not converge for t = $(t), q = $(q), "
            error_msg *= "gcr iter = $(gcr_iter), "
            error_msg *= "newton err = $(newton_err)"
            error(error_msg)
        end
        theta = u[Usadel.slice_theta(pSolver, pStackup)]
        # plot
        N_colors = sum(pSolver.energies .<= E_max)
        N = Int(ceil(N_colors * 1.2))
        N_excess = div(N - N_colors, 2)
        colors = palette(cgrad(colorscheme), N)[(N_excess+1):(end-N_excess)]
        for ne = 1:pSolver.N_energy
            if pSolver.energies[ne] > E_max
                continue
            end
            s_theta_energy = Usadel.slice_greens_func_energy(pSolver, pStackup, ne)
            s_theta_layer = s_theta_energy[Usadel.slice_greens_func_layer(pSolver, 1)]
            # just do first layer
            thetahat = theta[s_theta_layer]
            omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
            plot!(
                p,
                abs.(thetahat ./ thetahat[1]),
                color = ne,
                palette = colors,
                yaxis = :log,
                markershape = markershape,
                markersize = 2,
                label = L"\hat\Theta_k(\omega_n = %$(round(omega_n, sigdigits=2)))",
            )
        end
    end
    xlabel!(p, L"k")
    ylabel!(p, L"\hat\Theta_k(\omega_n)/\hat\Theta_k(\omega_0)")
    plot!(p, legend = false, yticks = 10.0 .^ (-20:4:0), ylim = (1e-21, 1e1))
    return p
end

# bilayer
function plot_chebyshev_magnitude_bilayer()
    t = 0.1
    q = 0.0
    # stackup config
    pStackup = make_stackups()[2]
    # solver config
    N_grid = 100
    N_angle = 10
    pJFNK = JFNKParameters(20, 50)
    pSolvers = []
    for N_energy in [4, 8]
        pSolver =
            SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monienfrac)
        push!(pSolvers, pSolver)
    end
    E_max = pSolvers[1].energies[end]
    p = plot()
    for (pSolver, markershape, colorscheme) in zip(
        pSolvers,
        [:circ, :rect],
        [:linear_blue_5_95_c73_n256, :linear_kry_0_97_c73_n256],
    )
        u, converged, _, _, _ =
            solve_usadel_matsubara([t], [q], 1, pSolver, pStackup, false)
        theta = u[Usadel.slice_theta(pSolver, pStackup), 1, 1]
        # plot
        N_colors = sum(pSolver.energies .<= E_max)
        N = Int(ceil(N_colors * 1.2))
        N_excess = div(N - N_colors, 2)
        colors = palette(cgrad(colorscheme), N)[(N_excess+1):(end-N_excess)]
        for ne = 1:pSolver.N_energy
            if pSolver.energies[ne] > E_max
                continue
            end
            s_theta_energy = Usadel.slice_greens_func_energy(pSolver, pStackup, ne)
            # just do top (N) layer
            s_theta_layer = s_theta_energy[Usadel.slice_greens_func_layer(pSolver, 1)]
            thetahat = theta[s_theta_layer]
            omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
            plot!(
                p,
                abs.(thetahat ./ thetahat[1]),
                color = ne,
                palette = colors,
                yaxis = :log,
                markershape = markershape,
                markersize = 2,
                label = L"\hat\Theta_k(\omega_n = %$(round(omega_n, sigdigits=2)))",
            )
        end
    end
    xlabel!(p, L"k")
    ylabel!(p, L"\hat\Theta_k(\omega_n)/\hat\Theta_k(\omega_0)")
    plot!(p, legend = false, yticks = 10.0 .^ (-20:4:0), ylim = (1e-21, 1e1))
    return p
end

include("vortex/util.jl")
include("vortex/equation.jl")
include("vortex/init.jl")
include("vortex/solver.jl")

function plot_chebyshev_magnitude_vortex()
    t = 0.1
    h = 0.0
    N_grid = 100
    N_angle = 10
    pJFNK = JFNKParameters(20, 100)
    pSolvers = []
    for N_energy in [4, 8]
        pSolver =
            SolverParameters(N_grid, N_energy, N_angle, pJFNK, :ultraspherical, :monienfrac)
        push!(pSolvers, pSolver)
    end
    E_max = pSolvers[1].energies[end]
    p = plot()
    for (pSolver, markershape, colorscheme) in zip(
        pSolvers,
        [:circ, :rect],
        [:linear_blue_5_95_c73_n256, :linear_kry_0_97_c73_n256],
    )
        u, converged, gcr_iter, newton_err = solve_usadel_vortex([t], [h], pSolver)
        theta = u[slice_theta(pSolver), 1, 1]
        # plot
        N_colors = sum(pSolver.energies .<= E_max)
        N = Int(ceil(N_colors * 1.3))
        N_excess = div(N - N_colors, 2)
        colors = palette(cgrad(colorscheme), N)[(N_excess+1):(end-N_excess)]
        for ne = 1:pSolver.N_energy
            if pSolver.energies[ne] > E_max
                continue
            end
            s_theta_energy = slice_theta_energy(pSolver, ne)
            thetahat = theta[s_theta_energy]
            omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
            plot!(
                p,
                abs.(thetahat ./ thetahat[1]),
                color = ne,
                palette = colors,
                yaxis = :log,
                markershape = markershape,
                markersize = 2,
                label = L"\hat\Theta_k(\omega_n = %$(round(omega_n, sigdigits=2)))",
            )
        end
    end
    xlabel!(p, L"k")
    ylabel!(p, L"\hat\Theta_k(\omega_n)/\hat\Theta_k(\omega_0)")
    return plot!(p, legend = false, yticks = 10.0 .^ (-20:4:0), ylim = (1e-21, 1e1))
end

function plot_chebyshev_magnitude()
    pa = plot_chebyshev_magnitude_bilayer()
    plot_arrow_semilogy!(pa, [40, 1e-13], [62, 2e-11]; dydx = 5.8)
    annotate!(
        pa,
        67,
        2e-11,
        text(
            L"\omega_n\uparrow",
            pointsize = 8,
            halign = :left,
            valign = :top,
            color = :black,
            family = "Computer Modern",
        ),
    )
    annotate!(
        pa,
        68,
        1e-3,
        text(
            L"N_{\textrm{energy}}",
            pointsize = 8,
            halign = :hcenter,
            valign = :vcenter,
            color = :black,
            family = "Computer Modern",
        ),
    )
    palettes = [:linear_blue_5_95_c73_n256, :linear_kry_0_97_c73_n256]
    plot!(
        pa,
        55:5:65,
        1e-5 * ones(3),
        markershape = :circ,
        markersize = 2,
        color = [64, 128, 192],
        palette = palettes[1],
    )
    annotate!(
        pa,
        80,
        1e-5,
        text(
            L"4",
            pointsize = 8,
            halign = :left,
            valign = :vcenter,
            color = :black,
            family = "Computer Modern",
        ),
    )
    plot!(
        pa,
        55:5:65,
        1e-7 * ones(3),
        markershape = :rect,
        markersize = 2,
        color = [64, 128, 192],
        palette = palettes[2],
    )
    annotate!(
        pa,
        80,
        1e-7,
        text(
            L"8",
            pointsize = 8,
            halign = :left,
            valign = :vcenter,
            color = :black,
            family = "Computer Modern",
        ),
    )
    pb = plot_chebyshev_magnitude_vortex()
    pc = plot_chebyshev_magnitude_monolayer()
    for p in [pb, pc]
        plot!(p, ylabel = "")
        plot!(p, yticks = (10.0 .^ (-20:4:0), repeat([""], 6)))
        plot!(p, left_margin = -5mm)
    end
    for p in [pa, pb, pc]
        plot!(p, framestyle = :box)
        plot!(p, xticks = [0, 16, 32, 64])
    end
    for (label, p) in zip(("a", "b", "c"), (pa, pb, pc))
        annotate!(
            p,
            80,
            2e0,
            text(
                L"\textbf{(%$(label))}",
                pointsize = 10,
                halign = :left,
                valign = :top,
                color = :black,
                family = "Computer Modern",
            ),
        )
    end
    p = plot(pa, pb, pc, layout = (1, 3))
    resize_fig!(p, (12, 5))
    savefig(p, "images/chebyshev_convergence.pdf")
    return p
end
