"""
    function Usadel.plot_theta_reax(
        p::Plots.Plot,
        uhat::Array{ComplexF64},
        tlist::Vector{Float64},
        qlist::Vector{Float64},
        tselect::Array{Int},
        qselect::Array{Int},
        xselect::Array{Tuple{Int,Int}},
        pSolver::SolverParameters,
        pStackup::StackupParameters;
        colors::Vector{RGBA{<:Number}},
        linewidth = 1.5,
    )::Nothing

Plots theta in the complex plane on the real axis.
Will overlay plots for all indices of `tselect`, `qselect`.
For `xselect`, elements are tuples `(xindex,layer)` where `xindex`
is between `1...pSolver.N_grid`, and `layer` is between `1...pStackup.num_layer`.
"""
function Usadel.plot_theta_reax(
    p::Plots.Plot,
    uhat::Array{ComplexF64},
    tlist::Vector{Float64},
    qlist::Vector{Float64},
    tselect::Array{Int},
    qselect::Array{Int},
    xselect::Array{Tuple{Int,Int}},
    pSolver::SolverParameters,
    pStackup::StackupParameters;
    colors::Vector{RGBA{Float64}},
    linewidth = 1.5,
)::Nothing
    for (ti, tsel) in enumerate(tselect)
        for (qi, qsel) in enumerate(qselect)
            _, _, theta, _ = split_uhat(uhat[:, tsel, qsel], pSolver, pStackup)
            for (i, xsel) in enumerate(xselect)
                xi, layer = xsel
                label =
                    L"t = %$(round(tlist[tsel],sigdigits=3)), q = %$(round(qlist[qsel],sigdigits=3))"
                ci =
                    i +
                    (qi-1) * length(xselect) +
                    (ti-1) * length(qselect) * length(xselect)
                plot!(
                    p,
                    real.(theta[xi, :, layer]),
                    imag.(theta[xi, :, layer]),
                    color = ci,
                    palette = colors,
                    linewidth = linewidth,
                    label = label,
                    framestyle = :box,
                    markershape = :circ,
                )
            end
        end
    end
    xlabel!(p, L"\operatorname{Re}\Theta(z,\omega)")
    ylabel!(p, L"\operatorname{Im}\Theta(z,\omega)")
    return nothing
end
