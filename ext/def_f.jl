"""
    function Usadel.plot_def_f_theta(
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [`Usadel.plot\\_f\\_uhat!`](@ref). Returns ``\\Theta``
with shape `(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_theta(
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    _, _, theta, _ = split_uhat(uhat, pSolver, pStackup)
    ylabel = pSolver.realaxis ? L"\Theta(z,\omega)" : L"\Theta(z,i\omega_n)"
    return theta, ylabel
end

"""
    function Usadel.plot_def_f_chi(
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [`Usadel.plot\\_f\\_uhat!`](@ref). Returns ``\\chi``
with shape `(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_chi(
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    _, _, _, chi = split_uhat(uhat, pSolver, pStackup)
    if pStackup.jdir == :normal
        x_n =
            pSolver.use_spectral ? chebyshev_nodes(pSolver.N_grid) :
            range(-1, 1, pSolver.N_grid)
        z_n = (1 .+ x_n) ./ (1 .- x_n)
        for layer = 1:pStackup.num_layer
            z =
                isinf(pStackup.l[layer]) ? (layer == 1 ? -z_n : z_n) :
                pStackup.l[layer] * (x_n ./ 2 .+ 0.5)
            for nx = 1:pSolver.N_grid
                chi[nx, :, layer] .+= qtilde[layer] * z[nx]
            end
        end
    end
    ylabel = pSolver.realaxis ? L"\chi(z,\omega)" : L"\chi(z,i\omega_n)"
    return chi, ylabel
end

"""
    function Usadel.plot_def_f_phase_diff(
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [`Usadel.plot\\_f\\_uhat!`](@ref). Returns ``\\chi-\\varphi``
with shape `(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_phase_diff(
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    _, phi, _, chi = split_uhat(uhat, pSolver, pStackup)
    ylabel = pSolver.realaxis ? L"(\chi-\varphi)(z,\omega)" : L"(\chi-\varphi)(z,i\omega_n)"
    dphase = similar(chi)
    for layer = 1:pStackup.num_layer
        for ne = 1:pSolver.N_energy
            dphase[:, ne, layer] = chi[:, ne, layer] - phi[:, layer]
        end
    end
    return dphase, ylabel
end

"""
    function Usadel.plot_def_f_delta(
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [`Usadel.plot\\_f\\_uhat!`](@ref). Returns ``\\Delta``
with shape `(pSolver.N_grid, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_delta(
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    delta, _, _, _ = split_uhat(uhat, pSolver, pStackup)
    return delta, L"\Delta(z,\omega)"
end

"""
    function Usadel.plot_def_f_phi(
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [`Usadel.plot\\_f\\_uhat!`](@ref). Returns ``\\varphi``
with shape `(pSolver.N_grid, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_phi(
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    _, phi, _, _ = split_uhat(uhat, pSolver, pStackup)
    x_n =
        pSolver.use_spectral ? chebyshev_nodes(pSolver.N_grid) :
        range(-1, 1, pSolver.N_grid)
    z_n = (1 .+ x_n) ./ (1 .- x_n)
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            phi[:, layer] .= NaN
            continue
        end
        if pStackup.jdir == :normal
            z =
                isinf(pStackup.l[layer]) ? (layer == 1 ? -z_n : z_n) :
                pStackup.l[layer] * (x_n ./ 2 .+ 0.5)
            for nx = 1:pSolver.N_grid
                phi[nx, layer] += qtilde[layer] * z[nx]
            end
        end
    end
    return phi, L"\varphi(z,\omega)"
end

"""
    function Usadel.plot_def_f_dos(
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [`Usadel.plot\\_f\\_uhat!`](@ref).
Returns ``\\operatorname{Re}\\cos(\\Theta)``
"""
function Usadel.plot_def_f_dos(
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{Float64},LaTeXString}
    if !pSolver.realaxis
        error(
            "cannot plot DOS for imaginary axis solutions. ",
            "Please solve with solve_usadel_realaxis first",
        )
    end
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    _, _, theta, _ = split_uhat(uhat, pSolver, pStackup)
    ylabel = L"\operatorname{Re}\cos(\Theta(z,\omega))"
    return Float64.(real.(cos.(theta))), ylabel
end

"""
    function Usadel.plot_def_f_pairpot(
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [`Usadel.plot\\_f\\_uhat!`](@ref).
Returns ``\\operatorname{Im}\\sin(\\Theta)``
"""
function Usadel.plot_def_f_pairpot(
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{Float64},LaTeXString}
    if !pSolver.realaxis
        error(
            "cannot plot pair potential for imaginary axis solutions. ",
            "Please solve with solve_usadel_realaxis first",
        )
    end
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    _, _, theta, chi = split_uhat(uhat, pSolver, pStackup)
    ylabel = L"\operatorname{Im}\sin(\Theta(z,\omega))"
    return Float64.(imag.(sin.(theta))), ylabel
end

"""
    function Usadel.plot_def_f_matsubara_summand(
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [`Usadel.plot\\_f\\_uhat!`](@ref).
Returns ``|\\Delta| - \\omega_ne^{i(\\chi-\\varphi)}\\sin\\Theta``.
"""
function Usadel.plot_def_f_matsubara_summand(
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    # delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    delta, phi, theta, chi = split_uhat(uhat, pSolver, pStackup)
    summand = similar(theta)
    for layer = 1:pStackup.num_layers
        if pStackup.is_N[layer]
            summand[:, :, layer] .= NaN
        end
        for ne = 1:pSolver.N_energy
            omega_n = pi * t * (2 * pSolver.energies[ne] - 1)
            if pStackup.jdir == :normal
                summand[:, ne, layer] =
                    delta[:, layer] -
                    omega_n *
                    exp.(1im * (chi[:, ne, layer] - phi[:, layer])) *
                    sin.(theta[:, ne, layer])
            else
                summand[:, ne, layer] =
                    delta[:, layer] - omega_n * sin.(theta[:, ne, layer])
            end
        end
    end
    ylabel =
        pStackup.jdir == :normal ?
        L"|\Delta(z)| - \omega_ne^{i(\chi(z,i\omega_n)-\varphi(z))}\sin(\Theta(z,i\omega_n))" :
        L"\Delta(z) - \omega_n\sin(\Theta(z,i\omega_n))"
    return summand, ylabel
end

"""
    function Usadel.plot_def_f_j_energy(
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [`Usadel.plot\\_f\\_uhat!`](@ref). Returns
supercurrent density ``j_{\\omega_n}`` with shape
`(pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_j_energy(
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    _, j_energy = Usadel._calculate_spectral_current(uhat, t, q, pSolver, pStackup)
    ylabel = L"j_{\omega_n}/j_0"
    return j_energy, ylabel
end

"""
    function Usadel.plot_def_f_j_total(
        uhat::Vector{<:Number},
        qtilde::Vector{Float64},
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Tuple{Array{<:Number}, LaTeXString}

Function for use with [`Usadel.plot\\_f\\_uhat!`](@ref). Returns supercurrent
density ``j`` with shape `(pSolver.N_grid, pStackup.num_layer)`.
"""
function Usadel.plot_def_f_j_total(
    uhat::Vector{<:Number},
    qtilde::Vector{Float64},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Tuple{Array{<:Number},LaTeXString}
    j_total, _ = Usadel._calculate_spectral_current(uhat, t, q, pSolver, pStackup)
    ylabel = L"j/j_0"
    return j_total, ylabel
end
