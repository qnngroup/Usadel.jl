# functions for evaluating Theta PDE and Delta self-consistency equation
# Also conversion between theta, delta and the simulation unknown vector

# functions for indexing unknown variable
@inline function size_u(pSolver::SolverParameters, pBilayer::BilayerParameters)::Int
    return (pBilayer.ss ? 0 : -pSolver.N_grid) + (2 * pSolver.N_energy + 2) * pSolver.N_grid
end

@inline function slice_layer(pSolver::SolverParameters, layer::Int)::StepRange{Int64,Int64}
    return layer:2:2*pSolver.N_grid
end

@inline function slice_delta(
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::UnitRange{Int64}
    return pBilayer.ss ? (1:2*pSolver.N_grid) : (1:pSolver.N_grid)
end

@inline function slice_delta(
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
    layer::Int,
)::StepRange{Int64,Int64}
    if layer == 1
        return pBilayer.ss ? (1:2:2*pSolver.N_grid) : (1:1:pSolver.N_grid)
    else
        return 2:2:2*pSolver.N_grid
    end
end

@inline function slice_theta(
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::UnitRange{Int64}
    return (pBilayer.ss ? 0 : -pSolver.N_grid) .+
           (2*pSolver.N_grid+1:(2*pSolver.N_energy+2)*pSolver.N_grid)
end

@inline function slice_theta_ne(ne::Int64, pSolver::SolverParameters)::UnitRange{Int64}
    return (2*ne-2)*pSolver.N_grid+1:2*ne*pSolver.N_grid
end

@inline function slice_theta_ne(
    ne::Int64,
    pSolver::SolverParameters,
    layer::Int,
)::StepRange{Int64,Int64}
    if layer == 1
        return (2*ne-2)*pSolver.N_grid+1:2:2*ne*pSolver.N_grid
    else
        return (2*ne-2)*pSolver.N_grid+2:2:2*ne*pSolver.N_grid
    end
end

function split_thetahat(
    thetahat::Vector{<:Number},
    pSolver::SolverParameters,
    reverse_theta::Bool,
)::Array{<:Number}
    theta = Array{eltype(thetahat)}(undef, pSolver.N_grid, pSolver.N_energy, 2)
    theta_i = Vector{eltype(thetahat)}(undef, pSolver.N_grid)
    for ne = 1:pSolver.N_energy
        for i = 1:2
            theta_i = thetahat[slice_theta_ne(ne, pSolver, i)]
            if (pSolver.use_spectral)
                chebyshev_values!(theta_i, pSolver.x_dct_plan_theta)
                if (reverse_theta)
                    reverse!(theta_i)
                end
            end
            theta[:, ne, i] = theta_i
        end
    end
    return theta
end

function split_deltahat(
    deltahat::Vector{Float64},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
    reverse_delta::Bool,
)::Array{Float64}
    N_layer = pBilayer.ss ? 2 : 1
    delta = Array{Float64}(undef, pSolver.N_grid, 2)
    delta_i = Vector{Float64}(undef, pSolver.N_grid)
    for i = 1:2
        if i > N_layer
            delta_i = zeros(pSolver.N_grid)
        else
            delta_i = deltahat[slice_delta(pSolver, pBilayer, i)]
            if (pSolver.use_spectral)
                chebyshev_values!(delta_i, pSolver.x_dct_plan_delta)
                if (reverse_delta)
                    reverse!(delta_i)
                end
            end
        end
        delta[:, i] = delta_i
    end
    return delta
end

function split_uhat(
    uhat::Vector{<:Number},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
    reverse_u::Bool,
)::Tuple{Array{<:Number},Array{<:Number}}
    delta =
        split_deltahat(uhat[slice_delta(pSolver, pBilayer)], pSolver, pBilayer, reverse_u)
    theta = split_thetahat(uhat[slice_theta(pSolver, pBilayer)], pSolver, reverse_u)
    return theta, delta
end

# general definition for SN and SS' bilayers (delta_top is taken to be zero in SN bilayer)
function generate_uhat!(
    theta_bot::Vector{<:Number},
    theta_top::Vector{<:Number},
    delta_bot::Vector{<:Number},
    delta_top::Vector{<:Number},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Vector{<:Number}
    uhat = Vector{eltype(theta_bot)}(undef, size_u(pSolver, pBilayer))
    if (pSolver.use_spectral)
        reverse!(delta_bot)
        chebyshev_coeffs!(delta_bot, pSolver.x_dct_plan_delta)
    end
    uhat[slice_delta(pSolver, pBilayer)[slice_delta(pSolver, pBilayer, 1)]] = delta_bot
    if pBilayer.ss
        if (pSolver.use_spectral)
            reverse!(delta_top)
            chebyshev_coeffs!(delta_top, pSolver.x_dct_plan_delta)
        end
        uhat[slice_delta(pSolver, pBilayer)[slice_delta(pSolver, pBilayer, 2)]] = delta_top
    end
    for ne = 1:pSolver.N_energy
        theta_bot_slice = theta_bot[(ne-1)*pSolver.N_grid+1:ne*pSolver.N_grid]
        theta_top_slice = theta_top[(ne-1)*pSolver.N_grid+1:ne*pSolver.N_grid]
        if (pSolver.use_spectral)
            reverse!(theta_bot_slice)
            reverse!(theta_top_slice)
            chebyshev_coeffs!(theta_bot_slice, pSolver.x_dct_plan_theta)
            chebyshev_coeffs!(theta_top_slice, pSolver.x_dct_plan_theta)
        end
        uhat[slice_theta(pSolver, pBilayer)[slice_theta_ne(ne, pSolver, 1)]] =
            theta_bot_slice
        uhat[slice_theta(pSolver, pBilayer)[slice_theta_ne(ne, pSolver, 2)]] =
            theta_top_slice
    end
    return uhat
end

# overload definition for SN bilayer
function generate_uhat!(
    theta_bot::Vector{<:Number},
    theta_top::Vector{<:Number},
    delta_bot::Vector{<:Number},
    pBilayer::BilayerParameters,
    pSolver::SolverParameters,
)::Vector{<:Number}
    return generate_uhat!(
        theta_bot,
        theta_top,
        delta_bot,
        zeros(pSolver.N_grid),
        pBilayer,
        pSolver,
    )
end

@inline function f_theta_ultraspherical!(
    uhat_theta::AbstractVector{<:Number},
    delta::Array{Float64},
    ne::Int,
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
    f::Vector{<:Number},
    nonlinear::Vector{<:Number},
    temp::Vector{<:Number},
    cos_theta::Vector{<:Number},
    sin_theta::Vector{<:Number},
)::Nothing
    # energy term
    E =
        pSolver.complex_theta ? -2im * pSolver.energies[ne] :
        2 * pi * t * (2 * pSolver.energies[ne] + 1)
    # get theta_n/theta_s
    for layer = 1:2
        theta = uhat_theta[slice_layer(pSolver, layer)]
        chebyshev_values!(theta, pSolver.x_dct_plan_theta)
        l = layer == 1 ? pBilayer.ls : pBilayer.ln
        Dr = layer == 1 ? 1.0 : pBilayer.Dr
        for nx = 1:pSolver.N_grid
            nonlinear[nx] =
                2 * delta[nx, layer] * cos(theta[nx]) -
                sin(theta[nx]) * (E + (Dr * q^2) * cos(theta[nx]))
        end
        # convert nonlinear term back to ultraspherical basis
        chebyshev_coeffs!(nonlinear, pSolver.x_dct_plan_theta)
        temp = pSolver.S1S0 * nonlinear
        nonlinear = ((l / 2)^2) / Dr * temp
        theta = uhat_theta[slice_layer(pSolver, layer)]
        # 2nd spatial derivative with ultraspherical differentiation matrix D2
        temp = pSolver.D2 * theta + nonlinear
        # Neumann BC with vacuum
        temp[pSolver.N_grid-1] = pSolver.neumann[layer]' * theta
        if layer == 1
            # Dirichlet continuity BC
            temp[pSolver.N_grid] =
                (pBilayer.gamma * 2 / pBilayer.ln) *
                (pSolver.neumann[1]' * uhat_theta[slice_layer(pSolver, 2)]) + sin(
                    pSolver.dirichlet[2]' * uhat_theta[slice_layer(pSolver, 1)] -
                    pSolver.dirichlet[1]' * uhat_theta[slice_layer(pSolver, 2)],
                )
        else
            # Neumann continuity BC
            temp[pSolver.N_grid] =
                (pBilayer.ls * pBilayer.Dr * pBilayer.Nr / pBilayer.ln) *
                pSolver.neumann[1]' *
                uhat_theta[slice_layer(pSolver, 2)] -
                pSolver.neumann[2]' * uhat_theta[slice_layer(pSolver, 1)]
        end
        f[slice_layer(pSolver, layer)] = temp
    end
    nothing
end

@inline function f_theta_finitediff!(
    u_theta::AbstractVector{<:Number},
    delta::Array{Float64},
    ne::Int,
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
    f::Vector{<:Number},
    nonlinear::Vector{<:Number},
    temp::Vector{<:Number},
    cos_theta::Vector{<:Number},
    sin_theta::Vector{<:Number},
)::Nothing
    # energy term
    E =
        pSolver.complex_theta ? -2im * pSolver.energies[ne] :
        2 * pi * t * (2 * pSolver.energies[ne] + 1)
    # get theta_n/theta_s
    for layer = 1:2
        @views theta = u_theta[slice_layer(pSolver, layer)]
        l = layer == 1 ? pBilayer.ls : pBilayer.ln
        Dr = layer == 1 ? 1.0 : pBilayer.Dr
        for nx = 1:pSolver.N_grid
            nonlinear[nx] =
                2.0 * delta[nx, layer] * cos(theta[nx]) -
                sin(theta[nx]) * (E + (Dr * q^2) * cos(theta[nx]))
        end
        @views f[slice_layer(pSolver, layer)[2:end-1]] .=
            (-2.0 * theta[2:end-1] + theta[1:end-2] + theta[3:end]) .*
            ((pSolver.N_grid - 1.0) / l)^2.0 + (1.0 / Dr) .* nonlinear[2:end-1]
        # Neumann BC with vacuum (forward/backward difference, 1/N^2 accuracy)
        # https://en.wikipedia.org/wiki/Finite_difference_coefficient
        if layer == 1
            f[slice_layer(pSolver, 1)[1]] = -3 * theta[1] + 4 * theta[2] - theta[3]
        else
            f[slice_layer(pSolver, 2)[1]] = 3 * theta[end] - 4 * theta[end-1] + theta[end-2]
        end
    end
    # Neumann continuity BC (1/N^2 accuracy)
    f[slice_layer(pSolver, 2)[end]] =
        (pBilayer.ls * pBilayer.Dr * pBilayer.Nr / pBilayer.ln) * (
            -3 * u_theta[slice_layer(pSolver, 2)[1]] +
            4 * u_theta[slice_layer(pSolver, 2)[2]] - u_theta[slice_layer(pSolver, 2)[3]]
        ) - (
            3 * u_theta[slice_layer(pSolver, 1)[end]] -
            4 * u_theta[slice_layer(pSolver, 1)[end-1]] +
            u_theta[slice_layer(pSolver, 1)[end-2]]
        )
    # Dirichlet continuity BC (1/N^2 accuracy)
    f[slice_layer(pSolver, 1)[end]] =
        pBilayer.gamma *
        ((pSolver.N_grid - 1.0) / pBilayer.ln) *
        (
            -1.5 * u_theta[slice_layer(pSolver, 2)[1]] +
            2 * u_theta[slice_layer(pSolver, 2)[2]] -
            0.5 * u_theta[slice_layer(pSolver, 2)[3]]
        ) - sin(u_theta[slice_layer(pSolver, 1)[end]] - u_theta[slice_layer(pSolver, 2)[1]])
    nothing
end

function f_theta(
    uhat_theta::Vector{Float64},
    uhat_delta::Vector{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Vector{<:Number}
    # evaluates equations for updating theta, assuming a fixed delta
    f = similar(uhat_theta)
    f_ne = Vector{Float64}(undef, pSolver.N_grid * 2)
    theta = Vector{Float64}(undef, pSolver.N_grid)
    nonlinear = similar(theta)
    temp = similar(theta)
    cos_theta = similar(theta)
    sin_theta = similar(theta)
    delta_i = Vector{Float64}(undef, pSolver.N_grid)
    delta = Array{Float64}(undef, pSolver.N_grid, 2)
    if pSolver.use_spectral
        for layer = 1:(pBilayer.ss ? 2 : 1)
            delta_i = uhat_delta[slice_delta(pSolver, pBilayer, layer)]
            chebyshev_values!(delta_i, pSolver.x_dct_plan_delta)
            delta[:, layer] = delta_i
        end
        if !pBilayer.ss
            delta[:, 2] = zeros(pSolver.N_grid)
        end
    else
        for layer = 1:(pBilayer.ss ? 2 : 1)
            @views delta[:, layer] = uhat_delta[slice_delta(pSolver, pBilayer, layer)]
        end
    end
    for ne = 1:pSolver.N_energy
        @views (pSolver.use_spectral ? f_theta_ultraspherical! : f_theta_finitediff!)(
            uhat_theta[slice_theta_ne(ne, pSolver)],
            delta,
            ne,
            q,
            t,
            pSolver,
            pBilayer,
            f_ne,
            nonlinear,
            temp,
            cos_theta,
            sin_theta,
        )
        f[slice_theta_ne(ne, pSolver)] = f_ne
    end
    return f
end

function f_theta_complex(
    uhat_theta::Vector{ComplexF64},
    delta::Array{Float64},
    ne::Int,
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Vector{ComplexF64}
    # evaluates equations for updating theta at a single energy, assuming a fixed delta
    f = similar(uhat_theta)
    theta_i = Array{ComplexF64}(undef, pSolver.N_grid)
    nonlinear = similar(theta_i)
    temp = similar(theta_i)
    cos_theta = similar(theta_i)
    sin_theta = similar(theta_i)
    (pSolver.use_spectral ? f_theta_ultraspherical! : f_theta_finitediff!)(
        uhat_theta,
        delta,
        ne,
        q,
        t,
        pSolver,
        pBilayer,
        f,
        nonlinear,
        temp,
        cos_theta,
        sin_theta,
    )
    return f
end

function f_delta(
    uhat_delta::Vector{Float64},
    uhat_theta::Vector{Float64},
    t::Float64,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Vector{Float64}
    # evaluate self-consistency equation for updating delta, assuming a fixed theta
    f = similar(uhat_delta)
    N_layers = pBilayer.ss ? 2 : 1
    summand = Array{Float64}(undef, pSolver.N_grid, pSolver.N_energy, N_layers)
    total = Array{Float64}(undef, pSolver.N_grid, N_layers)
    xslice = Vector{Float64}(undef, pSolver.N_energy_quad)
    deriv_terms = Array{Float64}(undef, size(pSolver.e_deriv_Tn, 2))
    theta_i = Vector{Float64}(undef, pSolver.N_grid)
    delta_i = similar(theta_i)
    for ne = 1:pSolver.N_energy
        for i = 1:N_layers
            theta_i = uhat_theta[slice_theta_ne(ne, pSolver, i)]
            delta_i = uhat_delta[slice_delta(pSolver, pBilayer, i)]
            if (pSolver.use_spectral)
                chebyshev_values!(theta_i, pSolver.x_dct_plan_theta)
                chebyshev_values!(delta_i, pSolver.x_dct_plan_delta)
            end
            omega_n = t * pi * (2 * pSolver.energies[ne] + 1)
            for nx = 1:pSolver.N_grid
                summand[nx, ne, i] = sin(theta_i[nx]) - delta_i[nx] / omega_n
            end
        end
    end
    # compute sum
    if pSolver.use_energy_quadrature
        for i = 1:N_layers
            for nx = 1:pSolver.N_grid
                # manual sum terms
                total[nx, i] = sum(summand[nx, 1:pSolver.N_energy_unit, i])
                # derivative terms
                xslice = summand[nx, pSolver.N_energy_unit+1:end, i]
                chebyshev_roots_coeffs!(xslice, pSolver.e_dct_plan)
                deriv_terms = pSolver.e_deriv_Tn' * xslice
                total[nx, i] -= deriv_terms[1] + (pSolver.K_deriv > 1 ? deriv_terms[2] : 0)
                for k = 3:length(deriv_terms)
                    if abs(deriv_terms[k]) > abs(deriv_terms[k-2])
                        break
                    end
                    total[nx, i] -= deriv_terms[k]
                end
                # integral term
                xslice =
                    summand[nx, pSolver.N_energy_unit+1:end, i] .* pSolver.scale_ChebyInt
                chebyshev_roots_coeffs!(xslice, pSolver.e_dct_plan)
                total[nx, i] += pSolver.e_int_Tn' * xslice
            end
        end
    else
        total = sum(summand, dims = 2)[:, 1, :]
    end
    for i = 1:N_layers
        Tr = i == 1 ? 1.0 : pBilayer.Tr
        delta_i = uhat_delta[slice_delta(pSolver, pBilayer, i)]
        if (pSolver.use_spectral)
            chebyshev_values!(delta_i, pSolver.x_dct_plan_delta)
        end
        f[slice_delta(pSolver, pBilayer, i)] =
            log(t / Tr) .* delta_i - (2.0 * pi * t) .* total[:, i]
    end
    return f
end

function f_usadel(
    uhat::Vector{<:Number},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Vector{<:Number}
    # evaluate both theta and delta to simultaneously solve
    f = similar(uhat)
    f[slice_delta(pSolver, pBilayer)] = f_delta(
        uhat[slice_delta(pSolver, pBilayer)],
        uhat[slice_theta(pSolver, pBilayer)],
        t,
        pSolver,
        pBilayer,
    )
    f[slice_theta(pSolver, pBilayer)] = f_theta(
        uhat[slice_theta(pSolver, pBilayer)],
        uhat[slice_delta(pSolver, pBilayer)],
        q,
        t,
        pSolver,
        pBilayer,
    )
    return f
end
