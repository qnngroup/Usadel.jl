# functions for evaluating Theta PDE and Delta self-consistency equation
# Also conversion between theta, delta and the simulation unknown vector

# functions for indexing unknown variable
function size_u(p::BilayerParameters, pE::EnergyParameters)::Int
    return (p.ss ? 0 : -p.N_grid) + (2 * pE.N_energy + 2) * p.N_grid
end

function slice_delta(p::BilayerParameters)::UnitRange{Int64}
    return p.ss ? (1:2*p.N_grid) : (1:p.N_grid)
end

function slice_delta(p::BilayerParameters, layer::Int)::StepRange{Int64,Int64}
    if layer == 1
        return p.ss ? (1:2:2*p.N_grid) : (1:p.N_grid)
    else
        return 2:2:2*p.N_grid
    end
end

function slice_theta(p::BilayerParameters, pE::EnergyParameters)::UnitRange{Int64}
    return (p.ss ? 0 : -p.N_grid) .+ (2*p.N_grid+1:(2*pE.N_energy+2)*p.N_grid)
end

function slice_theta_ne(ne::Int64, p::BilayerParameters)::UnitRange{Int64}
    return (p.ss ? 0 : -p.N_grid) .+ ((2*ne)*p.N_grid+1:(2*ne+2)*p.N_grid)
end

function slice_theta_ne(ne::Int64, p::BilayerParameters, layer::Int)::StepRange{Int64,Int64}
    if layer == 1
        return (2*ne-2)*p.N_grid+1:2:2*ne*p.N_grid
    else
        return (2*ne-2)*p.N_grid+2:2:2*ne*p.N_grid
    end
end

function split_thetahat!(
    thetahat::Vector{<:Number},
    p::BilayerParameters,
    pE::EnergyParameters,
    use_spectral::Bool,
)::Tuple{AbstractArray{<:Number},AbstractArray{<:Number}}
    theta_bot = zeros(eltype(thetahat), p.N_grid, pE.N_energy)
    theta_top = zeros(eltype(thetahat), p.N_grid, pE.N_energy)
    theta = zeros(eltype(thetahat), p.N_grid)
    for ne = 1:pE.N_energy
        for i = 1:2
            theta = thetahat[slice_theta_ne(ne, p, i)]
            if (use_spectral)
                chebyshev_values!(theta, p.r2r_plan)
                reverse!(theta)
            end
            if i == 1
                theta_bot[:, ne] = theta
            else
                theta_top[:, ne] = theta
            end
        end
    end
    return theta_bot, theta_top
end

function split_uhat!(
    uhat::Vector{<:Number},
    p::BilayerParameters,
    pE::EnergyParameters,
    use_spectral::Bool,
)::Tuple{AbstractArray{<:Number},AbstractArray{<:Number},Vector{Float64},Vector{Float64}}
    delta_bot = uhat[slice_delta(p)[slice_delta(p, 1)]]
    if (use_spectral)
        chebyshev_values!(delta_bot, p.r2r_plan)
        reverse!(delta_bot)
    end
    delta_top = zeros(p.N_grid)
    if p.ss
        delta_top = uhat[slice_delta(p)[slice_delta(p, 2)]]
        if (use_spectral)
            chebyshev_values!(delta_top, p.r2r_plan)
            reverse!(delta_top)
        end
    end
    theta_bot, theta_top = split_thetahat!(uhat[slice_theta(p, pE)], p, pE, use_spectral)
    return theta_bot, theta_top, delta_bot, delta_top
end

# general definition for SN and SS' bilayers (delta_top is taken to be zero in SN bilayer)
function generate_uhat!(
    theta_bot::Vector{<:Number},
    theta_top::Vector{<:Number},
    delta_bot::Vector{Float64},
    delta_top::Vector{Float64},
    p::BilayerParameters,
    pE::EnergyParameters,
    use_spectral::Bool,
)::Vector{<:Number}
    size_uhat = (p.ss ? 0 : -p.N_grid) + (2 * pE.N_energy + 2) * p.N_grid
    uhat = zeros(eltype(theta_bot), size_uhat)
    if (use_spectral)
        reverse!(delta_bot)
        chebyshev_coeffs!(delta_bot, p.r2r_plan)
    end
    uhat[slice_delta(p)[slice_delta(p, 1)]] = delta_bot
    if p.ss
        if (use_spectral)
            reverse!(delta_top)
            chebyshev_coeffs!(delta_top, p.r2r_plan)
        end
        uhat[slice_delta(p)[slice_delta(p, 2)]] = delta_top
    end
    for ne = 1:pE.N_energy
        theta_bot_slice = theta_bot[(ne-1)*p.N_grid+1:ne*p.N_grid]
        theta_top_slice = theta_top[(ne-1)*p.N_grid+1:ne*p.N_grid]
        if (use_spectral)
            reverse!(theta_bot_slice)
            reverse!(theta_top_slice)
            chebyshev_coeffs!(theta_bot_slice, p.r2r_plan)
            chebyshev_coeffs!(theta_top_slice, p.r2r_plan)
        end
        uhat[slice_theta(p, pE)[slice_theta_ne(ne, p, 1)]] = theta_bot_slice
        uhat[slice_theta(p, pE)[slice_theta_ne(ne, p, 2)]] = theta_top_slice
    end
    return uhat
end

# overload definition for SN bilayer
function generate_uhat!(
    theta_bot::Vector{<:Number},
    theta_top::Vector{<:Number},
    delta_bot::Vector{Float64},
    p::BilayerParameters,
    pE::EnergyParameters,
    use_spectral::Bool,
)::Vector{<:Number}
    return generate_uhat!(
        theta_bot,
        theta_top,
        delta_bot,
        zeros(p.N_grid),
        p,
        pE,
        use_spectral,
    )
end

function f_theta(
    uhat_theta::Vector{<:Number},
    uhat_delta::Vector{<:Number},
    q::Float64,
    t::Float64,
    p::BilayerParameters,
    use_spectral::Bool,
    pE::EnergyParameters,
)::Vector{<:Number}
    # evaluates equations for updating theta, assuming a fixed delta
    f = similar(uhat_theta)
    theta = zeros(eltype(uhat_theta), p.N_grid)
    nonlinear = zeros(eltype(uhat_theta), p.N_grid)
    cos_theta = zeros(eltype(uhat_theta), p.N_grid)
    sin_theta = zeros(eltype(uhat_theta), p.N_grid)
    delta_i = zeros(eltype(uhat_theta), p.N_grid)
    if use_spectral
        delta = zeros(p.N_grid, 2)
        for i = 1:(p.ss ? 2 : 1)
            delta_i = uhat_delta[slice_delta(p, i)]
            chebyshev_values!(delta_i, p.r2r_plan)
            delta[:, i] = delta_i
        end
        for ne = 1:pE.N_energy
            # energy term
            E =
                pE.continuous_energy ? -1im * pE.energies[ne] :
                2 * pi * t * (2 * pE.matsubara_freqs[ne] + 1)
            # get theta_n/theta_s
            for i = 1:2
                theta = uhat_theta[slice_theta_ne(ne, p, i)]
                chebyshev_values!(theta, p.r2r_plan)
                cos_theta = cos.(theta)
                sin_theta = sin.(theta)
                l = i == 1 ? p.ls : p.ln
                Dr = i == 1 ? 1.0 : p.Dr
                @views nonlinear = @. 2.0 * delta[:, i] * cos_theta -
                   sin_theta * ((E + (Dr * q^2.0) * cos_theta))
                chebyshev_coeffs!(nonlinear, p.r2r_plan)
                @views f[slice_theta_ne(ne, p, i)] =
                    p.D2 * uhat_theta[slice_theta_ne(ne, p, i)] +
                    ((l / 2.0)^2.0 / Dr) .* p.S1S0 * nonlinear
                # Neumann BC with vacuum
                @views f[slice_theta_ne(ne, p, i)[end-1]] =
                    sum(p.neumann[i, :] .* uhat_theta[slice_theta_ne(ne, p, i)])
            end
            # Dirichlet continuity BC
            @views f[slice_theta_ne(ne, p, 1)[end]] = sum(
                p.dirichlet[1, :] .* uhat_theta[slice_theta_ne(ne, p, 2)] .-
                p.dirichlet[2, :] .* uhat_theta[slice_theta_ne(ne, p, 1)],
            )
            # Neumann continuity BC
            @views f[slice_theta_ne(ne, p, 2)[end]] = sum(
                (p.ls * p.Dr / p.ln) .*
                (p.neumann[1, :] .* uhat_theta[slice_theta_ne(ne, p, 2)]) .-
                p.neumann[2, :] .* uhat_theta[slice_theta_ne(ne, p, 1)],
            )
        end
    else
        u_theta = uhat_theta
        delta = zeros(p.N_grid, 2)
        for i = 1:(p.ss ? 2 : 1)
            @views delta[:, i] = uhat_delta[slice_delta(p, i)]
        end
        for ne = 1:pE.N_energy
            # energy term
            E =
                pE.continuous_energy ? -1im * pE.energies[ne] :
                2 * pi * t * (2 * pE.matsubara_freqs[ne] + 1)
            # get theta_n/theta_s
            for i = 1:2
                @views theta = u_theta[slice_theta_ne(ne, p, i)]
                cos_theta = cos.(theta)
                sin_theta = sin.(theta)
                l = i == 1 ? p.ls : p.ln
                Dr = i == 1 ? 1.0 : p.Dr
                @views nonlinear = @. 2.0 * delta[:, i] * cos_theta -
                   sin_theta * ((E + (Dr * q^2.0) * cos_theta))
                @views f[slice_theta_ne(ne, p, i)[2:end-1]] =
                    (-2.0 * theta[2:end-1] + theta[1:end-2] + theta[3:end]) .*
                    ((p.N_grid - 1.0) / l)^2.0 + (1.0 / Dr) .* nonlinear[2:end-1]
                # Neumann BC with vacuum (forward/backward difference, 1/N^2 accuracy)
                # https://en.wikipedia.org/wiki/Finite_difference_coefficient
                if i == 1
                    f[slice_theta_ne(ne, p, 1)[1]] = -3 * theta[1] + 4 * theta[2] - theta[3]
                else
                    f[slice_theta_ne(ne, p, 2)[1]] =
                        3 * theta[end] - 4 * theta[end-1] + theta[end-2]
                end
            end
            # Dirichlet continuity BC
            f[slice_theta_ne(ne, p, 1)[end]] =
                uhat_theta[slice_theta_ne(ne, p, 1)[end]] -
                uhat_theta[slice_theta_ne(ne, p, 2)[1]]
            # Neumann continuity BC (central difference)
            f[slice_theta_ne(ne, p, 2)[end]] =
                (p.ls * p.Dr / p.ln) * (
                    -3 * uhat_theta[slice_theta_ne(ne, p, 2)[1]] +
                    4 * uhat_theta[slice_theta_ne(ne, p, 2)[2]] -
                    uhat_theta[slice_theta_ne(ne, p, 2)[3]]
                ) - (
                    3 * uhat_theta[slice_theta_ne(ne, p, 1)[end]] -
                    4 * uhat_theta[slice_theta_ne(ne, p, 1)[end-1]] +
                    uhat_theta[slice_theta_ne(ne, p, 1)[end-2]]
                )
        end
    end
    return f
end

function f_delta(
    uhat_delta::Vector{<:Number},
    uhat_theta::Vector{<:Number},
    t::Float64,
    p::BilayerParameters,
    use_spectral::Bool,
    pE::EnergyParameters,
)::Vector{<:Number}
    # evaluate self-consistency equation for updating delta, assuming a fixed theta
    f = similar(uhat_delta)
    sum_sin_theta = zeros(size(uhat_delta))
    sin_theta = similar(sum_sin_theta)
    sin_theta_i = zeros(p.N_grid)
    sum_sin_theta_i = zeros(p.N_grid)
    for ne = 1:pE.N_energy
        for i = 1:(p.ss ? 2 : 1)
            sin_theta_i = uhat_theta[slice_theta_ne(ne, p, i)]
            if (use_spectral)
                chebyshev_values!(sin_theta_i, p.r2r_plan)
            end
            sin_theta[slice_delta(p, i)] = sin.(sin_theta_i)
        end
        # 1/n interpolation
        nm = pE.matsubara_freqs[ne] + 1
        dH = pE.harmonic_numbers[1, ne+1] - pE.harmonic_numbers[1, ne]
        sum_sin_theta += sin_theta .* (nm * dH)
    end
    for i = 1:(p.ss ? 2 : 1)
        Tr = i == 1 ? 1.0 : p.Tr
        sum_sin_theta_i = sum_sin_theta[slice_delta(p, i)]
        if (use_spectral)
            chebyshev_coeffs!(sum_sin_theta_i, p.r2r_plan)
        end
        f[slice_delta(p, i)] =
            (log(t / Tr) + 2.0 * pE.delta_harmonic_sum) .* uhat_delta[slice_delta(p, i)] -
            (2.0 * pi * t) .* sum_sin_theta_i
    end
    return f
end

function f_usadel(
    uhat::Vector{<:Number},
    q::Float64,
    t::Float64,
    p::BilayerParameters,
    use_spectral::Bool,
    pE::EnergyParameters,
)::Vector{<:Number}
    # evaluate both theta and delta to simultaneously solve
    f = similar(uhat)
    f[slice_delta(p)] =
        f_delta(uhat[slice_delta(p)], uhat[slice_theta(p, pE)], t, p, use_spectral, pE)
    f[slice_theta(p, pE)] =
        f_theta(uhat[slice_theta(p, pE)], uhat[slice_delta(p)], q, t, p, use_spectral, pE)
    return f
end
