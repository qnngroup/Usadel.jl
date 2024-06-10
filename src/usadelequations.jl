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

function split_thetahat(
    thetahat::Vector{<:Number},
    p::BilayerParameters,
    pE::EnergyParameters,
    use_spectral::Bool,
)::Tuple{AbstractArray{<:Number},AbstractArray{<:Number}}
    theta_bot = zeros(eltype(thetahat), p.N_grid, pE.N_energy)
    theta_top = zeros(eltype(thetahat), p.N_grid, pE.N_energy)
    for ne = 1:pE.N_energy
        theta_bot[:, ne] =
            use_spectral ?
            reverse(chebyshev_values(thetahat[slice_theta_ne(ne, p, 1)], p.r2r_plan)) :
            thetahat[slice_theta_ne(ne, p, 1)]
        theta_top[:, ne] =
            use_spectral ?
            reverse(chebyshev_values(thetahat[slice_theta_ne(ne, p, 2)], p.r2r_plan)) :
            thetahat[slice_theta_ne(ne, p, 2)]
    end
    return theta_bot, theta_top
end

function split_uhat(
    uhat::Vector{<:Number},
    p::BilayerParameters,
    pE::EnergyParameters,
    use_spectral::Bool,
)::Tuple{AbstractArray{<:Number},AbstractArray{<:Number},Vector{Float64},Vector{Float64}}
    delta_bot =
        use_spectral ?
        reverse(chebyshev_values(uhat[slice_delta(p)[slice_delta(p, 1)]], p.r2r_plan)) :
        uhat[slice_delta(p)[slice_delta(p, 1)]]
    delta_top = zeros(p.N_grid)
    if p.ss
        delta_top =
            use_spectral ?
            reverse(chebyshev_values(uhat[slice_delta(p)[slice_delta(p, 2)]], p.r2r_plan)) :
            uhat[slice_delta(p)[slice_delta(p, 2)]]
    end
    theta_bot, theta_top = split_thetahat(uhat[slice_theta(p, pE)], p, pE, use_spectral)
    return theta_bot, theta_top, delta_bot, delta_top
end

# general definition for SN and SS' bilayers (delta_top is taken to be zero in SN bilayer)
function generate_uhat(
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
    uhat[slice_delta(p)[slice_delta(p, 1)]] =
        use_spectral ? chebyshev_coeffs(reverse(delta_bot), p.r2r_plan) : delta_bot
    if p.ss
        uhat[slice_delta(p)[slice_delta(p, 2)]] =
            use_spectral ? chebyshev_coeffs(reverse(delta_top), p.r2r_plan) : delta_bot
    end
    for ne = 1:pE.N_energy
        theta_bot_slice = theta_bot[(ne-1)*p.N_grid+1:ne*p.N_grid]
        theta_top_slice = theta_top[(ne-1)*p.N_grid+1:ne*p.N_grid]
        theta_bot_ne =
            use_spectral ? chebyshev_coeffs(reverse(theta_bot_slice), p.r2r_plan) :
            theta_bot_slice
        theta_top_ne =
            use_spectral ? chebyshev_coeffs(reverse(theta_top_slice), p.r2r_plan) :
            theta_top_slice
        uhat[slice_theta(p, pE)[slice_theta_ne(ne, p, 1)]] = theta_bot_ne
        uhat[slice_theta(p, pE)[slice_theta_ne(ne, p, 2)]] = theta_top_ne
    end
    return uhat
end

# overload definition for SN bilayer
function generate_uhat(
    theta_bot::Vector{<:Number},
    theta_top::Vector{<:Number},
    delta_bot::Vector{Float64},
    p::BilayerParameters,
    pE::EnergyParameters,
    use_spectral::Bool,
)::Vector{<:Number}
    return generate_uhat(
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
    if use_spectral
        delta = zeros(p.N_grid, 2)
        delta[:, 1] = chebyshev_values(uhat_delta[slice_delta(p, 1)], p.r2r_plan)
        if p.ss
            delta[:, 2] = chebyshev_values(uhat_delta[slice_delta(p, 2)], p.r2r_plan)
        end
        for ne = 1:pE.N_energy
            # energy term
            E =
                pE.continuous_energy ? -1im * pE.energies[ne] :
                2 * pi * t * (2 * pE.matsubara_freqs[ne] + 1)
            # get theta_n/theta_s
            for i = 1:2
                theta = chebyshev_values(uhat_theta[slice_theta_ne(ne, p, i)], p.r2r_plan)
                cos_theta = cos.(theta)
                sin_theta = sin.(theta)
                l = i == 1 ? p.ls : p.ln
                Dr = i == 1 ? 1.0 : p.Dr
                @views nonlinear = @. 2.0 * delta[:, i] * cos_theta -
                   sin_theta * ((E + (Dr * q^2.0) * cos_theta))
                @views f[slice_theta_ne(ne, p, i)] =
                    p.D2 * uhat_theta[slice_theta_ne(ne, p, i)] +
                    ((l / 2.0)^2.0 / Dr) .* p.S1S0 * chebyshev_coeffs(nonlinear, p.r2r_plan)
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
        @views delta[:, 1] = uhat_delta[slice_delta(p, 1)]
        if p.ss
            @views delta[:, 2] = uhat_delta[slice_delta(p, 2)]
        end
        for ne = 1:pE.N_energy
            # energy term
            E =
                pE.continuous_energy ? -1im * pE.energies[ne] :
                2 * pi * t * (2 * pE.matsubara_freqs[ne] + 1)
            # get theta_n/theta_s
            for i = 1:2
                @views theta = u_theta[slice_theta_ne(ne, p, i)]
                l = i == 1 ? p.ls : p.ln
                Dr = i == 1 ? 1.0 : p.Dr
                f[slice_theta_ne(ne, p, i)] =
                    (-2 * theta[2:end-1] + theta[1:end-2] + theta[3:end]) .*
                    (p.N_grid / l)^2 +
                    (1 / Dr) .* (
                        (2) .* delta[:, i] .* cos.(theta) -
                        sin.(theta) .* ((E .+ (Dr * q^2) .* cos.(theta)))
                    )
            end
            # Neumann BC with vacuum
            f[slice_theta_ne(ne, p, 1)[1]] = p.N_grid * (theta[1] - theta[2])
            f[slice_theta_ne(ne, p, 2)[1]] = p.N_grid * (theta[end] - theta[end-1])
            # Dirichlet continuity BC
            f[slice_theta_ne(ne, p, 1)[end]] =
                uhat_theta[slice_theta_ne(ne, p, 1)[end]] -
                uhat_theta[slice_theta_ne(ne, p, 2)[1]]
            # Neumann continuity BC
            f[slice_theta_ne(ne, p, 2)[end]] =
                p.N_grid * (
                    (p.ls * p.Dr / p.ln) * (
                        uhat_theta[slice_theta_ne(ne, p, 2)[2]] -
                        uhat_theta[slice_theta_ne(ne, p, 2)[1]]
                    ) - (
                        uhat_theta[slice_theta_ne(ne, p, 1)[end]] -
                        uhat_theta[slice_theta_ne(ne, p, 1)[end-1]]
                    )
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
    for ne = 1:pE.N_energy
        for i = 1:(p.ss ? 2 : 1)
            slice = slice_theta_ne(ne, p, i)
            sin_theta[slice_delta(p, i)] =
                sin.(
                    use_spectral ? chebyshev_values(uhat_theta[slice], p.r2r_plan) :
                    uhat_theta[slice]
                )
        end
        # 1/n interpolation
        nm = pE.matsubara_freqs[ne] + 1
        dH = pE.harmonic_numbers[1, ne+1] - pE.harmonic_numbers[1, ne]
        sum_sin_theta += sin_theta .* (nm * dH)
    end
    for i = 1:(p.ss ? 2 : 1)
        Tr = i == 1 ? 1 : p.Tr
        f[slice_delta(p, i)] =
            (log(t / Tr) + 2 * pE.delta_harmonic_sum) .* uhat_delta[slice_delta(p, i)] -
            (2 * pi * t) .* (
                use_spectral ?
                chebyshev_coeffs(sum_sin_theta[slice_delta(p, i)], p.r2r_plan) :
                sum_sin_theta[slice_delta(p, i)]
            )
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
