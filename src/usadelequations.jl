# functions for evaluating Theta PDE and Delta self-consistency equation
# Also conversion between theta, delta and the simulation unknown vector

# functions for indexing unknown variable
function size_u(p::BilayerParameters, pE::EnergyParameters)::Int
    return (p.ss ? 0 : -p.N_grid) + (2*pE.N_energy+2)*p.N_grid
end

function slice_delta(p::BilayerParameters)::UnitRange{Int64}
    return p.ss ? (1:2*p.N_grid) : (1:p.N_grid)
end

function slice_delta_bot(p::BilayerParameters)::StepRange{Int64, Int64}
    return p.ss ? (1:2:2*p.N_grid) : (1:p.N_grid)
end

function slice_delta_top(p::BilayerParameters)::StepRange{Int64, Int64}
    return 2:2:2*p.N_grid
end

function slice_theta(p::BilayerParameters, pE::EnergyParameters)::UnitRange{Int64}
    return (p.ss ? 0 : -p.N_grid) .+ (2*p.N_grid+1:(2*pE.N_energy+2)*p.N_grid)
end

function slice_theta_ne(ne::Int64, p::BilayerParameters)::UnitRange{Int64}
    return (p.ss ? 0 : -p.N_grid) .+ ((2*ne)*p.N_grid+1:(2*ne+2)*p.N_grid)
end

function slice_theta_bot_ne(ne::Int64, p::BilayerParameters)::StepRange{Int64, Int64}
    return (2*ne-2)*p.N_grid+1:2:2*ne*p.N_grid
end

function slice_theta_top_ne(ne::Int64, p::BilayerParameters)::StepRange{Int64, Int64}
    return (2*ne-2)*p.N_grid+2:2:2*ne*p.N_grid
end

function split_thetahat(
        thetahat::Vector{<:Number},
        p::BilayerParameters,
        pE::EnergyParameters)::Tuple{AbstractArray{<:Number}, AbstractArray{<:Number}}
    theta_bot = zeros(eltype(thetahat), p.N_grid, pE.N_energy)
    theta_top = zeros(eltype(thetahat), p.N_grid, pE.N_energy)
    for ne = 1:pE.N_energy
        theta_bot[:,ne] = chebyshev_values(thetahat[slice_theta_bot_ne(ne, p)], p.r2r_plan)
        theta_top[:,ne] = chebyshev_values(thetahat[slice_theta_top_ne(ne, p)], p.r2r_plan)
    end
    return theta_bot, theta_top
end

function split_uhat(
        uhat::Vector{<:Number},
        p::BilayerParameters,
        pE::EnergyParameters)::Tuple{AbstractArray{<:Number}, AbstractArray{<:Number},
                                     Vector{Float64}, Vector{Float64}}
    delta_bot = chebyshev_values(uhat[slice_delta(p)[slice_delta_bot(p)]], p.r2r_plan)
    delta_top = zeros(p.N_grid)
    if p.ss
        delta_top = chebyshev_values(uhat[slice_delta(p)[slice_delta_top(p)]], p.r2r_plan)
    end
    theta_bot, theta_top = split_thetahat(uhat[slice_theta(p, pE)], p, pE)
    return theta_bot, theta_top, delta_bot, delta_top
end

# general definition for SN and SS' bilayers (delta_top is taken to be zero in SN bilayer)
function generate_uhat(
        theta_bot::Vector{<:Number},
        theta_top::Vector{<:Number},
        delta_bot::Vector{Float64},
        delta_top::Vector{Float64},
        p::BilayerParameters,
        pE::EnergyParameters)::Vector{<:Number}
    size_uhat = (p.ss ? 0 : -p.N_grid) + (2*pE.N_energy+2)*p.N_grid
    uhat = zeros(eltype(theta_bot), size_uhat)
    uhat[slice_delta(p)[slice_delta_bot(p)]] = chebyshev_coeffs(delta_bot, p.r2r_plan)
    if p.ss
        uhat[slice_delta(p)[slice_delta_top(p)]] = chebyshev_coeffs(delta_top, p.r2r_plan)
    end
    for ne = 1:pE.N_energy
        theta_bot_ne = chebyshev_coeffs(theta_bot[(ne-1)*p.N_grid+1:ne*p.N_grid], p.r2r_plan)
        theta_top_ne = chebyshev_coeffs(theta_top[(ne-1)*p.N_grid+1:ne*p.N_grid], p.r2r_plan)
        uhat[slice_theta(p, pE)[slice_theta_bot_ne(ne, p)]] = theta_bot_ne
        uhat[slice_theta(p, pE)[slice_theta_top_ne(ne, p)]] = theta_top_ne
    end
    return uhat
end

# overload definition for SN bilayer
function generate_uhat(
        theta_bot::Vector{<:Number},
        theta_top::Vector{<:Number},
        delta_bot::Vector{Float64},
        p::BilayerParameters,
        pE::EnergyParameters)::Vector{<:Number}
    return generate_uhat(theta_bot, theta_top, delta_bot, zeros(p.N_grid), p, pE)
end

function f_theta(
        uhat_theta::Vector{<:Number},
        uhat_delta::Vector{<:Number},
        q::Float64,
        t::Float64,
        p::BilayerParameters,
        use_spectral::Bool,
        pEnergy::EnergyParameters)::Vector{<:Number}
    # evaluates equations for updating theta, assuming a fixed delta
    f = similar(uhat_theta)
    if use_spectral
        delta = chebyshev_values(uhat_delta, p.r2r_plan)
        for ne = 1:pEnergy.N_energy
            # energy term
            E = pEnergy.continuous_energy ? -1im*ne*10/pEnergy.N_energy : 2*pi*t*(2*pEnergy.matsubara_freqs[ne]+1)
            # get theta_n/theta_s
            es_slice = slice_theta_bot_ne(ne, p)
            en_slice = slice_theta_top_ne(ne, p)
            theta_s = chebyshev_values(uhat_theta[es_slice], p.r2r_plan)
            theta_n = chebyshev_values(uhat_theta[en_slice], p.r2r_plan)
            # Usadel equation for theta_s with spectral spatial derivative
            usadel_s = p.D2*uhat_theta[es_slice] + (p.ls/2)^2 .* p.S1S0*chebyshev_coeffs((2).*delta.*cos.(theta_s) - sin.(theta_s).*((E .+ (q^2).*cos.(theta_s))), p.r2r_plan)
            f[es_slice[3:end]] = usadel_s[1:end-2]
            # Usadel equation for theta_n with spectral spatial derivative
            usadel_n = p.D2*uhat_theta[en_slice] - ((p.ln/2)^2/p.Dr) .* p.S1S0*chebyshev_coeffs(sin.(theta_n).*((E .+ (p.Dr*q^2).*cos.(theta_n))), p.r2r_plan)
            f[en_slice[3:end]] = usadel_n[1:end-2]
            # Boundary conditions
            # dxtheta_s(-1) = 0
            f[es_slice[1]] = (1/p.N_grid^2)*sum(p.neumann[1,:].*uhat_theta[es_slice])
            # boundary dxtheta_n(1) = 0
            f[es_slice[2]] = (1/p.N_grid^2)*sum(p.neumann[2,:].*uhat_theta[en_slice])
            # boundary p.DN*dxtheta_n(-1) - p.DS*dxtheta_s(1) = 0
            f[en_slice[1]] = (1/p.N_grid^2)*sum((p.ls*p.Dr/p.ln).*(p.neumann[1,:].*uhat_theta[en_slice]) .- p.neumann[2,:].*uhat_theta[es_slice])
            # boundary theta_n(-1) - theta_s(1) = 0
            #f[en_slice[2]] = (1/p.N_grid^2)*(5.0*sum(p.neumann[1,:].*uhat_theta[en_slice]) - sin(sum(p.dirichlet[1,:].*uhat_theta[en_slice] - p.dirichlet[2,:].*uhat_theta[es_slice])))
            f[en_slice[2]] = (1/p.N_grid^2)*sum(p.dirichlet[1,:].*uhat_theta[en_slice] .- p.dirichlet[2,:].*uhat_theta[es_slice])
        end
    else
        u_theta = uhat_theta
        u_delta = uhat_delta
        for ne = 1:pEnergy.N_energy
            # energy term
            E = pEnergy.continuous_energy ? -1im*ne*10/pEnergy.N_energy : 2*pi*t*(2*pEnergy.matsubara_freqs[ne]+1)
            # get theta_n/theta_s
            es_slice = slice_theta_bot_ne(ne, p)
            en_slice = slice_theta_top_ne(ne, p)
            theta_s = u_theta[es_slice]
            theta_n = u_theta[en_slice]
            # Usadel equation for theta_s with finite difference spatial derivative
            usadel_s = (-2*theta_s[2:end-1] + theta_s[1:end-2] + theta_s[3:end]).*(p.N_grid/p.ls)^2 + ((2).*u_delta.*cos.(theta_s) - sin.(theta_s).*((E .+ (q^2).*cos.(theta_s))))[2:end-1]
            f[es_slice[3:end]] = usadel_s
            # Usadel equation for theta_n with finite difference spatial derivative
            usadel_n = (-2*theta_n[2:end-1] + theta_n[1:end-2] + theta_n[3:end]).*(p.N_grid/p.ln)^2 - (1/p.Dr).*(sin.(theta_n).*((E .+ (p.Dr*q^2).*cos.(theta_n))))[2:end-1]
            f[en_slice[3:end]] = usadel_n
            # Boundary conditions
            # dxtheta_s(-1) = 0
            f[es_slice[1]] = p.N_grid*(theta_s[1] - theta_s[2])
            # dxtheta_n(1) = 0
            f[es_slice[2]] = p.N_grid*(theta_n[end] - theta_n[end-1])
            # p.DN*dxtheta_n(-1) - p.DS*dxtheta_s(1) = 0
            f[en_slice[1]] = p.N_grid*((p.Dr*p.ls/p.ln)*(theta_n[2]-theta_n[1]) - (theta_s[end]-theta_s[end-1]))
            # theta_n(-1) - theta_s(1) = 0
            f[en_slice[2]] = theta_s[end] - theta_n[1]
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
        pEnergy::EnergyParameters)::Vector{<:Number}
    # evaluate self-consistency equation for updating delta, assuming a fixed theta
    f = similar(uhat_delta)
    sum_sin_theta = zeros(p.N_grid)
    sin_theta = similar(sum_sin_theta)
    for ne = 1:pEnergy.N_energy
        es_slice = slice_theta_bot_ne(ne, p)
        sin_theta = sin.(
                use_spectral ?
                chebyshev_values(uhat_theta[es_slice], p.r2r_plan) : 
                uhat_theta[es_slice]
        )
        # 1/n interpolation
        nm = pEnergy.matsubara_freqs[ne] + 1
        dH = pEnergy.harmonic_numbers[1,ne+1] - pEnergy.harmonic_numbers[1,ne]
        sum_sin_theta += sin_theta.*(nm*dH)
    end
    f = (log(t) + 2*pEnergy.delta_harmonic_sum).*uhat_delta -
            (2*pi*t).*(use_spectral ? chebyshev_coeffs(sum_sin_theta, p.r2r_plan) : sum_sin_theta)
    return f
end

function f_usadel(
        uhat::Vector{<:Number},
        q::Float64,
        t::Float64,
        p::BilayerParameters,
        use_spectral::Bool,
        pEnergy::EnergyParameters)::Vector{<:Number}
    # evaluate both theta and delta to simultaneously solve
    f = similar(uhat)
    f[slice_delta(p)] = f_delta(uhat[slice_delta(p)], uhat[slice_theta(p, pEnergy)], t, p, use_spectral, pEnergy)
    f[slice_theta(p, pEnergy)] = f_theta(uhat[slice_theta(p, pEnergy)], uhat[slice_delta(p)], q, t, p, use_spectral, pEnergy)
    return f
end
