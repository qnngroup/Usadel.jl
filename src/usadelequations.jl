# functions for evaluating Theta PDE and Delta self-consistency equation
# Also conversion between theta, delta and the simulation unknown vector

function split_thetahat(thetahat::Vector{<:Number}, p::BilayerParameters)::Tuple{AbstractArray{<:Number}, AbstractArray{<:Number}}
    theta_s = zeros(eltype(thetahat), p.N_grid, p.N_energy)
    theta_n = zeros(eltype(thetahat), p.N_grid, p.N_energy)
    for ne = 1:p.N_energy
        es_slice = (2*ne-2)*p.N_grid+1:2:2*ne*p.N_grid
        en_slice = (2*ne-2)*p.N_grid+2:2:2*ne*p.N_grid
        theta_s[:,ne] = chebyshev_values(thetahat[es_slice], p.r2r_plan)
        theta_n[:,ne] = chebyshev_values(thetahat[en_slice], p.r2r_plan)
    end
    return theta_s, theta_n
end

function split_uhat(uhat::Vector{<:Number}, p::BilayerParameters)::Tuple{AbstractArray{<:Number}, AbstractArray{<:Number}, Vector{<:Number}}
    delta = chebyshev_values(uhat[1:p.N_grid], p.r2r_plan)
    theta_s, theta_n = split_thetahat(uhat[p.N_grid+1:end], p)
    return theta_s, theta_n, delta
end;

function generate_uhat(theta_s::Vector{<:Number}, theta_n::Vector{<:Number}, delta::Vector{<:Number}, p::BilayerParameters)::Vector{<:Number}
    uhat = zeros(eltype(theta_s), (2*p.N_energy+1)*p.N_grid)
    uhat[1:p.N_grid] = chebyshev_coeffs(delta, p.r2r_plan)
    for ne = 1:p.N_energy
        es_slice = (2*ne-1)*p.N_grid+1:2:(2*ne+1)*p.N_grid
        en_slice = (2*ne-1)*p.N_grid+2:2:(2*ne+1)*p.N_grid
        uhat[es_slice] = chebyshev_coeffs(theta_s[(ne-1)*p.N_grid+1:ne*p.N_grid], p.r2r_plan)
        uhat[en_slice] = chebyshev_coeffs(theta_n[(ne-1)*p.N_grid+1:ne*p.N_grid], p.r2r_plan)
    end
    return uhat
end;

function f_theta(
        uhat_theta::Vector{<:Number},
        uhat_delta::Vector{<:Number},
        q::Float64,
        t::Float64,
        p::BilayerParameters,
        use_spectral::Bool,
        continuous_energy::Bool)::Vector{<:Number}
    # evaluates equations for updating theta, assuming a fixed delta
    f = similar(uhat_theta)
    if use_spectral
        delta = chebyshev_values(uhat_delta, p.r2r_plan)
        for ne = 1:p.N_energy
            # energy term
            # p.continuous_energy ? -1im*ne*10/p.N_energy : 2*pi*t*(2*ne-1)
            E = continuous_energy ? -1im*ne*10/p.N_energy : 2*pi*t*(2*p.matsubara_freqs[ne]+1)
            # get theta_n/theta_s
            es_slice = (2*ne-2)*p.N_grid+1:2:2*ne*p.N_grid
            en_slice = (2*ne-2)*p.N_grid+2:2:2*ne*p.N_grid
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
        for ne = 1:p.N_energy
            # energy term
            E = continuous_energy ? -1im*ne*10/p.N_energy : 2*pi*t*(2*p.matsubara_freqs[ne]+1)
            # get theta_n/theta_s
            es_slice = (2*ne-2)*p.N_grid+1:2:2*ne*p.N_grid
            en_slice = (2*ne-2)*p.N_grid+2:2:2*ne*p.N_grid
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
        use_spectral::Bool)::Vector{<:Number}
    # evaluate self-consistency equation for updating delta, assuming a fixed theta
    f = similar(uhat_delta)
    sum_sin_theta = zeros(p.N_grid)
    sin_theta_prev = sin.(
            use_spectral ?
            chebyshev_values(uhat_theta[1:2:2*p.N_grid], p.r2r_plan) :
            uhat_theta[1:2:2*p.N_grid]
    )
    for ne = 1:p.N_energy-1
        es_slice = 2*ne*p.N_grid+1:2:(2*ne+2)*p.N_grid
        sin_theta = sin.(
                use_spectral ?
                chebyshev_values(uhat_theta[es_slice], p.r2r_plan) : 
                uhat_theta[es_slice]
        )
        # linear interpolation part
        dn = p.matsubara_freqs[ne+1] - p.matsubara_freqs[ne]
        ds = sin_theta - sin_theta_prev
        sum_sin_theta += dn*sin_theta_prev + (dn - 1)/2*ds
        sin_theta_prev = sin_theta[:]
    end
    sum_sin_theta += sin_theta_prev
    f = (log(t) + 2*p.delta_harmonic_sum).*uhat_delta -
            (2*pi*t).*(use_spectral ? chebyshev_coeffs(sum_sin_theta, p.r2r_plan) : sum_sin_theta)
    return f
end

function f_usadel(
        uhat::Vector{<:Number},
        q::Float64,
        t::Float64,
        p::BilayerParameters,
        use_spectral::Bool,
        continuous_energy::Bool)::Vector{<:Number}
    # evaluate both theta and delta to simultaneously solve
    f = similar(uhat)
    f[1:p.N_grid] = f_delta(uhat[1:p.N_grid], uhat[p.N_grid+1:end], t, p, use_spectral)
    f[p.N_grid+1:end] = f_theta(uhat[p.N_grid+1:end], uhat[1:p.N_grid], q, t, p, use_spectral, continuous_energy)
    return f
end;
