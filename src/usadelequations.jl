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

function split_uhat(uhat::Vector{<:Number}, p::BilayerParameters)::Tuple{AbstractArray{<:Number}, AbstractArray{<:Number}, Vector{<:Number}, Vector{<:Number}}
    if p.N_layer.Tc > 0.0
        delta1 = chebyshev_values(uhat[1:2:2*p.N_grid], p.r2r_plan) 
        delta2 = chebyshev_values(uhat[2:2:2*p.N_grid], p.r2r_plan) 
        theta_s, theta_n = split_thetahat(uhat[p.N_grid*2+1:end], p)
    else
        delta1 = chebyshev_values(uhat[1:p.N_grid], p.r2r_plan) 
        delta2 = chebyshev_values(uhat[1:p.N_grid], p.r2r_plan) 
        theta_s, theta_n = split_thetahat(uhat[p.N_grid+1:end], p)
    end
    return theta_s, theta_n, delta1, delta2
end;

function generate_uhat(theta_top::Vector{<:Number}, theta_bot::Vector{<:Number}, delta1::Vector{<:Number}, delta2::Vector{<:Number}, p::BilayerParameters)::Vector{<:Number}
    if p.N_layer.Tc > 0.0
        uhat = zeros(eltype(theta_top), (2*p.N_energy+2)*p.N_grid)
        uhat[1:2:2*p.N_grid] = chebyshev_coeffs(delta1, p.r2r_plan)
        uhat[2:2:2*p.N_grid] = chebyshev_coeffs(delta2, p.r2r_plan)
        for ne = 1:p.N_energy
            es_slice = (2*ne)*p.N_grid+1:2:(2*ne+2)*p.N_grid
            en_slice = (2*ne)*p.N_grid+2:2:(2*ne+2)*p.N_grid
            uhat[es_slice] = chebyshev_coeffs(theta_top[(ne-1)*p.N_grid+1:ne*p.N_grid], p.r2r_plan)
            uhat[en_slice] = chebyshev_coeffs(theta_bot[(ne-1)*p.N_grid+1:ne*p.N_grid], p.r2r_plan)
        end
    else
        uhat = zeros(eltype(theta_top), (2*p.N_energy+1)*p.N_grid)
        uhat[1:p.N_grid] = chebyshev_coeffs(delta1, p.r2r_plan)
        for ne = 1:p.N_energy
            es_slice = (2*ne-1)*p.N_grid+1:2:(2*ne+1)*p.N_grid
            en_slice = (2*ne-1)*p.N_grid+2:2:(2*ne+1)*p.N_grid
            uhat[es_slice] = chebyshev_coeffs(theta_top[(ne-1)*p.N_grid+1:ne*p.N_grid], p.r2r_plan)
            uhat[en_slice] = chebyshev_coeffs(theta_bot[(ne-1)*p.N_grid+1:ne*p.N_grid], p.r2r_plan)
        end
    end
    return uhat
end;

function f_theta(
        uhat_theta::Vector{<:Number},
        uhat_delta::Vector{<:Number},
        q::Float64,
        t1::Float64,
        t2::Float64,
        p::BilayerParameters,
        use_spectral::Bool,
        continuous_energy::Bool)::Vector{<:Number}
    # evaluates equations for updating theta, assuming a fixed delta
    f = similar(uhat_theta)
    if use_spectral
        if t2 > 0.0
            d_slice1 = 1:2:2*p.N_grid
            d_slice2 = 2:2:2*p.N_grid
            delta1 = chebyshev_values(uhat_delta[d_slice1], p.r2r_plan)
            delta2 = chebyshev_values(uhat_delta[d_slice2], p.r2r_plan)
        else
            delta1 = chebyshev_values(uhat_delta, p.r2r_plan)
        end
        for ne = 1:p.N_energy
            # energy term
            # p.continuous_energy ? -1im*ne*10/p.N_energy : 2*pi*t*(2*ne-1)
            E = continuous_energy ? -1im*ne*10/p.N_energy : 2*pi*t1*(2*p.matsubara_freqs[ne]+1)
            # get theta_n/theta_s
            es_slice = (2*ne-2)*p.N_grid+1:2:2*ne*p.N_grid
            en_slice = (2*ne-2)*p.N_grid+2:2:2*ne*p.N_grid
            theta_s = chebyshev_values(uhat_theta[es_slice], p.r2r_plan)
            theta_n = chebyshev_values(uhat_theta[en_slice], p.r2r_plan)
            # Usadel equation for theta_s with spectral spatial derivative
            usadel_s = p.D2*uhat_theta[es_slice] + (p.ls/2)^2 .* p.S1S0*chebyshev_coeffs((2).*delta1[1:p.N_grid].*cos.(theta_s) - sin.(theta_s).*((E .+ (q^2).*cos.(theta_s))), p.r2r_plan)
            f[es_slice[3:end]] = usadel_s[1:end-2]
            # Usadel equation for theta_n with spectral spatial derivative
            if t2 > 0
                usadel_n = p.D2*uhat_theta[en_slice] + ((p.ln/2)^2/p.Dr) .* p.S1S0*chebyshev_coeffs((2).*delta2[1:p.N_grid].*cos.(theta_n) - sin.(theta_n).*((E .+ (p.Dr*q^2).*cos.(theta_n))), p.r2r_plan)
            else
                usadel_n = p.D2*uhat_theta[en_slice] - ((p.ln/2)^2/p.Dr) .* p.S1S0*chebyshev_coeffs(sin.(theta_n).*((E .+ (p.Dr*q^2).*cos.(theta_n))), p.r2r_plan)
            end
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
            E = continuous_energy ? -1im*ne*10/p.N_energy : 2*pi*t1*(2*p.matsubara_freqs[ne]+1)
            # get theta_n/theta_s
            es_slice = (2*ne-2)*p.N_grid+1:2:2*ne*p.N_grid
            en_slice = (2*ne-2)*p.N_grid+2:2:2*ne*p.N_grid
            theta_s = u_theta[es_slice]
            theta_n = u_theta[en_slice]
            # Usadel equation for theta_s with finite difference spatial derivative
            usadel_s = (-2*theta_s[2:end-1] + theta_s[1:end-2] + theta_s[3:end]).*(p.N_grid/p.ls)^2 + ((2).*u_delta.*cos.(theta_s) - sin.(theta_s).*((E .+ (q^2).*cos.(theta_s))))[2:end-1]
            f[es_slice[3:end]] = usadel_s
            # Usadel equation for theta_n with finite difference spatial derivative
            if t2 > 0.0
                usadel_n = (-2*theta_n[2:end-1] + theta_n[1:end-2] + theta_n[3:end]).*(p.N_grid/p.ln)^2 + ((2).*u_delta.*cos.(theta_n) -(1/p.Dr).*(sin.(theta_n).*((E .+ (p.Dr*q^2)).*cos.(theta_n))))[2:end-1]
            else
                usadel_n = (-2*theta_n[2:end-1] + theta_n[1:end-2] + theta_n[3:end]).*(p.N_grid/p.ln)^2 - ((1/p.Dr).*(sin.(theta_n).*((E .+ (p.Dr*q^2)).*cos.(theta_n))))[2:end-1]
            end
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
        t1::Float64,
        t2::Float64,
        p::BilayerParameters,
        use_spectral::Bool)::Vector{<:Number}
    # evaluate self-consistency equation for updating delta, assuming a fixed theta
    f = similar(uhat_delta)
    if t2 > 0
        sum_sin_theta_top = zeros(p.N_grid)
        sum_sin_theta_bot = zeros(p.N_grid)
        sum_sin_theta = zeros(2*p.N_grid)
        sin_theta_prev_top = sin.(
                use_spectral ?
                chebyshev_values(uhat_theta[1:2:2*p.N_grid], p.r2r_plan) :
                uhat_theta[1:2:2*p.N_grid]
        )
        sin_theta_prev_bot = sin.(
                use_spectral ?
                chebyshev_values(uhat_theta[2:2:2*p.N_grid], p.r2r_plan) :
                uhat_theta[2:2:2*p.N_grid]
        )
        for ne = 1:p.N_energy-1
            es_slice = (2*ne)*p.N_grid+1:2:(2*ne+2)*p.N_grid
            en_slice = (2*ne)*p.N_grid+2:2:(2*ne+2)*p.N_grid
            sin_theta_top = sin.(
                    use_spectral ?
                    chebyshev_values(uhat_theta[es_slice], p.r2r_plan) : 
                    uhat_theta[es_slice]
            )
            sin_theta_bot = sin.(
                    use_spectral ?
                    chebyshev_values(uhat_theta[en_slice], p.r2r_plan) : 
                    uhat_theta[es_slice]
            )
            # linear interpolation part
            dn = p.matsubara_freqs[ne+1] - p.matsubara_freqs[ne]
            ds_top = sin_theta_top - sin_theta_prev_top
            ds_bot = sin_theta_bot - sin_theta_prev_bot
            
            sum_sin_theta_top += dn*sin_theta_prev_top + (dn - 1)/2*ds_top
            sin_theta_prev_top = sin_theta_top[:]
            sum_sin_theta_bot += dn*sin_theta_prev_bot + (dn - 1)/2*ds_bot
            sin_theta_prev_bot = sin_theta_bot[:]
        end
        sum_sin_theta_top += sin_theta_prev_top
        sum_sin_theta_bot += sin_theta_prev_bot
    else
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
    end
    if t2 > 0.0
        t_list=[t1; t2];
        t_list_f = vcat(fill.(t_list, [p.N_grid; p.N_grid])...)
        sum_sin_theta_top_times = (use_spectral ? chebyshev_coeffs(sum_sin_theta_top, p.r2r_plan) : sum_sin_theta_top)
        sum_sin_theta_bot_times = (use_spectral ? chebyshev_coeffs(sum_sin_theta_bot, p.r2r_plan) : sum_sin_theta_bot)
        sum_sin_theta = [sum_sin_theta_top_times; sum_sin_theta_bot_times]
        delta = [uhat_delta[1:2:2*p.N_grid]; uhat_delta[2:2:2*p.N_grid]]
        f = (log.(t_list_f) .+ 2*p.delta_harmonic_sum).*delta -
                (2*pi*t1).*sum_sin_theta
    else
        f = (log(t1) + 2*p.delta_harmonic_sum).*uhat_delta -
            (2*pi*t1).*(use_spectral ? chebyshev_coeffs(sum_sin_theta, p.r2r_plan) : sum_sin_theta)
    end
    return f
end

function f_usadel(
        uhat::Vector{<:Number},
        q::Float64,
        t1::Float64,
        t2::Float64,
        p::BilayerParameters,
        use_spectral::Bool,
        continuous_energy::Bool)::Vector{<:Number}
    # evaluate both theta and delta to simultaneously solve
    f = similar(uhat)
    if p.N_layer.Tc > 0.0
        f[1:2*p.N_grid] = f_delta(uhat[1:2*p.N_grid], uhat[2*p.N_grid+1:end], t1, t2, p, use_spectral)
        f[2*p.N_grid+1:end] = f_theta(uhat[2*p.N_grid+1:end], uhat[1:2*p.N_grid], q, t1, t2, p, use_spectral, continuous_energy)
    else
        f[1:p.N_grid] = f_delta(uhat[1:p.N_grid], uhat[p.N_grid+1:end], t1, t2, p, use_spectral)
        f[p.N_grid+1:end] = f_theta(uhat[p.N_grid+1:end], uhat[1:p.N_grid], q, t1, t2, p, use_spectral, continuous_energy)
    end
    return f
end;
