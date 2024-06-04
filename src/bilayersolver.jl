# functions for actually solving the bilayer

function usadel_preconditioner(
        uhat::Vector{<:Number},
        t::Float64, q::Float64,
        pSolver::JFNKParameters,
        pUsadel::BilayerParameters,
        continuous_energy::Bool)::SparseMatrixCSC{<:Number,Int}
    pOneEnergy = BilayerParameters(pUsadel.N_grid, [0], continuous_energy, pUsadel.S_layer, pUsadel.N_layer)
    Jf_theta = spzeros(eltype(uhat), pUsadel.N_grid*(2*pUsadel.N_energy+1),pUsadel.N_grid*(2*pUsadel.N_energy+1));
    Jf_theta = Jacobian_FD((uh_t) -> f_theta(uh_t, uhat[1:pUsadel.N_grid], q, t, pOneEnergy, pSolver.use_spectral, continuous_energy), uhat[pUsadel.N_grid+1:3*pUsadel.N_grid], pSolver.Jf_fd)
    Jf_theta_sparse = pSolver.Jf_threshold*sparse(eltype(uhat), I, 2*pUsadel.N_grid, 2*pUsadel.N_grid)
    for r = 1:2*pUsadel.N_grid
        N = norm(Jf_theta[r,:], Inf)
        indices = findall(abs.(Jf_theta[r,:]) .> pSolver.Jf_threshold*N)
        Jf_theta_sparse[r,indices] = Jf_theta[r,indices]
    end
    # experimenting with different strategies, TODO remove old code
    #Jf_theta_sparse[findall(abs.(Jf_theta) .> pSolver.threshold)] = Jf_theta[abs.(Jf_theta) .> pSolver.threshold]
    Jf_usadel = sparse(eltype(uhat), I, (2*pUsadel.N_energy+1)*pUsadel.N_grid,(2*pUsadel.N_energy+1)*pUsadel.N_grid)
    #Jf_usadel[pUsadel.N_grid+1:end,pUsadel.N_grid+1:end] = kron(sparse(I,pUsadel.N_energy,pUsadel.N_energy), Jf_theta_sparse)
    Jf_usadel[pUsadel.N_grid+1:end,pUsadel.N_grid+1:end] = kron(sparse(eltype(uhat), I,pUsadel.N_energy,pUsadel.N_energy), Jf_theta_sparse)
    return Jf_usadel
end

function solve_usadel_simultaneous(
        uinit::Vector{<:Number},
        tlist::AbstractArray{Float64}, qlist::AbstractArray{Float64},
        pSolver::JFNKParameters,
        pUsadel::BilayerParameters)::AbstractArray{<:Number}
    # preconditioner
    Tinv_theta = lu(sparse(1.0I,2,2)) # declare it so that it's visible in scope of Newton calls
    Tinv_usadel = lu(sparse(1.0I,2,2))
    Tinv_delta = lu(sparse(1.0I, pUsadel.N_grid, pUsadel.N_grid))
    if pSolver.matrix_free
        Tinv = usadel_preconditioner(uinit, tlist[1], qlist[1], pSolver, pUsadel, false)
        Tinv_theta = lu(Tinv[pUsadel.N_grid+1:end,pUsadel.N_grid+1:end])
        Tinv_usadel = lu(Tinv)
    end
    # allocate solution
    u = zeros(Float64, (2*pUsadel.N_energy+1)*pUsadel.N_grid, length(tlist), length(qlist))
    @showprogress for (ti, t) = enumerate(tlist)
        for (qi, q) = enumerate(qlist)
            if (qi == 1) && (ti == 1)
                # very first iteration of solver
                # compute initial condition to first order by solving for theta while holding delta constant
                u[:,1,1] = uinit
                _, u[pUsadel.N_grid+1:end,1,1] = Newton((uguess) -> f_theta(uguess, u[1:pUsadel.N_grid,1,1], q, t, pUsadel, pSolver.use_spectral, false), Tinv_theta, u[pUsadel.N_grid+1:end,1,1], pSolver)
                # apply self-consistency equation to get delta from previously-solved-for theta
                _, u[1:pUsadel.N_grid,1,1] = Newton((uguess) -> f_delta(uguess, u[pUsadel.N_grid+1:end,1,1], t, pUsadel, pSolver.use_spectral), Tinv_delta, u[1:pUsadel.N_grid,1,1], pSolver)
            else
                # use previous guesses to speed up solver
                if (qi == 1)
                    u[:,ti,1] = u[:,ti-1,1] # initial guess is first qi for previous ti
                else
                    u[:,ti,qi] = u[:,ti,qi-1] # initial guess is previous qi
                end
            end
            _, u[:,ti,qi] = Newton((uguess) -> f_usadel(uguess, q, t, pUsadel, pSolver.use_spectral, false), Tinv_usadel, u[:,ti,qi], pSolver)
        end
    end
    return u
end;

function solve_theta_continuous_energy(
        theta_init::Vector{<:Number},
        delta::AbstractArray{Float64},
        tlist::AbstractArray{Float64}, qlist::AbstractArray{Float64},
        pSolver::JFNKParameters,
        pUsadel::BilayerParameters)::AbstractArray{<:Number}
    # preallocate solution
    u = zeros(ComplexF64, 2*pUsadel.N_energy*pUsadel.N_grid, length(tlist), length(qlist))
    
    # preconditioner
    Tinv_theta = lu(sparse(1.0I,2,2)) # declare it so that it's visible in scope of Newton calls
    if pSolver.matrix_free
        uinit = [delta[:,1,1]; theta_init]
        Tinv = usadel_preconditioner(uinit, tlist[1], qlist[1], pSolver, pUsadel, true)
        Tinv_theta = lu(Tinv[pUsadel.N_grid+1:end,pUsadel.N_grid+1:end])
    end
    @showprogress for (ti, t) = enumerate(tlist)
        for (qi, q) = enumerate(qlist)
            if (qi == 1) && (ti == 1)
                # very first iteration of solver
                u[:,1,1] = theta_init
            else
                # use previous guesses to speed up solver
                if (qi == 1)
                    u[:,ti,1] = u[:,ti-1,1] # initial guess is first qi for previous ti
                else
                    u[:,ti,qi] = u[:,ti,qi-1] # initial guess is previous qi
                end
            end
           _, u[:,ti,qi] = Newton((uguess) -> f_theta(uguess, delta[:,ti,qi], q, t, pUsadel, pSolver.use_spectral, true), Tinv_theta, u[:,ti,qi], pSolver)
        end
    end
    return u
end;

function calculate_current(
        uhat::AbstractArray{<:Number},
        tlist::AbstractArray{<:Number},
        qlist::AbstractArray{<:Number},
        pUsadel::BilayerParameters,
        use_spectral::Bool)::Tuple{AbstractArray{<:Number}, AbstractArray{<:Number}}
    current = zeros(length(qlist), length(tlist))
    error = zeros(length(qlist), length(tlist))
    # integral of kth chebyshev T polynomial
    int_Tk = (1 .+ (-1).^(0:pUsadel.N_grid-1))./(1 .- (0:pUsadel.N_grid-1).^2)
    int_Tk[2] = 0
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            sum_sin2_theta = zeros(2*pUsadel.N_grid)
            sin2_theta_prev = similar(sum_sin2_theta)
            sin2_theta = similar(sin2_theta_prev)
            sin2_theta_prev[1:pUsadel.N_grid] = sin.(
                    use_spectral ?
                    chebyshev_values(uhat[pUsadel.N_grid+1:2:3*pUsadel.N_grid,ti,qi], pUsadel.r2r_plan)
                    : uhat[pUsadel.N_grid+1:2:3*pUsadel.N_grid,ti,qi]
            ).^2
            sin2_theta_prev[pUsadel.N_grid+1:end] = sin.(
                    use_spectral ?
                    chebyshev_values(uhat[pUsadel.N_grid+2:2:3*pUsadel.N_grid,ti,qi], pUsadel.r2r_plan)
                    : uhat[pUsadel.N_grid+2:2:3*pUsadel.N_grid,ti,qi]
            ).^2 .* pUsadel.Dr .* pUsadel.Nr
            for ne = 1:pUsadel.N_energy-1
                es_slice = (2*ne+1)*pUsadel.N_grid+1:2:(2*ne+3)*pUsadel.N_grid
                en_slice = (2*ne+1)*pUsadel.N_grid+2:2:(2*ne+3)*pUsadel.N_grid
                theta_s = use_spectral ?
                        chebyshev_values(uhat[es_slice,ti,qi], pUsadel.r2r_plan) :
                        uhat[es_slice,ti,qi]
                theta_n = use_spectral ?
                        chebyshev_values(uhat[en_slice,ti,qi], pUsadel.r2r_plan) :
                        uhat[en_slice,ti,qi]
                sin2_theta[1:pUsadel.N_grid] = sin.(theta_s).^2
                sin2_theta[pUsadel.N_grid+1:end] = sin.(theta_n).^2 .* pUsadel.Dr .* pUsadel.Nr
                dn = pUsadel.matsubara_freqs[ne+1] - pUsadel.matsubara_freqs[ne]
                ds = sin2_theta - sin2_theta_prev
                sum_sin2_theta += dn*sin2_theta_prev + (dn - 1)/2*ds
                sin2_theta_prev = sin2_theta[:]
            end
            sum_sin2_theta += sin2_theta_prev
            # divide center point by 2 so we average contribution of the two overlapping gridpoints
            sum_sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
            if use_spectral
                # perform integration by transforming to coefficient space and using
                # analytic expression for integral of Chebyshev basis polynomials
                js = chebyshev_coeffs(q*t*(sum_sin2_theta[1:pUsadel.N_grid]), pUsadel.r2r_plan)
                jn = chebyshev_coeffs(q*t*(sum_sin2_theta[pUsadel.N_grid+1:end]), pUsadel.r2r_plan)
                current[qi,ti] = sum(int_Tk.*(pUsadel.ls.*js + pUsadel.ln.*jn))/2
                # calculate error
                sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
                js_err = chebyshev_coeffs(q*t*sin2_theta[1:pUsadel.N_grid], pUsadel.r2r_plan)
                jn_err = chebyshev_coeffs(q*t*sin2_theta[pUsadel.N_grid+1:end], pUsadel.r2r_plan)
                error[qi,ti] = sum(int_Tk.*(pUsadel.ls.*js_err + pUsadel.ln.*jn_err))/2
            else
                sum_sin2_theta = sum_sin2_theta[1:pUsadel.N_grid] .* pUsadel.ls + sum_sin2_theta[pUsadel.N_grid+1:end] .* (pUsadel.Dr*pUsadel.Nr*pUsadel.ln)
                current[qi,ti] = q*t*trapz(range(0,1,pUsadel.N_grid), sum_sin2_theta)
            end
            #if use_spectral
            #    sum_sin2_theta = zeros(2*pUsadel.N_grid)
            #    sin2_theta = similar(sum_sin2_theta)
            #    sin2_theta_prev = similar(sum_sin2_theta)
            #    sin2_theta_prev[1:pUsadel.N_grid] = sin.(chebyshev_values(uhat[pUsadel.N_grid+1:2:3*pUsadel.N_grid,ti,qi], pUsadel.r2r_plan)).^2
            #    sin2_theta_prev[pUsadel.N_grid+1:end] = sin.(chebyshev_values(uhat[pUsadel.N_grid+2:2:3*pUsadel.N_grid,ti,qi], pUsadel.r2r_plan)).^2 .* pUsadel.Dr .* pUsadel.Nr
            #    for ne = 1:pUsadel.N_energy-1
            #        es_slice = (2*ne+1)*pUsadel.N_grid+1:2:(2*ne+3)*pUsadel.N_grid
            #        en_slice = (2*ne+1)*pUsadel.N_grid+2:2:(2*ne+3)*pUsadel.N_grid
            #        theta_s = chebyshev_values(uhat[es_slice,ti,qi], pUsadel.r2r_plan)
            #        theta_n = chebyshev_values(uhat[en_slice,ti,qi], pUsadel.r2r_plan)
            #        sin2_theta[1:pUsadel.N_grid] = sin.(theta_s).^2
            #        sin2_theta[pUsadel.N_grid+1:end] = sin.(theta_n).^2 .* pUsadel.Dr .* pUsadel.Nr
            #        dn = pUsadel.matsubara_freqs[ne+1] - pUsadel.matsubara_freqs[ne]
            #        ds = sin2_theta - sin2_theta_prev
            #        sum_sin2_theta += dn*sin2_theta_prev + ds*(dn-1)/2
            #        sin2_theta_prev = sin2_theta[:]
            #    end
            #    sum_sin2_theta += sin2_theta_prev
            #    # divide center point by 2 so we average contribution of the two overlapping gridpoints
            #    sum_sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
            #    js = chebyshev_coeffs(q*t*(sum_sin2_theta[1:pUsadel.N_grid]), pUsadel.r2r_plan)
            #    jn = chebyshev_coeffs(q*t*(sum_sin2_theta[pUsadel.N_grid+1:end]), pUsadel.r2r_plan)
            #    current[qi,ti] = sum(int_Tk.*(pUsadel.ls.*js + pUsadel.ln.*jn))/2
            #    # calculate error
            #    sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
            #    js_err = chebyshev_coeffs(q*t*sin2_theta[1:pUsadel.N_grid], pUsadel.r2r_plan)
            #    jn_err = chebyshev_coeffs(q*t*sin2_theta[pUsadel.N_grid+1:end], pUsadel.r2r_plan)
            #    error[qi,ti] = sum(int_Tk.*(pUsadel.ls.*js_err + pUsadel.ln.*jn_err))/2
            #else
            #    sum_sin2_theta_s = vec(sum(reshape(sin.(uhat[pUsadel.N_grid+1:2:end,ti,qi]).^2, (pUsadel.N_grid, pUsadel.N_energy)), dims=2))
            #    sum_sin2_theta_n = vec(sum(reshape(sin.(uhat[pUsadel.N_grid+2:2:end,ti,qi]).^2, (pUsadel.N_grid, pUsadel.N_energy)), dims=2))
            #    sum_sin2_theta = sum_sin2_theta_s .* pUsadel.ls + sum_sin2_theta_n .* (pUsadel.Dr*pUsadel.Nr*pUsadel.ln)
            #    current[qi,ti] = q*t*trapz(range(0,1,pUsadel.N_grid), sum_sin2_theta)
            #end
        end
    end
    return current, error
end;

function calculate_current_old(
        uhat::AbstractArray{<:Number},
        tlist::AbstractArray{<:Number},
        qlist::AbstractArray{<:Number},
        pUsadel::BilayerParameters,
        use_spectral::Bool)::Tuple{AbstractArray{<:Number}, AbstractArray{<:Number}}
    current = zeros(length(qlist), length(tlist))
    error = zeros(length(qlist), length(tlist))
    # integral of kth chebyshev T polynomial
    int_Tk = (1 .+ (-1).^(0:pUsadel.N_grid-1))./(1 .- (0:pUsadel.N_grid-1).^2)
    int_Tk[2] = 0
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            if use_spectral
                sum_sin2_theta = zeros(2*pUsadel.N_grid)
                sin2_theta = similar(sum_sin2_theta)
                for ne = 1:pUsadel.N_energy
                    es_slice = (2*ne-1)*pUsadel.N_grid+1:2:(2*ne+1)*pUsadel.N_grid
                    en_slice = (2*ne-1)*pUsadel.N_grid+2:2:(2*ne+1)*pUsadel.N_grid
                    theta_s = chebyshev_values(uhat[es_slice,ti,qi], pUsadel.r2r_plan)
                    theta_n = chebyshev_values(uhat[en_slice,ti,qi], pUsadel.r2r_plan)
                    sin2_theta[1:pUsadel.N_grid] = sin.(theta_s).^2
                    sin2_theta[pUsadel.N_grid+1:end] = sin.(theta_n).^2 .* pUsadel.Dr .* pUsadel.Nr
                    sum_sin2_theta += sin2_theta
                end
                # divide center point by 2 so we average contribution of the two overlapping gridpoints
                sum_sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
                js = chebyshev_coeffs(q*t*(sum_sin2_theta[1:pUsadel.N_grid]), pUsadel.r2r_plan)
                jn = chebyshev_coeffs(q*t*(sum_sin2_theta[pUsadel.N_grid+1:end]), pUsadel.r2r_plan)
                current[qi,ti] = sum(int_Tk.*(pUsadel.ls.*js + pUsadel.ln.*jn))/2
                # calculate error
                sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
                js_err = chebyshev_coeffs(q*t*sin2_theta[1:pUsadel.N_grid], pUsadel.r2r_plan)
                jn_err = chebyshev_coeffs(q*t*sin2_theta[pUsadel.N_grid+1:end], pUsadel.r2r_plan)
                error[qi,ti] = sum(int_Tk.*(pUsadel.ls.*js_err + pUsadel.ln.*jn_err))/2
            else
                sum_sin2_theta_s = vec(sum(reshape(sin.(uhat[pUsadel.N_grid+1:2:end,ti,qi]).^2, (pUsadel.N_grid, pUsadel.N_energy)), dims=2))
                sum_sin2_theta_n = vec(sum(reshape(sin.(uhat[pUsadel.N_grid+2:2:end,ti,qi]).^2, (pUsadel.N_grid, pUsadel.N_energy)), dims=2))
                sum_sin2_theta = sum_sin2_theta_s .* pUsadel.ls + sum_sin2_theta_n .* (pUsadel.Dr*pUsadel.Nr*pUsadel.ln)
                current[qi,ti] = q*t*trapz(range(0,1,pUsadel.N_grid), sum_sin2_theta)
            end
        end
    end
    return current, error
end;
