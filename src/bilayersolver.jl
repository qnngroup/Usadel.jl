# functions for actually solving the bilayer

function usadel_preconditioner(
        uhat::Vector{<:Number},
        t1::Float64, t2::Float64, q::Float64,
        pSolver::JFNKParameters,
        pUsadel::BilayerParameters,
        continuous_energy::Bool)::SparseMatrixCSC{<:Number,Int}
    if pUsadel.N_layer.Tc > 0
        delta_sz = 2*pUsadel.N_grid
        uhat_sz = 4*pUsadel.N_grid
    else
        delta_sz = pUsadel.N_grid
        uhat_sz = 3*pUsadel.N_grid
    end
    pOneEnergy = BilayerParameters(pUsadel.N_grid, [0], continuous_energy, pUsadel.S_layer, pUsadel.N_layer)
    Jf_theta = spzeros(eltype(uhat), pUsadel.N_grid*(2*pUsadel.N_energy+1),pUsadel.N_grid*(2*pUsadel.N_energy+1));
    Jf_theta = Jacobian_FD((uh_t) -> f_theta(uh_t, uhat[1:delta_sz], q, t1, t2, pOneEnergy, pSolver.use_spectral, continuous_energy), uhat[delta_sz+1:uhat_sz], pSolver.Jf_fd)
    Jf_theta_sparse = pSolver.Jf_threshold*sparse(eltype(uhat), I, 2*pUsadel.N_grid, 2*pUsadel.N_grid)
    for r = 1:2*pUsadel.N_grid
        N = norm(Jf_theta[r,:], Inf)
        indices = findall(abs.(Jf_theta[r,:]) .> pSolver.Jf_threshold*N)
        Jf_theta_sparse[r,indices] = Jf_theta[r,indices]
    end
    # experimenting with different strategies, TODO remove old code
    #Jf_theta_sparse[findall(abs.(Jf_theta) .> pSolver.threshold)] = Jf_theta[abs.(Jf_theta) .> pSolver.threshold]
    if pUsadel.N_layer.Tc > 0
        Jf_usadel = sparse(eltype(uhat), I, (2*pUsadel.N_energy+2)*pUsadel.N_grid,(2*pUsadel.N_energy+2)*pUsadel.N_grid)
        #Jf_usadel[pUsadel.N_grid+1:end,pUsadel.N_grid+1:end] = kron(sparse(I,pUsadel.N_energy,pUsadel.N_energy), Jf_theta_sparse)
        Jf_usadel[2*pUsadel.N_grid+1:end,2*pUsadel.N_grid+1:end] = kron(sparse(eltype(uhat), I,pUsadel.N_energy,pUsadel.N_energy), Jf_theta_sparse)
    else
        Jf_usadel = sparse(eltype(uhat), I, (2*pUsadel.N_energy+1)*pUsadel.N_grid,(2*pUsadel.N_energy+1)*pUsadel.N_grid)
        #Jf_usadel[pUsadel.N_grid+1:end,pUsadel.N_grid+1:end] = kron(sparse(I,pUsadel.N_energy,pUsadel.N_energy), Jf_theta_sparse)
        Jf_usadel[pUsadel.N_grid+1:end,pUsadel.N_grid+1:end] = kron(sparse(eltype(uhat), I,pUsadel.N_energy,pUsadel.N_energy), Jf_theta_sparse)
    end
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
    if pUsadel.N_layer.Tc > 0.0
        t2 = tlist[1]*pUsadel.S_layer.Tc / pUsadel.N_layer.Tc
    else
        t2 = 0.0
    end
    if t2 > 0
        Tinv_delta = lu(sparse(1.0I, 2*pUsadel.N_grid, 2*pUsadel.N_grid))
    else
        Tinv_delta = lu(sparse(1.0I, pUsadel.N_grid, pUsadel.N_grid))
    end
    if pSolver.matrix_free
        Tinv = usadel_preconditioner(uinit, tlist[1], t2, qlist[1], pSolver, pUsadel, false)
        if t2 > 0
            Tinv_theta = lu(Tinv[2*pUsadel.N_grid+1:end,2*pUsadel.N_grid+1:end])
        else
            Tinv_theta = lu(Tinv[pUsadel.N_grid+1:end,pUsadel.N_grid+1:end])
        end
        Tinv_usadel = lu(Tinv)
    end
    # allocate solution
    if t2 > 0.0
        u = zeros(Float64, (2*pUsadel.N_energy+2)*pUsadel.N_grid, length(tlist), length(qlist))
    else
        u = zeros(Float64, (2*pUsadel.N_energy+1)*pUsadel.N_grid, length(tlist), length(qlist))
    end
    @showprogress for (ti, t1) = enumerate(tlist)
        if pUsadel.N_layer.Tc > 0.0
            t2 = t1*pUsadel.S_layer.Tc/pUsadel.N_layer.Tc
        else
            t2 = 0.0
        end
        for (qi, q) = enumerate(qlist)
            if (qi == 1) && (ti == 1)
                # very first iteration of solver
                # compute initial condition to first order by solving for theta while holding delta constant
                u[:,1,1] = uinit
                if t2 > 0
                    _, u[2*pUsadel.N_grid+1:end,1,1] = Newton((uguess) -> f_theta(uguess, u[1:2*pUsadel.N_grid,1,1], q, t1, t2, pUsadel, pSolver.use_spectral, false), Tinv_theta, u[2*pUsadel.N_grid+1:end,1,1], pSolver)
                    # apply self-consistency equation to get delta from previously-solved-for theta
                    _, u[1:2*pUsadel.N_grid,1,1] = Newton((uguess) -> f_delta(uguess, u[2*pUsadel.N_grid+1:end,1,1], t1, t2, pUsadel, pSolver.use_spectral), Tinv_delta, u[1:2*pUsadel.N_grid,1,1], pSolver)
                else
                    _, u[pUsadel.N_grid+1:end,1,1] = Newton((uguess) -> f_theta(uguess, u[1:pUsadel.N_grid,1,1], q, t1, t2, pUsadel, pSolver.use_spectral, false), Tinv_theta, u[pUsadel.N_grid+1:end,1,1], pSolver)
                    # apply self-consistency equation to get delta from previously-solved-for theta
                    _, u[1:pUsadel.N_grid,1,1] = Newton((uguess) -> f_delta(uguess, u[pUsadel.N_grid+1:end,1,1], t1, t2, pUsadel, pSolver.use_spectral), Tinv_delta, u[1:pUsadel.N_grid,1,1], pSolver)
                end
            else
                # use previous guesses to speed up solver
                if (qi == 1)
                    u[:,ti,1] = u[:,ti-1,1] # initial guess is first qi for previous ti
                else
                    u[:,ti,qi] = u[:,ti,qi-1] # initial guess is previous qi
                end
            end
            _, u[:,ti,qi] = Newton((uguess) -> f_usadel(uguess, q, t1, t2, pUsadel, pSolver.use_spectral, false), Tinv_usadel, u[:,ti,qi], pSolver)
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
    @showprogress for (ti, t1) = enumerate(tlist)
        if p.N_layer.Tc > 0
            t2 = t1*p.S_layer.Tc/p.N_layer.Tc
            if t2 >= 1
                t2 = 0
            end
        else
            t2 = 0
        end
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
           _, u[:,ti,qi] = Newton((uguess) -> f_theta(uguess, delta[:,ti,qi], q, t1, t2, pUsadel, pSolver.use_spectral, true), Tinv_theta, u[:,ti,qi], pSolver)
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
            if pUsadel.N_layer.Tc > 0
                es_slice = 2*pUsadel.N_grid+1:2:4*pUsadel.N_grid
                en_slice = 2*pUsadel.N_grid+2:2:4*pUsadel.N_grid
            else
                es_slice = pUsadel.N_grid+1:2:3*pUsadel.N_grid
                en_slice = pUsadel.N_grid+2:2:3*pUsadel.N_grid
            end
            sin2_theta_prev[1:pUsadel.N_grid] = sin.(
                    use_spectral ?
                    chebyshev_values(uhat[es_slice,ti,qi], pUsadel.r2r_plan) : uhat[es_slice,ti,qi]).^2
            sin2_theta_prev[pUsadel.N_grid+1:end] = sin.(
                    use_spectral ?
                    chebyshev_values(uhat[en_slice,ti,qi], pUsadel.r2r_plan) : uhat[en_slice,ti,qi]
            ).^2 .* pUsadel.Dr .* pUsadel.Nr
            for ne = 1:pUsadel.N_energy-1
                if pUsadel.N_layer.Tc > 0
                    es_slice = (2*ne+2)*pUsadel.N_grid+1:2:(2*ne+4)*pUsadel.N_grid
                    en_slice = (2*ne+2)*pUsadel.N_grid+2:2:(2*ne+4)*pUsadel.N_grid
                else
                    es_slice = (2*ne+1)*pUsadel.N_grid+1:2:(2*ne+3)*pUsadel.N_grid
                    en_slice = (2*ne+1)*pUsadel.N_grid+2:2:(2*ne+3)*pUsadel.N_grid
                end
                theta_s = use_spectral ?
                        chebyshev_values(uhat[es_slice,ti,qi], pUsadel.r2r_plan) : uhat[es_slice,ti,qi]
                theta_n = use_spectral ?
                        chebyshev_values(uhat[en_slice,ti,qi], pUsadel.r2r_plan) : uhat[en_slice,ti,qi]
                sin2_theta[1:pUsadel.N_grid] = sin.(theta_s).^2
                sin2_theta[pUsadel.N_grid+1:end] = sin.(theta_n).^2 .* pUsadel.Dr .* pUsadel.Nr
                # linear interpolation part
                dn = pUsadel.matsubara_freqs[ne+1] - pUsadel.matsubara_freqs[ne]
                ds = sin2_theta - sin2_theta_prev
                sum_sin2_theta += dn*sin2_theta_prev + (dn - 1)/2*ds
                sin2_theta_prev = sin2_theta[:]
            end
            sum_sin2_theta += sin2_theta_prev
            # divide center point by 2 so we average contribution of the two overlapping gridpoints
            sum_sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
            sum_sin2_theta = sum_sin2_theta[1:pUsadel.N_grid] .* pUsadel.ls +
                                sum_sin2_theta[pUsadel.N_grid+1:end] .* pUsadel.ln
            sin2_theta_prev[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
            sin2_theta_prev = sin2_theta_prev[1:pUsadel.N_grid] .* pUsadel.ls +
                                sin2_theta_prev[pUsadel.N_grid+1:end] .* pUsadel.ln
            if use_spectral
                # perform integration by transforming to coefficient space and using
                # analytic expression for integral of Chebyshev basis polynomials
                j = chebyshev_coeffs(q*t*(sum_sin2_theta[1:pUsadel.N_grid]), pUsadel.r2r_plan)
                current[qi,ti] = sum(int_Tk.*j)/2
                # calculate error
                j_err = chebyshev_coeffs(q*t*(sin2_theta_prev[1:pUsadel.N_grid]), pUsadel.r2r_plan)
                error[qi,ti] = sum(int_Tk.*j_err)/2
            else
                current[qi,ti] = q*t*trapz(range(0,1,pUsadel.N_grid), sum_sin2_theta[1:pUsadel.N_grid])
                error[qi,ti] = q*t*trapz(range(0,1,pUsadel.N_grid), sin2_theta_prev[1:pUsadel.N_grid])
            end
        end
    end
    return 3.60963/(pUsadel.ls+pUsadel.ln)*current, 3.76/(pUsadel.ls+pUsadel.ln)*error # ./(1 .- tlist.^2).^(3/2).
end;
