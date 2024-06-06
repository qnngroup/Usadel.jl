# functions for actually solving the bilayer

function theta_preconditioner(
        uhat::Vector{<:Number},
        t::Float64, q::Float64,
        pSolver::JFNKParameters,
        pUsadel::BilayerParameters,
        pEnergy::EnergyParameters)::SparseMatrixCSC{<:Number,Int}
    pOneEnergy = EnergyParameters([0], pEnergy.continuous_energy)
    Jf_theta = Jacobian_FD(
                           (uh_t) -> f_theta(uh_t, uhat[slice_delta(pUsadel)], q, t,
                                             pUsadel, pSolver.use_spectral, pOneEnergy),
                           uhat[slice_theta_ne(1, pUsadel)], pSolver.Jf_fd
                          )
    Jf_theta_sparse = pSolver.Jf_threshold*sparse(eltype(uhat), I, 2*pUsadel.N_grid, 2*pUsadel.N_grid)
    for r = 1:2*pUsadel.N_grid
        N = norm(Jf_theta[r,:], Inf)
        indices = findall(abs.(Jf_theta[r,:]) .> pSolver.Jf_threshold*N)
        Jf_theta_sparse[r,indices] = Jf_theta[r,indices]
    end
    return Jf_theta_sparse
end

function usadel_preconditioner(
        theta_preconditioner::SparseMatrixCSC{<:Number,Int},
        pUsadel::BilayerParameters,
        pEnergy::EnergyParameters)::SparseMatrixCSC{<:Number,Int}
    N_unknown = size_u(pUsadel, pEnergy)
    Jf_usadel = sparse(eltype(theta_preconditioner), I, N_unknown, N_unknown)
    Jf_usadel[slice_theta(pUsadel, pEnergy),slice_theta(pUsadel, pEnergy)] = kron(sparse(eltype(theta_preconditioner), I, pEnergy.N_energy, pEnergy.N_energy), theta_preconditioner)
    return Jf_usadel
end

function solve_usadel_simultaneous(
        tlist::AbstractArray{Float64}, qlist::AbstractArray{Float64},
        pSolver::JFNKParameters,
        pUsadel::BilayerParameters,
        theta_rel_tol::Float64,
        theta_end_tol::Float64)::Tuple{AbstractArray{<:Number}, AbstractArray{Int}, AbstractArray{Int}}
    # start with initial guess for number and spacing of energies
    # e.g. 10 unit-spaced and 10 log-spaced up to 1000
    #energies = [0:9; Int.(round.(2 .^ range(1.1*log2(10), 10, 10)))]
    energies = construct_energies(10, 256, 16)
    #energies = [0:29; Int.(round.(1.25.^range(15.5,35,20)))]
    #energies = [0:19; Int.(round.(2 .^range(1.1*log2(20),10,10)))]
    #energies = [0:29; Int.(round.(1.25.^range(15.5,35,20)))]
    # allocate solution
    size_u_max = (pUsadel.ss ? 0 : -pUsadel.N_grid) + (2*pUsadel.N_energy_max+2)*pUsadel.N_grid
    u = zeros(Float64, size_u_max, length(tlist), length(qlist))
    # since number of energies (and specific energies) are variable, save what was used
    matsubara_freqs = zeros(Int, pUsadel.N_energy_max, length(tlist), length(qlist))
    total_energies = zeros(Int, length(tlist), length(qlist))
    # track initial energy info
    total_energies[1,1] = length(energies)
    matsubara_freqs[1:total_energies[1,1],1,1] = energies
    pEnergy = EnergyParameters(energies, false)
    # generate initial guess
    # ones for delta, zeros for theta
    N_theta = pUsadel.N_grid*length(energies)
    N_delta = pUsadel.N_grid
    uinit = generate_uhat(ones(N_theta), ones(N_theta), ones(N_delta), ones(N_delta), pUsadel, pEnergy);
    # create preconditioner
    Tinv_theta = lu(sparse(1.0I,2,2)) # declare it so that it's visible in scope of Newton calls
    Tinv_usadel = lu(sparse(1.0I,2,2))
    if pUsadel.ss
        Tinv_delta = lu(sparse(1.0I, 2*pUsadel.N_grid, 2*pUsadel.N_grid))
    else
        Tinv_delta = lu(sparse(1.0I, pUsadel.N_grid, pUsadel.N_grid))
    end
    if pSolver.matrix_free
        T_theta = theta_preconditioner(uinit, tlist[1], qlist[1], pSolver, pUsadel, pEnergy)
        T_usadel = usadel_preconditioner(T_theta, pUsadel, pEnergy)
        Tinv_theta = lu(T_usadel[slice_theta(pUsadel, pEnergy),slice_theta(pUsadel, pEnergy)])
        Tinv_usadel = lu(T_usadel)
    end
    @showprogress for (ti, t) = enumerate(tlist)
        for (qi, q) = enumerate(qlist)
            if (qi == 1) && (ti == 1)
                # very first iteration of solver
                # compute initial condition to first order by solving for theta
                # while holding delta constant
                u[1:size_u(pUsadel, pEnergy),1,1] = uinit
                _, u[slice_theta(pUsadel, pEnergy),1,1] = Newton(
                        (uguess) -> f_theta(uguess, u[slice_delta(pUsadel),1,1], q, t,
                                            pUsadel, pSolver.use_spectral, pEnergy),
                        Tinv_theta, u[slice_theta(pUsadel, pEnergy),1,1], pSolver
                )
                # apply self-consistency equation to get delta from previously-solved-for theta
                _, u[slice_delta(pUsadel),1,1] = Newton(
                        (uguess) -> f_delta(uguess, u[slice_theta(pUsadel, pEnergy),1,1], t,
                                            pUsadel, pSolver.use_spectral, pEnergy),
                        Tinv_delta, u[slice_delta(pUsadel),1,1], pSolver
                )
            else
                # use previous guesses to speed up solver
                if (qi == 1)
                    u[:,ti,1] = u[:,ti-1,1] # initial guess is first qi for previous ti
                else
                    u[:,ti,qi] = u[:,ti,qi-1] # initial guess is previous qi
                end
            end
            converged = false
            while (pEnergy.N_energy < pUsadel.N_energy_max) && (!converged)
                println("ti = $(ti), qi = $(qi)")
                _, u[1:size_u(pUsadel, pEnergy),ti,qi] = Newton(
                        (uguess) -> f_usadel(uguess, q, t, pUsadel, pSolver.use_spectral, pEnergy),
                        Tinv_usadel, u[1:size_u(pUsadel, pEnergy),ti,qi], pSolver
                )
                thetahat = u[slice_theta(pUsadel, pEnergy),ti,qi]
                N_mid = pEnergy.N_unitspaced_energy
                theta = chebyshev_values(thetahat[slice_theta_bot_ne(N_mid, pUsadel)], pUsadel.r2r_plan)[end]
                theta_p = chebyshev_values(thetahat[slice_theta_bot_ne(N_mid-1, pUsadel)], pUsadel.r2r_plan)[end]
                midpoint_match = abs(sin(theta)-sin(theta_p)*(N_mid-1)/N_mid)/abs(sin(theta))
                if midpoint_match < theta_rel_tol
                    println("good match to 1/n at N_mid = $(N_mid): |$(sin(theta))-$(sin(theta_p))*$((N_mid-1)/N_mid)|/|$(sin(theta))| = $(midpoint_match)")
                    theta_end = chebyshev_values(thetahat[slice_theta_bot_ne(pEnergy.N_energy, pUsadel)], pUsadel.r2r_plan)[end]
                    if theta_end < theta_end_tol
                        println("theta_end = $(theta_end) is sufficiently small")
                        converged = true
                    else
                        # if theta at high energies isn't sufficiently small,
                        # then increase number of energies and try again
                        N_new = clamp(Int(round(N_mid+1.1*(pEnergy.N_energy-N_mid))), 1, pUsadel.N_energy_max)
                        energies = construct_energies(N_mid, Int(round(1.5*pEnergy.matsubara_freqs[end])), N_new)
                        println("theta_end = $(theta_end) is too big, increasing number of energies")
                        println(energies)
                    end
                else
                    # if theta doesn't follow 1/n behavior at N_unitspaced_energy
                    # then increase N_unitspaced_energy
                    N_logspace = pEnergy.N_energy - N_mid
                    N_mid_new = clamp(Int(round(1.2*N_mid)), 1, pUsadel.N_energy_max - N_logspace)
                    N_new = pEnergy.N_energy + (N_mid_new - N_mid)
                    energies = construct_energies(N_mid_new, pEnergy.matsubara_freqs[end], N_new)
                    println("poor match to 1/n at N_mid = $(N_mid): |$(sin(theta))-$(sin(theta_p))*$((N_mid-1)/N_mid)|/|$(sin(theta))| = $(midpoint_match), increasing number of energies")
                    println(energies)
                end
                if (!converged)
                    # update energies
                    total_energies[ti,qi] = length(energies)
                    matsubara_freqs[1:total_energies[ti,qi],ti,qi] = energies
                    pEnergy = EnergyParameters(energies, false)
                    # update Jacobian
                    if pSolver.matrix_free
                        Tinv_usadel = lu(usadel_preconditioner(T_theta, pUsadel, pEnergy))
                    end
                else
                   total_energies[ti,qi] = length(energies)
                   matsubara_freqs[1:total_energies[ti,qi],ti,qi] = energies
                end
            end
            if (!converged)
                println("warning: did not  converge")
            end
        end
    end
    return u, matsubara_freqs, total_energies
end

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
end

function calculate_current(
        uhat::AbstractArray{<:Number},
        matsubara_freqs::AbstractArray{Int64},
        total_energies::AbstractArray{Int64},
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
            pEnergy = EnergyParameters(matsubara_freqs[1:total_energies[ti,qi],ti,qi], false)
            sum_sin2_theta = zeros(2*pUsadel.N_grid)
            sin2_theta = similar(sum_sin2_theta)
            thetahat = uhat[slice_theta(pUsadel, pEnergy),ti,qi]
            for ne = 1:pEnergy.N_energy
                es_slice = (2*ne-1)*pUsadel.N_grid+1:2:(2*ne+1)*pUsadel.N_grid
                en_slice = (2*ne-1)*pUsadel.N_grid+2:2:(2*ne+1)*pUsadel.N_grid
                theta_s = use_spectral ?
                        chebyshev_values(thetahat[slice_theta_bot_ne(ne, pUsadel)], pUsadel.r2r_plan) : uhat[es_slice,ti,qi]
                theta_n = use_spectral ?
                        chebyshev_values(thetahat[slice_theta_top_ne(ne, pUsadel)], pUsadel.r2r_plan) : uhat[en_slice,ti,qi]
                sin2_theta[1:pUsadel.N_grid] = sin.(theta_s).^2 .* (pUsadel.ls/pUsadel.l)
                sin2_theta[pUsadel.N_grid+1:end] = sin.(theta_n).^2 .* (pUsadel.ln/pUsadel.l*pUsadel.Dr*pUsadel.Nr)
                # 1/n^2 interpolation
                nm = pEnergy.matsubara_freqs[ne] + 1
                dH = pEnergy.harmonic_numbers[2,ne+1] - pEnergy.harmonic_numbers[2,ne]
                sum_sin2_theta += sin2_theta.*(nm^2*dH)
            end
            # divide center point by 2 so we average contribution of the two overlapping gridpoints
            sum_sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
            sum_sin2_theta[1:pUsadel.N_grid] += sum_sin2_theta[pUsadel.N_grid+1:end]
            sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
            sin2_theta[1:pUsadel.N_grid] += sin2_theta[pUsadel.N_grid+1:end]
            if use_spectral
                # perform integration by transforming to coefficient space and using
                # analytic expression for integral of Chebyshev basis polynomials
                j = chebyshev_coeffs(q*t*(sum_sin2_theta[1:pUsadel.N_grid]), pUsadel.r2r_plan)
                current[qi,ti] = sum(int_Tk.*j)/2
                # calculate error
                j_err = chebyshev_coeffs(q*t*(sin2_theta[1:pUsadel.N_grid]), pUsadel.r2r_plan)
                error[qi,ti] = sum(int_Tk.*j_err)/2
            else
                current[qi,ti] = q*t*trapz(range(0,1,pUsadel.N_grid), sum_sin2_theta[1:pUsadel.N_grid])
                error[qi,ti] = q*t*trapz(range(0,1,pUsadel.N_grid), sin2_theta[1:pUsadel.N_grid])
            end
            current[qi,ti] *= 4*pi/(1.76^1.5)/1.491/(1-t)^1.5
            error[qi,ti] *= 4*pi/(1.76^1.5)/1.491/(1-t)^1.5
        end
    end
    return current, error
end
