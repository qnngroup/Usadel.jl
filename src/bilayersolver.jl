# functions for actually solving the bilayer

function theta_preconditioner(
    uhat::Vector{<:Number},
    t::Float64,
    q::Float64,
    pSolver::JFNKParameters,
    pUsadel::BilayerParameters,
    pEnergy::EnergyParameters,
)::SparseMatrixCSC{<:Number,Int}
    pOneEnergy = EnergyParameters([0], [0.0], pEnergy.continuous_energy)
    Jf_theta = Jacobian_FD(
        (uh_t) -> f_theta(
            uh_t,
            uhat[slice_delta(pUsadel)],
            q,
            t,
            pUsadel,
            pSolver.use_spectral,
            pOneEnergy,
        ),
        uhat[slice_theta_ne(1, pUsadel)],
        pSolver.Jf_fd,
    )
    Jf_theta_sparse =
        pSolver.Jf_threshold *
        sparse(eltype(uhat), I, 2 * pUsadel.N_grid, 2 * pUsadel.N_grid)
    for r = 1:2*pUsadel.N_grid
        N = norm(Jf_theta[r, :], Inf)
        indices = findall(abs.(Jf_theta[r, :]) .> pSolver.Jf_threshold * N)
        Jf_theta_sparse[r, indices] = Jf_theta[r, indices]
    end
    return Jf_theta_sparse
end

function usadel_preconditioner(
    theta_preconditioner::SparseMatrixCSC{<:Number,Int},
    pUsadel::BilayerParameters,
    pEnergy::EnergyParameters,
)::SparseMatrixCSC{<:Number,Int}
    N_unknown = size_u(pUsadel, pEnergy)
    Jf_usadel = sparse(eltype(theta_preconditioner), I, N_unknown, N_unknown)
    Jf_usadel[slice_theta(pUsadel, pEnergy), slice_theta(pUsadel, pEnergy)] = kron(
        sparse(eltype(theta_preconditioner), I, pEnergy.N_energy, pEnergy.N_energy),
        theta_preconditioner,
    )
    return Jf_usadel
end


function solve_usadel_simultaneous(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::JFNKParameters,
    pUsadel::BilayerParameters,
    theta_rel_tol::Float64,
    theta_end_tol::Float64,
    progress_bar::Bool,
)::Tuple{AbstractArray{<:Number},AbstractArray{Int},AbstractArray{Int}}
    initial_energies = construct_energies(10, 256, 16)
    return solve_usadel_simultaneous(
        tlist,
        qlist,
        pSolver,
        pUsadel,
        theta_rel_tol,
        theta_end_tol,
        true,
        initial_energies,
        progress_bar,
    )
end

function solve_usadel_simultaneous(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::JFNKParameters,
    pUsadel::BilayerParameters,
    energies::Vector{Int},
    progress_bar::Bool,
)::Tuple{AbstractArray{<:Number},AbstractArray{Int},AbstractArray{Int}}
    return solve_usadel_simultaneous(
        tlist,
        qlist,
        pSolver,
        pUsadel,
        0.0,
        0.0,
        false,
        energies,
        progress_bar,
    )
end

function solve_usadel_simultaneous(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::JFNKParameters,
    pUsadel::BilayerParameters,
    theta_rel_tol::Float64,
    theta_end_tol::Float64,
    adaptive_energy::Bool,
    initial_energies::Vector{Int},
    progress_bar::Bool,
)::Tuple{AbstractArray{<:Number},AbstractArray{Int},AbstractArray{Int}}
    # allocate solution
    size_u_max =
        (pUsadel.ss ? 0 : -pUsadel.N_grid) + (2 * pUsadel.N_energy_max + 2) * pUsadel.N_grid
    u = zeros(Float64, size_u_max, length(tlist), length(qlist))
    # since number of energies (and specific energies) are variable,
    # save what was used for each iteration
    matsubara_freqs = zeros(Int, pUsadel.N_energy_max, length(tlist), length(qlist))
    total_energies = zeros(Int, length(tlist), length(qlist))
    # progress bar
    progress = Progress(length(qlist) * length(tlist); dt = 0.1, showspeed = true)
    ProgressMeter.ijulia_behavior(:clear)
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local pEnergy, Tinv_usadel, T_theta, energies
        theta = zeros(pUsadel.N_grid)
        for (qi, q) in enumerate(qlist)
            if (qi == 1)
                # start with initial guess for number and spacing of energies
                energies = initial_energies
                # track initial energy info
                total_energies[ti, qi] = length(energies)
                matsubara_freqs[1:total_energies[ti, qi], 1, 1] = energies
                pEnergy = EnergyParameters(energies, [0.0], false)
                # generate initial guess
                # ones for delta, zeros for theta
                size_uinit = size_u(pUsadel, pEnergy)
                N_theta = pUsadel.N_grid * pEnergy.N_energy
                N_delta = pUsadel.N_grid
                uinit = generate_uhat!(
                    ones(N_theta),
                    ones(N_theta),
                    ones(N_delta),
                    ones(N_delta),
                    pUsadel,
                    pEnergy,
                    pSolver.use_spectral,
                )
                u[1:size_uinit, ti, qi] = uinit
                # create preconditioner
                if pSolver.matrix_free
                    T_theta = theta_preconditioner(uinit, t, q, pSolver, pUsadel, pEnergy)
                    T_usadel = usadel_preconditioner(T_theta, pUsadel, pEnergy)
                    Tinv_usadel = lu(T_usadel)
                end
            else
                # use previous solution to improve iterative solver convergence
                u[:, ti, qi] = u[:, ti, qi-1]
            end
            # adaptively change the matsubara frequency interpolation
            converged = false
            gcr_max_iter = 0
            newton_iter = 0
            while (pEnergy.N_energy <= pUsadel.N_energy_max) && (!converged)
                gcr_max_iter, newton_err, u[1:size_u(pUsadel, pEnergy), ti, qi] = Newton(
                    (uguess) ->
                        f_usadel(uguess, q, t, pUsadel, pSolver.use_spectral, pEnergy),
                    Tinv_usadel,
                    u[1:size_u(pUsadel, pEnergy), ti, qi],
                    pSolver,
                )
                newton_iter = length(newton_err)
                if (!adaptive_energy)
                    converged = true
                    # save energy info
                    total_energies[ti, qi] = length(energies)
                    matsubara_freqs[1:total_energies[ti, qi], ti, qi] = energies
                    break
                end
                thetahat = u[slice_theta(pUsadel, pEnergy), ti, qi]
                N_mid = pEnergy.N_unitspaced_energy
                theta = thetahat[slice_theta_ne(N_mid, pUsadel, 1)]
                theta_p = thetahat[slice_theta_ne(N_mid - 1, pUsadel, 1)]
                if pSolver.use_spectral
                    chebyshev_values!(theta, pUsadel.r2r_plan)
                    chebyshev_values!(theta_p, pUsadel.r2r_plan)
                    reverse!(theta)
                    reverse!(theta_p)
                else
                end
                midpoint_match =
                    abs(sin(theta[1]) - sin(theta_p[1]) * (N_mid - 1) / N_mid) /
                    abs(sin(theta[1]))
                if midpoint_match < theta_rel_tol
                    thetahat_end = thetahat[slice_theta_ne(pEnergy.N_energy, pUsadel, 1)]
                    if pSolver.use_spectral
                        chebyshev_values!(thetahat_end, pUsadel.r2r_plan)
                        reverse!(thetahat_end)
                    end
                    if theta_end_tol > thetahat_end[1]
                        converged = true
                    else
                        # if theta at high energies isn't sufficiently small,
                        # then increase number of energies and try again
                        N_mid_new = N_mid
                        N_new = clamp(
                            Int(round(N_mid + 1.1 * (pEnergy.N_energy - N_mid))),
                            1,
                            pUsadel.N_energy_max,
                        )
                        n_end_new = Int(round(1.5 * pEnergy.matsubara_freqs[end]))
                    end
                else
                    # if theta doesn't follow 1/n behavior at N_unitspaced_energy
                    # then increase N_unitspaced_energy
                    N_mid_new = clamp(
                        Int(round(1.2 * N_mid)),
                        1,
                        pUsadel.N_energy_max - (pEnergy.N_energy - N_mid),
                    )
                    N_new = pEnergy.N_energy + (N_mid_new - N_mid)
                    n_end_new = pEnergy.matsubara_freqs[end]
                end
                if (!converged)
                    convergence_failure = pEnergy.N_energy == pUsadel.N_energy_max
                    energies = construct_energies(N_mid_new, n_end_new, N_new)
                    # update energies
                    total_energies[ti, qi] = length(energies)
                    matsubara_freqs[1:total_energies[ti, qi], ti, qi] = energies
                    pEnergy = EnergyParameters(energies, [0.0], false)
                    # update Jacobian
                    if pSolver.matrix_free
                        Tinv_usadel = lu(usadel_preconditioner(T_theta, pUsadel, pEnergy))
                    end
                    if (convergence_failure)
                        break
                    end
                else
                    total_energies[ti, qi] = length(energies)
                    matsubara_freqs[1:total_energies[ti, qi], ti, qi] = energies
                end
            end
            if (!converged)
                println("WARNING did not converge: [q=$(q), t=$(t)]")
            end
            if (progress_bar)
                if (adaptive_energy)
                    next!(
                        progress;
                        showvalues = [
                            (:gcr_max_iter, gcr_max_iter),
                            (:newton_iter, newton_iter),
                            (:N_mid, pEnergy.N_unitspaced_energy),
                            (:N_energy, pEnergy.N_energy),
                        ],
                    )
                else
                    next!(
                        progress;
                        showvalues = [
                            (:gcr_max_iter, gcr_max_iter),
                            (:newton_iter, newton_iter),
                        ],
                    )
                end
            end
        end
    end
    return u, matsubara_freqs, total_energies
end

function solve_theta_continuous_energy(
    delta::AbstractArray{Float64},
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    Elist::AbstractArray{Float64},
    pSolver::JFNKParameters,
    pUsadel::BilayerParameters,
)::AbstractArray{<:Number}
    pEnergy = EnergyParameters([0], Elist, true)
    # preallocate solution
    size_u = 2 * length(Elist) * pUsadel.N_grid
    u = zeros(ComplexF64, size_u, length(tlist), length(qlist))
    # initial guess: ones for delta, zeros for theta
    N_theta = pUsadel.N_grid * pEnergy.N_energy
    N_delta = pUsadel.N_grid
    uinit = generate_uhat!(
        ones(N_theta),
        ones(N_theta),
        ones(N_delta),
        ones(N_delta),
        pUsadel,
        pEnergy,
        pSolver.use_spectral,
    )[slice_theta(pUsadel, pEnergy)]
    # create preconditioner
    local Tinv_theta
    if pSolver.matrix_free
        T_theta = theta_preconditioner(uinit, tlist[1], qlist[1], pSolver, pUsadel, pEnergy)
        Tinv_theta =
            lu(kron(sparse(ComplexF64, I, pEnergy.N_energy, pEnergy.N_energy), T_theta))
    end
    # progress bar
    progress = Progress(length(qlist) * length(tlist); dt = 0.1, showspeed = true)
    ProgressMeter.ijulia_behavior(:clear)
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        for (qi, q) in enumerate(qlist)
            if (qi == 1)
                u[:, ti, qi] = uinit
            else
                # use previous solution to improve iterative solver convergence
                u[:, ti, qi] = u[:, ti, qi-1]
            end
            gcr_max_iter, newton_err, u[:, ti, qi] = Newton(
                (uguess) -> f_theta(
                    uguess,
                    delta,
                    q,
                    t,
                    pUsadel,
                    pSolver.use_spectral,
                    pEnergy,
                ),
                Tinv_theta,
                u[:, ti, qi],
                pSolver,
            )
            newton_iter = length(newton_err)
            flush(stdout)
            next!(
                progress;
                showvalues = [(:gcr_max_iter, gcr_max_iter), (:newton_iter, newton_iter)],
            )
            flush(stdout)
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
    use_spectral::Bool,
)::Tuple{AbstractArray{<:Number},AbstractArray{<:Number}}
    current = zeros(length(qlist), length(tlist))
    error = zeros(length(qlist), length(tlist))
    # integral of kth chebyshev T polynomial
    int_Tk = (1 .+ (-1) .^ (0:pUsadel.N_grid-1)) ./ (1 .- (0:pUsadel.N_grid-1) .^ 2)
    int_Tk[2] = 0
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            pEnergy = EnergyParameters(
                matsubara_freqs[1:total_energies[ti, qi], ti, qi],
                [0.0],
                false,
            )
            sum_sin2_theta = zeros(2 * pUsadel.N_grid)
            sin2_theta = similar(sum_sin2_theta)
            thetahat = uhat[slice_theta(pUsadel, pEnergy), ti, qi]
            for ne = 1:pEnergy.N_energy
                for i = 1:2
                    theta = thetahat[slice_theta_ne(ne, pUsadel, i)]
                    if (use_spectral)
                        chebyshev_values!(theta, pUsadel.r2r_plan)
                    end
                    l = i == 1 ? pUsadel.ls / pUsadel.l : pUsadel.ln / pUsadel.l
                    DrNr = i == 1 ? 1 : pUsadel.Dr * pUsadel.Nr
                    sin2_theta[(i-1)*pUsadel.N_grid+1:i*pUsadel.N_grid] =
                        sin.(theta) .^ 2 .* (l * DrNr)
                end
                # 1/n^2 interpolation
                nm = pEnergy.matsubara_freqs[ne] + 1
                dH = pEnergy.harmonic_numbers[2, ne+1] - pEnergy.harmonic_numbers[2, ne]
                sum_sin2_theta += sin2_theta .* (nm^2 * dH)
            end
            # divide center point by 2 so we average contribution of the two overlapping gridpoints
            sum_sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
            sum_sin2_theta[1:pUsadel.N_grid] += sum_sin2_theta[pUsadel.N_grid+1:end]
            sin2_theta[pUsadel.N_grid:pUsadel.N_grid+1] ./= 2
            sin2_theta[1:pUsadel.N_grid] += sin2_theta[pUsadel.N_grid+1:end]
            if use_spectral
                # perform integration by transforming to coefficient space and using
                # analytic expression for integral of Chebyshev basis polynomials
                j = q * t * (sum_sin2_theta[1:pUsadel.N_grid])
                chebyshev_coeffs!(j, pUsadel.r2r_plan)
                current[qi, ti] = sum(int_Tk .* j) / 2
                # calculate error
                j_err = q * t * (sin2_theta[1:pUsadel.N_grid])
                chebyshev_coeffs!(j_err, pUsadel.r2r_plan)
                error[qi, ti] = sum(int_Tk .* j_err) / 2
            else
                current[qi, ti] =
                    q *
                    t *
                    trapz(range(0, 1, pUsadel.N_grid), sum_sin2_theta[1:pUsadel.N_grid])
                error[qi, ti] =
                    q * t * trapz(range(0, 1, pUsadel.N_grid), sin2_theta[1:pUsadel.N_grid])
            end
            # scale by zero-temperature depairing current
            current[qi, ti] *= 4 * pi / (1.76^1.5) / 1.491
            error[qi, ti] *= 4 * pi / (1.76^1.5) / 1.491
        end
    end
    return current, error
end
