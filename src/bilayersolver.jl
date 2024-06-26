# functions for actually solving the bilayer

function theta_preconditioner(
    uhat::Vector{<:Number},
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::SparseMatrixCSC{<:Number,Int}
    if pSolver.complex_theta
        pOneEnergy =
            SolverParameters(pSolver.N_grid, pSolver.pJFNK, [0.0], pSolver.use_spectral)
    else
        pOneEnergy =
            SolverParameters(pSolver.N_grid, 1, pSolver.pJFNK, pSolver.use_spectral)
    end
    Jf_theta = Jacobian_FD(
        (uh_t) -> f_theta(
            uh_t,
            uhat[slice_delta(pSolver, pBilayer)],
            q,
            t,
            pOneEnergy,
            pBilayer,
        ),
        uhat[slice_theta_ne(1, pSolver, pBilayer)],
        pSolver.pJFNK.Jf_fd,
    )
    Jf_theta_sparse =
        pSolver.pJFNK.Jf_threshold *
        sparse(eltype(uhat), I, 2 * pSolver.N_grid, 2 * pSolver.N_grid)
    for r = 1:2*pSolver.N_grid
        N = norm(Jf_theta[r, :], Inf)
        indices = findall(abs.(Jf_theta[r, :]) .> pSolver.pJFNK.Jf_threshold * N)
        Jf_theta_sparse[r, indices] = Jf_theta[r, indices]
    end
    return Jf_theta_sparse
end

function usadel_preconditioner(
    theta_preconditioner::SparseMatrixCSC{<:Number,Int},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::SparseMatrixCSC{<:Number,Int}
    N_unknown = size_u(pSolver, pBilayer)
    Jf_usadel = sparse(eltype(theta_preconditioner), I, N_unknown, N_unknown)
    Jf_usadel[slice_theta(pSolver, pBilayer), slice_theta(pSolver, pBilayer)] = kron(
        sparse(eltype(theta_preconditioner), I, pSolver.N_energy, pSolver.N_energy),
        theta_preconditioner,
    )
    return Jf_usadel
end

function solve_usadel_simultaneous(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
    progress_bar::Bool,
)::AbstractArray{<:Number}
    # allocate solution
    u = zeros(Float64, size_u(pSolver, pBilayer), length(tlist), length(qlist))
    # progress bar
    progress = Progress(length(qlist) * length(tlist); dt = 0.1, showspeed = true)
    ProgressMeter.ijulia_behavior(:clear)
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv_usadel, T_theta
        for (qi, q) in enumerate(qlist)
            if (qi == 1)
                # generate initial guess
                # ones for delta, zeros for theta
                N_theta = pSolver.N_grid * pSolver.N_energy
                N_delta = pSolver.N_grid
                uinit = generate_uhat!(
                    ones(N_theta),
                    ones(N_theta),
                    ones(N_delta),
                    ones(N_delta),
                    pSolver,
                    pBilayer,
                )
                u[:, ti, qi] = uinit
                # create preconditioner
                if pSolver.pJFNK.matrix_free
                    T_theta = theta_preconditioner(uinit, t, q, pSolver, pBilayer)
                    T_usadel = usadel_preconditioner(T_theta, pSolver, pBilayer)
                    Tinv_usadel = lu(T_usadel)
                end
            else
                # use previous solution to improve iterative solver convergence
                u[:, ti, qi] = u[:, ti, qi-1]
            end
            gcr_max_iter = 0
            newton_iter = 0
            gcr_max_iter, newton_err, u[:, ti, qi] = Newton(
                (uguess) -> f_usadel(uguess, q, t, pSolver, pBilayer),
                Tinv_usadel,
                u[:, ti, qi],
                pSolver.pJFNK,
            )
            newton_iter = length(newton_err)
            if (progress_bar)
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
    return u
end

function solve_theta_complex_theta(
    delta::AbstractArray{Float64},
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::AbstractArray{<:Number}
    # preallocate solution
    size_theta = 2 * pSolver.N_energy * pSolver.N_grid
    u = zeros(ComplexF64, size_theta, length(tlist), length(qlist))
    # initial guess: ones for delta, zeros for theta
    N_theta = pSolver.N_grid * pSolver.N_energy
    N_delta = pSolver.N_grid
    uinit = generate_uhat!(
        ones(N_theta),
        ones(N_theta),
        ones(N_delta),
        ones(N_delta),
        pSolver,
        pBilayer,
    )[slice_theta(pSolver, pBilayer)]
    # create preconditioner
    local Tinv_theta
    if pSolver.pJFNK.matrix_free
        T_theta = theta_preconditioner(uinit, tlist[1], qlist[1], pSolver, pBilayer)
        Tinv_theta =
            lu(kron(sparse(ComplexF64, I, pSolver.N_energy, pSolver.N_energy), T_theta))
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
                (uguess) -> f_theta(uguess, delta, q, t, pSolver, pBilayer),
                Tinv_theta,
                u[:, ti, qi],
                pSolver.pJFNK,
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
    tlist::AbstractArray{<:Number},
    qlist::AbstractArray{<:Number},
    pSolver::SolverParameters,
    pBilayer::BilayerParameters,
)::Tuple{AbstractArray{<:Number},AbstractArray{<:Number}}
    current = zeros(length(qlist), length(tlist))
    error = zeros(length(qlist), length(tlist))
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            sum_sin2_theta = zeros(2 * pSolver.N_grid)
            sin2_theta = similar(sum_sin2_theta)
            thetahat = uhat[slice_theta(pSolver, pBilayer), ti, qi]
            for ne = 1:pSolver.N_energy
                for i = 1:2
                    theta = thetahat[slice_theta_ne(ne, pSolver, i)]
                    if (pSolver.use_spectral)
                        chebyshev_values!(theta, pSolver.x_dct_plan)
                    end
                    l = i == 1 ? pBilayer.ls / pBilayer.l : pBilayer.ln / pBilayer.l
                    DrNr = i == 1 ? 1 : pBilayer.Dr * pBilayer.Nr
                    sin2_theta[(i-1)*pSolver.N_grid+1:i*pSolver.N_grid] =
                        sin.(theta) .^ 2 .* (l * DrNr)
                end
                sum_sin2_theta += sin2_theta
            end
            # divide center point by 2 so we average contribution of the two overlapping gridpoints
            sum_sin2_theta[pSolver.N_grid:pSolver.N_grid+1] ./= 2
            sum_sin2_theta[1:pSolver.N_grid] += sum_sin2_theta[pSolver.N_grid+1:end]
            sin2_theta[pSolver.N_grid:pSolver.N_grid+1] ./= 2
            sin2_theta[1:pSolver.N_grid] += sin2_theta[pSolver.N_grid+1:end]
            if pSolver.use_spectral
                # perform integration by transforming to coefficient space and using
                # analytic expression for integral of Chebyshev basis polynomials
                j = q * t * (sum_sin2_theta[1:pSolver.N_grid])
                chebyshev_coeffs!(j, pSolver.x_dct_plan)
                current[qi, ti] = sum(pSolver.int_Tk .* j) / 2
                # calculate error
                j_err = q * t * (sin2_theta[1:pSolver.N_grid])
                chebyshev_coeffs!(j_err, pSolver.x_dct_plan)
                error[qi, ti] = sum(pSolver.int_Tk .* j_err) / 2
            else
                current[qi, ti] =
                    q *
                    t *
                    trapz(range(0, 1, pSolver.N_grid), sum_sin2_theta[1:pSolver.N_grid])
                error[qi, ti] =
                    q * t * trapz(range(0, 1, pSolver.N_grid), sin2_theta[1:pSolver.N_grid])
            end
            # scale by zero-temperature depairing current
            current[qi, ti] *= 4 * pi / (1.76^1.5) / 1.491
            error[qi, ti] *= 4 * pi / (1.76^1.5) / 1.491
        end
    end
    return current, error
end
