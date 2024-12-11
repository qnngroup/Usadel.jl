"""
    function init_matsubara(
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Generates initial guess ``\\hat{u}`` for Matsubara/imaginary frequency
formulation of equations, assuming a reduced temperature ``t = T/T_c``. Assumes
uniform spatial distribution of ``\\Theta(\\omega)``, ``Z = 1`` and ``\\phi``,
and assumes ``\\Delta = \\phi/Z`` follows the BCS temperature fit
``\\Delta(T) = 1.764 \\tanh(1.74\\sqrt{T_c/T - 1})``.

If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.
"""
function init_matsubara(
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    N_g = pSolver.N_grid
    N_e = pSolver.N_matsubara
    z = ones(pSolver.N_grid, pSolver.N_matsubara, pStackup.N_S)
    phi = 1.764 * tanh(1.74 * sqrt(1 / t - 1)) .* z
    theta = (pi / 4) .* ones(pSolver.N_grid, pSolver.N_matsubara, pStackup.N_layer)
    return generate_uhat!(theta, z, phi, pSolver, pStackup)
end

"""
    function preconditioner(
        t::Float64,
        q::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::SparseMatrixCSC{<:Number,Int}

Generates sparsified Jacobian for a single Matsubara frequency, based on largest
values of finite-difference Jacobian calculated for state ``\\hat{u}`` generated
by [init_matsubara](@ref) at reduced temperature ``t`` and gauge-invariant
superfluid momentum ``q``. `pSolver.pJFNK.Jf_threshold` is used to determine
"largness" of Jacobian values, and `pSolver.pJFNK.Jf_fd` is used to determine
the step size used for the finite-difference Jacobian.
"""
function preconditioner(
    t::Float64,
    q::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::SparseMatrixCSC{<:Number,Int}
    pSolverSmall =
        SolverParameters(pSolver.N_grid, 1, pSolver.pJFNK, pSolver.use_spectral, false)

    u_init = init_matsubara(t, pSolverSmall, pStackup)
    Jf = Jacobian_FD(
        (uh_t) -> f_usadel(uh_t, q, t, pSolverSmall, pStackup),
        u_init,
        pSolver.pJFNK.Jf_fd,
    )

    Jf_sparse = spzeros(size_u(pSolver, pStackup), size_u(pSolver, pStackup))

    N_theta_small = size_theta(pSolverSmall, pStackup)
    N_order_small = size_order(pSolverSmall, pStackup)
    N_theta = size_theta(pSolver, pStackup)
    N_order = size_order(pSolver, pStackup)

    small_slices = [
        1:N_theta_small,
        N_theta_small+1:N_theta_small+N_order_small,
        N_theta_small+N_order_small+1:N_theta_small+2*N_order_small,
    ]
    full_slices =
        [1:N_theta, N_theta+1:N_theta+N_order, N_theta+N_order+1:N_theta+2*N_order]
    for output_block = 1:3
        for input_block = 1:3
            if (output_block != input_block) && (input_block > 1) && (output_block > 1)
                # f_z(phi) and f_phi(z) are zero
                continue
            end
            if (output_block == 2) && (input_block == 2)
                # f_z(z)
                kern = spdiagm(0 => (2 .* pSolver.matsubara_indices .- 1))
            elseif (output_block > 1) && (input_block == 1)
                # f_z(theta) and f_phi(theta)
                kern = spdiagm(0 => pSolver.matsubara_weights)
            elseif (output_block == 1) && (input_block == 2)
                # f_theta(z)
                # this should scale as omega_n, but omega_n^0.75 works better
                kern = spdiagm(0 => (2 .* pSolver.matsubara_indices .- 1) .^ 0.75)
            elseif (output_block == 1) && (input_block == 3)
                # f_theta(phi)
                # this should be ones, but omega_n works better
                kern = spdiagm(0 => (2 .* pSolver.matsubara_indices .- 1))
            else
                # f_theta(theta)
                kern = sparse(I, pSolver.N_matsubara, pSolver.N_matsubara)
            end
            Jf_sparse[full_slices[output_block], full_slices[input_block]] =
                kron(kern, Jf[small_slices[output_block], small_slices[input_block]])
        end
    end
    return Jf_sparse
end

"""
    usadel_jacobian(
        theta_jacobian::SparseMatrixCSC{<:Number,Int},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::SparseMatrixCSC{<:Number,Int}

Generates sparsified Jacobian for Usadel equations based on single-energy
Theta Jacobian (`theta_jacobian`).
"""
function usadel_jacobian(
    theta_jacobian::SparseMatrixCSC{<:Number,Int},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::SparseMatrixCSC{<:Number,Int}
    N_unknown = size_u(pSolver, pStackup)
    Jf_usadel = sparse(eltype(theta_jacobian), I, N_unknown, N_unknown)
    Jf_usadel[slice_theta(pSolver, pStackup), slice_theta(pSolver, pStackup)] = kron(
        sparse(eltype(theta_jacobian), I, pSolver.N_matsubara, pSolver.N_matsubara),
        theta_jacobian,
    )
    return Jf_usadel
end

"""
    function solve_usadel_matsubara(
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        max_q_steps::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        progress_bar::Bool,
    )::Tuple{Array{Float64},Bool,Array{Int},Array{Array{Int}},Array{Array{Float64}}}

Solve Matsubara formulation of Usadel equations self-consistently, given a list
of reduced temperatures `tlist` and gauge-invariant momenta `qlist`. Uses
adaptive `q`-stepping if convergence for a particular value of `q` in `qlist`
fails to converge. `max_q_steps` sets the maximum number of adaptive steps
for each value of `q` in `qlist`.

If `progress_bar` is `true`, then displays a progress bar.

Uses a Newton-Krylov method configured with `pSolver.pJFNK`.
If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.

The material configuration and geometry is specified with `pStackup`.

Returns array ``\\hat{u}`` (`uhat[:, ti, qi]` is the solution vector at reduced
temperature index `ti` and gauge-invariant momentum index `qi`), and whether
or not the solver converged. Also returns, for each `ti`, `qi` pair: the number
of adaptive `q` steps taken, the number of GCR iterations for each Newton
iteration, and the relative error in `uhat` for each Newton iteration.
"""
function solve_usadel_matsubara(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    max_q_steps::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    progress_bar::Bool,
)::Tuple{Array{Float64},Bool,Array{Int},Array{Array{Int}},Array{Array{Float64}}}
    # allocate solution
    u = zeros(Float64, size_u(pSolver, pStackup), length(tlist), length(qlist))
    # progress bar
    progress = Progress(
        length(qlist) * length(tlist);
        dt = 0.1,
        showspeed = true,
        enabled = progress_bar,
    )
    ProgressMeter.ijulia_behavior(:clear)
    # solver stats
    q_steps = Array{Int}(undef, length(tlist), length(qlist))
    gcr_iter = Array{Array{Int}}(undef, length(tlist), length(qlist))
    newton_err = Array{Array{Float64}}(undef, length(tlist), length(qlist))
    converged = false
    # Threads.@threads for ti = 1:length(tlist)
    # local uinit
    for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv_usadel, Tinv_theta, current_peak
        current_peak = 0
        # generate initial guess
        uinit = generate_uinit(t, pSolver, pStackup)
        # create preconditioner
        if pSolver.pJFNK.matrix_free
            Jf_theta = theta_jacobian(uinit, t, qlist[1], pSolver, pStackup)
            Jf_usadel = usadel_jacobian(Jf_theta, pSolver, pStackup)
            Tinv_usadel = lu(Jf_usadel)
            Tinv_theta = lu(
                Jf_usadel[slice_theta(pSolver, pStackup), slice_theta(pSolver, pStackup)],
            )
        else
            Tinv_usadel = lu(sparse(1.0I, 2, 2))
            Tinv_theta = lu(sparse(1.0I, 2, 2))
        end
        for (qi, q) in enumerate(qlist)
            u_guess = (qi == 1) ? uinit : u[:, ti, qi-1]
            converged = false
            if qi > 1
                dq = qlist[qi] - qlist[qi-1]
            else
                if length(qlist) > 1
                    dq = qlist[2] - qlist[1]
                else
                    dq = 0
                end
            end
            q_solve = q
            q_steps[ti, qi] = 0
            prev_converged = 0
            while (q_steps[ti, qi] < max_q_steps)
                converged, gcr_iter[ti, qi], newton_err[ti, qi], u[:, ti, qi] = newton(
                    (uguess) -> f_usadel(uguess, q_solve, t, pSolver, pStackup),
                    Tinv_usadel,
                    u_guess,
                    pSolver.pJFNK,
                )
                q_steps[ti, qi] += 1
                if converged
                    u_guess = u[:, ti, qi]
                    if q_solve == q
                        break
                    end
                    if prev_converged > 1
                        q_solve = min(q, q_solve + dq)
                        dq = min(qlist[2] - qlist[1], 2dq)
                    else
                        q_solve = min(q, q_solve + dq / 2)
                    end
                    prev_converged += 1
                else
                    prev_converged = 0
                    if qi == 1
                        # can't resolve by q-stepping
                        break
                    end
                    dq /= 2
                    q_solve = max(qlist[qi-1], q_solve - dq)
                end
            end
            # get current
            current = abs(
                calculate_current(u[:, ti, qi], q, t, pSolver, pStackup) / (1 - t^2)^1.5,
            )
            next!(
                progress;
                showvalues = [
                    (:t, t),
                    (:q, q),
                    (:q_steps, q_steps[ti, qi]),
                    (:gcr_iter, gcr_iter[ti, qi]),
                    (:newton_err, round.(newton_err[ti, qi], sigdigits = 3)),
                ],
            )
            if (!converged) || (current < current_peak / 1e3)
                if (!converged)
                    println("did not converge for t = $(t), q = $(q)")
                    println("gcr iter = $(gcr_iter[ti, qi])")
                    println("newton err = $(newton_err[ti, qi])")
                end
                # finish progress bar so it finishes at 100%
                for i = qi+1:length(qlist)
                    next!(progress)
                end
                break
            end
            if current > current_peak
                current_peak = current
            end
        end
    end
    return u, converged, q_steps, gcr_iter, newton_err
end

"""
    function calculate_current(
        uhat::Array{Float64},
        q::Float64,
        t::Float64,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Float64

Calculates out-of-plane current from a solution vector ``\\hat{u}`` at a
given reduced temperature ``t`` and gauge-invariant momentum ``q``.

If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.
"""
function calculate_current(
    uhat::Array{Float64},
    q::Float64,
    t::Float64,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Float64
    sin2_theta = zeros(pSolver.N_grid, pSolver.N_matsubara, pStackup.N_layer)
    theta_layer = zeros(pSolver.N_grid)
    total = zeros(pSolver.N_grid, pStackup.N_layer)
    thetahat = uhat[slice_theta(pSolver, pStackup)]
    for ne = 1:pSolver.N_matsubara
        for layer = 1:pStackup.N_layer
            theta_layer = thetahat[slice_theta_ne(pSolver, pStackup, ne)[slice_theta_layer(
                pSolver,
                layer,
            )]]
            if (pSolver.use_spectral)
                chebyshev_values!(theta_layer, pSolver.dct_plan)
            end
            l = pStackup.l[layer] / pStackup.l_tot
            DrNr = pStackup.Dr[layer] * pStackup.Nr[layer]
            sin2_theta[:, ne, layer] = sin.(theta_layer) .^ 2 .* (l * DrNr)
        end
    end
    # compute sum
    for nx = 1:pSolver.N_grid
        total[nx, :] .= 0
        for ne = 1:pSolver.N_matsubara
            for layer = 1:pStackup.N_layer
                total[nx, layer] +=
                    pSolver.matsubara_weights[ne] * sin2_theta[nx, ne, layer]
            end
        end
    end
    for layer = 1:pStackup.N_layer-1
        # divide current at interfaces by 2 so we average contribution of the two overlapping gridpoints
        total[end, layer] /= 2
        total[1, layer+1] /= 2
    end
    sum_sin2_theta = sum(total, dims = 2)[:, 1]
    if pSolver.use_spectral
        # perform integration by transforming to coefficient space and using
        # analytic expression for integral of Chebyshev basis polynomials
        j = q * t * (sum_sin2_theta)
        chebyshev_coeffs!(j, pSolver.dct_plan)
        current = sum(pSolver.x_int_Tn .* j) / 2
    else
        current = q * t * trapz(range(0, 1, pSolver.N_grid), sum_sin2_theta)
    end
    # scale by zero-temperature depairing current
    current *= 4 * pi / (1.765^1.5) / 1.491
    return current
end

"""
    function calculate_current(
        uhat::Array{Float64},
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Array{Float64}

Calculates out-of-plane current for several solution vectors ``\\hat{u}`` at
reduced temperatures given by `tlist` and gauge-invariant momenta given by
`qlist`.

If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.
"""
function calculate_current(
    uhat::Array{Float64},
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Array{Float64}
    current = zeros(length(qlist), length(tlist))
    for (ti, t) in enumerate(tlist)
        for (qi, q) in enumerate(qlist)
            current[qi, ti] = calculate_current(uhat[:, ti, qi], q, t, pSolver, pStackup)
        end
    end
    return current
end
