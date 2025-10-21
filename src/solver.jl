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
    converged_list = Array{Bool}(undef, length(tlist))
    pStackupKL = StackupParameters(
        pStackup.layers,
        pStackup.gamma,
        1e9*ones(size(pStackup.gamma)),
        pStackup.jdir,
    )
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv_usadel, current_peak, converged
        current_peak = 0
        # generate initial guess
        uinit = generate_uinit(t, qlist[1], pSolver, pStackup)
        # create preconditioner
        if pSolver.pJFNK.matrix_free
            Jf_usadel = jf_approx(
                uinit,
                0.5*(qlist[end] + qlist[1]),
                t,
                pSolver.N_grid,
                pSolver,
                pStackup,
            )
            Tinv_usadel = lu(Jf_usadel)
        else
            Tinv_usadel = lu(sparse(1.0I, 2, 2))
        end
        for (qi, q) in enumerate(qlist)
            if (qi == 1)
                _, _, _, u_guess = newton(
                    (uguess) -> f_usadel(uguess, t, 0.0, pSolver, pStackupKL),
                    Tinv_usadel,
                    uinit,
                    pSolver.pJFNK,
                )
            else
                u_guess = u[:, ti, qi-1]
            end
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
                    (uguess) -> f_usadel(uguess, t, q_solve, pSolver, pStackup),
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
            current = abs(calculate_current(u[:, ti, qi], q, t, pSolver, pStackup))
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
                    error_msg = "did not converge for t = $(t), q = $(q)"
                    error_msg *= "gcr iter = $(gcr_iter[ti, qi])"
                    error_msg *= "newton err = $(newton_err[ti, qi])"
                    error(error_msg)
                end
                # finish progress bar so it finishes at 100%
                for i = (qi+1):length(qlist)
                    next!(progress)
                end
                break
            end
            if current > current_peak
                current_peak = current
            end
        end
        converged_list[ti] = converged
    end
    return u, reduce(&, converged_list), q_steps, gcr_iter, newton_err
end

"""
    function solve_theta_realaxis(
        order_param::Vector{Float64},
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        progress_bar::Bool,
    )::Tuple{Array{ComplexF64},Bool,Array{Array{Int}},Array{Array{Float64}}}

Solve Usadel equations in terms of real energies normalized to the gap energy
specified by `pSolver.energies`, over a list of reduced temperatures `tlist` and
gauge-invariant momenta `qlist`. Requires a solution ``\\Delta(x)`` that
gives the spatial dependence of the superconducting gap for the same
`tlist` and `qlist`. This can be determined with [solve\\_usadel\\_matsubara](@ref).

If `progress_bar` is `true`, then displays a progress bar.

Uses a Newton-Krylov method configured with `pSolver.pJFNK`.
If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.

The material configuration and geometry is specified with `pStackup`.

Returns array ``\\hat{u}`` (`uhat[:, ti, qi]` is the solution vector at reduced
temperature index `ti` and gauge-invariant momentum index `qi`), as well as
whether or not the solver converged. Also returns, for each `ti`, `qi` pair:
the number of GCR iterations for each Newton iteration and the relative error
in `uhat` for each Newton iteration.
"""
function solve_theta_realaxis(
    uhat_matsubara::Array{Float64},
    qtilde::Array{Float64},
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    progress_bar::Bool,
)::Tuple{Array{ComplexF64},Bool,Array{Array{Int}},Array{Array{Float64}}}
    # allocate solution
    u = zeros(
        ComplexF64,
        size_greens_func(pSolver, pStackup)*pStackup.num_layer,
        length(tlist),
        length(qlist),
    )
    N_order_param = Usadel.size_order_param(pSolver, pStackup)*pStackup.num_S
    # progress bar
    progress = Progress(
        length(qlist) * length(tlist) * pSolver.N_energy;
        dt = 0.1,
        showspeed = true,
        enabled = progress_bar,
    )
    ProgressMeter.ijulia_behavior(:clear)
    # solver stats
    gcr_iter = Array{Array{Int}}(undef, length(tlist), length(qlist), pSolver.N_energy)
    newton_err =
        Array{Array{Float64}}(undef, length(tlist), length(qlist), pSolver.N_energy)
    converged_list = Array{Bool}(undef, length(tlist))
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local Tinv, converged, greens_func_ne
        greens_func_ne =
            Vector{Float64}(undef, size_order_param(pSolver, pStackup)*pStackup.num_layer)
        uinit = generate_uinit_realaxis(uhat_matsubara[:, ti, 1], pSolver, pStackup)
        # create preconditioner
        Tinv =
            Array{SparseArrays.UMFPACK.UmfpackLU{ComplexF64,Int64}}(undef, pSolver.N_energy)
        if pSolver.pJFNK.matrix_free
            Jf_re = jf_approx_realaxis(
                uinit[(N_order_param+1):end],
                uhat_matsubara[1:N_order_param, ti, 1],
                0.5*(qlist[end] + qlist[1]),
                t,
                pSolver.N_grid,
                pSolver,
                pStackup,
            )
            for ne = 1:pSolver.N_energy
                if pStackup.jdir == :normal
                    slice_ne = union(
                        slice_theta(pSolver, pStackup)[slice_greens_func_energy(
                            pSolver,
                            pStackup,
                            ne,
                        )],
                        slice_chi(pSolver, pStackup)[slice_greens_func_energy(
                            pSolver,
                            pStackup,
                            ne,
                        )],
                    )
                else
                    slice_ne = slice_theta(pSolver, pStackup)[slice_greens_func_energy(
                        pSolver,
                        pStackup,
                        ne,
                    )]
                end
                # slice_ne will be unitsteprange, so we can just take the start and end
                slice_ne = (slice_ne[1]-N_order_param):(slice_ne[end]-N_order_param)
                Tinv[ne] = lu(Jf_re[slice_ne, slice_ne])
                #Tinv[ne] = lu(sparse((1.0+0im)I, slice_ne[end] - slice_ne[1] + 1, slice_ne[end] - slice_ne[1] + 1))
            end
        end
        for (qi, q) in enumerate(qlist)
            converged = false
            delta_qi = uhat_matsubara[1:N_order_param, ti, qi]
            u_guess = qi == 1 ? uinit[(N_order_param+1):end] : u[:, ti, qi-1]
            for ne = 1:pSolver.N_energy
                if pStackup.jdir == :normal
                    slice_ne = union(
                        slice_theta(pSolver, pStackup)[slice_greens_func_energy(
                            pSolver,
                            pStackup,
                            ne,
                        )],
                        slice_chi(pSolver, pStackup)[slice_greens_func_energy(
                            pSolver,
                            pStackup,
                            ne,
                        )],
                    )
                else
                    slice_ne = slice_theta(pSolver, pStackup)[slice_greens_func_energy(
                        pSolver,
                        pStackup,
                        ne,
                    )]
                end
                # slice_ne will be unitsteprange, so we can just take the start and end
                slice_ne = (slice_ne[1]-N_order_param):(slice_ne[end]-N_order_param)
                converged,
                gcr_iter[ti, qi, ne],
                newton_err[ti, qi, ne],
                u[slice_ne, ti, qi] = newton(
                    (uguess) -> f_usadel_realaxis(
                        uguess,
                        delta_qi,
                        ne,
                        t,
                        q,
                        qtilde[:, ti, qi],
                        pSolver,
                        pStackup,
                    ),
                    Tinv[ne],
                    #u_guess[slice_ne],
                    uinit[(N_order_param+1):end][slice_ne],
                    pSolver.pJFNK,
                )
                next!(
                    progress;
                    showvalues = [
                        (:t, t),
                        (:q, q),
                        (:E, round(pSolver.energies[ne], sigdigits = 3)),
                        (:gcr_iter, gcr_iter[ti, qi, ne]),
                        (:newton_err, round.(newton_err[ti, qi, ne], sigdigits = 3)),
                    ],
                )
                if (!converged)
                    error_msg = "did not converge for E = $(pSolver.energies[ne]), q = $(q), t = $(t)"
                    error_msg *= "gcr iter = $(gcr_iter[ti, qi, ne])"
                    error_msg *= "newton err = $(newton_err[ti, qi, ne])"
                    println(error_msg)
                    return u, reduce(&, converged_list), gcr_iter, newton_err
                    # error(error_msg)
                end
            end
        end
        converged_list[ti] = converged
    end
    return u, reduce(&, converged_list), gcr_iter, newton_err
end
