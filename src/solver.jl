# Usadel.jl
# Copyright (C) 2025  Reed Foster
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
    function solve_usadel_matsubara(
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        max_q_steps::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        progress_bar::Bool;
        allow_unconverged::Bool = false,
        suppress_warning::Bool = false,
        skip_qstepping::Bool = false,
        skip_preconditioner_update::Bool = false,
    )::Tuple{Array{Float64},Array{Float64},Bool,Array{Int},Array{Array{Int}},Array{Array{Float64}}}

Solve Matsubara formulation of Usadel equations self-consistently, given a list
of reduced temperatures `tlist` and gauge-invariant momenta `qlist`. Uses
adaptive `q`-stepping if convergence for a particular value of `q` in `qlist`
fails to converge. `max_q_steps` sets the maximum number of adaptive steps
for each value of `q` in `qlist`.

If `progress_bar` is `true`, then displays a progress bar.
If `allow_unconverged` is `true`, then doesn't error when the iterative
method fails to converge and instead returns the result, printing a warning
that the result is unconverged.
If `suppress_warning` is also `true` in addition to `allow_unconverged`, then
the warning will be suppressed.
It is strongly recommended to never set `allow_unconverged` to `true` unless
you are benchmarking different solver methods.
`skip_qstepping` will skip the q-stepping algorithm that attempts to solve by
taking smaller incremental steps in q; it should be left to `false` unless benchmarking.
`skip_preconditioner_update` will skip the preconditioner update step in the q-stepping
algorithm.

Uses a Newton-Krylov method configured with `pSolver.pJFNK`.
If `pSolver.use_spectral` is `true`, then ``\\hat{u}`` and ``u`` are related
through Chebyshev transforms. If `false`, then ``\\hat{u} = u``.

The material configuration and geometry is specified with `pStackup`.

Returns array ``\\hat{u}`` (`uhat[:, ti, qi]` is the solution vector at reduced
temperature index `ti` and gauge-invariant momentum index `qi`), ``\\tilde q``
(`qtilde[:, ti, qi]` is the phase gradient for each layer of the structure at
temperature `ti` and gauge-invariant momentum index `qi`.
`qtilde[1, ti, qi] = qlist[qi]`), and whether or not the solver converged.
Also returns, for each `ti`, `qi` pair: the number of adaptive `q` steps taken,
the number of GCR iterations for each Newton iteration, and the relative error
in `uhat` for each Newton iteration.
"""
function solve_usadel_matsubara(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    max_q_steps::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    progress_bar::Bool;
    allow_unconverged::Bool = false,
    suppress_warning::Bool = false,
    skip_qstepping::Bool = false,
    skip_preconditioner_update::Bool = false,
)::Tuple{
    Array{Float64},
    Array{Float64},
    Bool,
    Array{Int},
    Array{Array{Int}},
    Array{Array{Float64}},
}
    # allocate solution
    u = zeros(Float64, size_u(pSolver, pStackup), length(tlist), length(qlist))
    # allocate q_tilde (needed as input to real-axis solver)
    qtilde = Array{Float64}(undef, pStackup.num_layer, length(tlist), length(qlist))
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
    # Check that stackup is solvable with solver configuration.
    # NB we don't need to do this for solve_usadel_realaxis, since
    # that method requires as input the solution from this method.
    if any(isinf.(pStackup.l)) & (!pSolver.use_spectral)
        error("Cannot model infinite-thickness structures with finite-difference method")
    end
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local converged
        current_peak = 0
        # generate initial guess
        uinit = generate_uinit(t, qlist[1], pSolver, pStackup)
        # create preconditioner
        if pSolver.pJFNK.matrix_free
            qtilde_init = get_qtilde(uinit, qlist[1], pSolver, pStackup)
            Jf_usadel = jf_approx(uinit, qtilde_init, t, qlist[1], 2, pSolver, pStackup)
            preconditioner_usadel = make_preconditioner(Jf_usadel, pSolver, pStackup)
        else
            preconditioner_usadel = (output, input) -> output = input
        end
        for (qi, q) in enumerate(qlist)
            if (qi == 1)
                uguess = uinit
            else
                uguess = u[:, ti, qi-1]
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
            done = false
            while (q_steps[ti, qi] < max_q_steps)
                converged, gcr_iter[ti, qi], newton_err[ti, qi], u[:, ti, qi] = newton(
                    (uh_t) -> f_usadel(uh_t, t, q_solve, pSolver, pStackup),
                    preconditioner_usadel,
                    uguess,
                    pSolver.pJFNK,
                )
                q_steps[ti, qi] += 1
                if converged
                    uguess = u[:, ti, qi]
                    if q_solve == q
                        done = true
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
                    if skip_qstepping
                        break
                    end
                    if (qi == 1)
                        if (q_solve != 0) & (q_steps[ti, qi] < 2)
                            # try solving for q == 0
                            _, _, _, uguess = newton(
                                (uh_t) -> f_usadel(uh_t, t, 0.0, pSolver, pStackup),
                                preconditioner_usadel,
                                uinit,
                                pSolver.pJFNK,
                            )
                        else
                            # can't resolve by q-stepping
                            break
                        end
                    else
                        # update preconditioner
                        if (pSolver.pJFNK.matrix_free && (!skip_preconditioner_update))
                            qtilde_guess = get_qtilde(uguess, q_solve, pSolver, pStackup)
                            Jf_usadel = jf_approx(
                                uguess,
                                qtilde_guess,
                                t,
                                q_solve,
                                2,
                                pSolver,
                                pStackup,
                            )
                            preconditioner_usadel =
                                make_preconditioner(Jf_usadel, pSolver, pStackup)
                        end
                        prev_converged = 0
                        dq /= 2
                        q_solve = max(qlist[qi-1], q_solve - dq)
                    end
                end
            end
            converged = converged & done
            # get current
            current = abs(calculate_current_inplane(u[:, ti, qi], t, q, pSolver, pStackup))
            next!(
                progress;
                showvalues = [
                    (:t, round(t, sigdigits = 3)),
                    (:q, round(q, sigdigits = 3)),
                    (:q_steps, q_steps[ti, qi]),
                    (:gcr_iter, gcr_iter[ti, qi]),
                    (:newton_err, round.(newton_err[ti, qi], sigdigits = 3)),
                ],
            )
            if (!converged) || (current < current_peak / 1e3)
                if (!converged)
                    u[:, ti, qi] = zeros(size_u(pSolver, pStackup))
                    qtilde[:, ti, qi] = get_qtilde(u[:, ti, qi], q, pSolver, pStackup)
                    error_msg = "did not converge for t = $(t), q = $(q), "
                    error_msg *= "q_steps = $(q_steps[ti, qi]) (at q = $(round(q_solve, sigdigits=3))), "
                    error_msg *= "gcr iter = $(gcr_iter[ti, qi]), "
                    error_msg *= "newton err = $(newton_err[ti, qi])"
                    if allow_unconverged
                        if !suppress_warning
                            println(error_msg)
                        end
                        return u, qtilde, false, q_steps, gcr_iter, newton_err
                    else
                        error(error_msg)
                    end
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
            qtilde[:, ti, qi] = get_qtilde(u[:, ti, qi], q, pSolver, pStackup)
        end
        converged_list[ti] = converged
    end
    return u, qtilde, reduce(&, converged_list), q_steps, gcr_iter, newton_err
end

"""
    function solve_usadel_realaxis(
        uhat_matsubara::Array{Float64},
        qtilde::Array{Float64},
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        max_E_steps::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        progress_bar::Bool;
        allow_unconverged::Bool = false,
    )::Tuple{Array{ComplexF64},Bool,Array{Int},Array{Array{Int}},Array{Array{Float64}}}

Solve Usadel equations in terms of real energies normalized to the gap energy
specified by `pSolver.energies`, over a list of reduced temperatures `tlist` and
gauge-invariant momenta `qlist`. Requires a solution ``\\Delta(x)`` that
gives the spatial dependence of the superconducting gap for the same
`tlist` and `qlist`. This can be determined with [`solve_usadel_matsubara`](@ref).
Uses adaptive `ne`-stepping to handle singularities.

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
function solve_usadel_realaxis(
    uhat_matsubara::Array{Float64},
    qtilde::Array{Float64},
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    max_E_steps::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    progress_bar::Bool;
    allow_unconverged::Bool = false,
)::Tuple{Array{ComplexF64},Bool,Array{Int},Array{Array{Int}},Array{Array{Float64}}}
    # allocate solution
    u = zeros(ComplexF64, size_u(pSolver, pStackup), length(tlist), length(qlist))
    N_order_param = size_order_param(pSolver, pStackup) * pStackup.num_S
    # progress bar
    progress = Progress(
        length(qlist) * length(tlist) * pSolver.N_energy;
        dt = 0.1,
        showspeed = true,
        enabled = progress_bar,
    )
    ProgressMeter.ijulia_behavior(:clear)
    # solver stats
    E_steps = Array{Int}(undef, length(tlist), length(qlist), pSolver.N_energy)
    gcr_iter = Array{Array{Int}}(undef, length(tlist), length(qlist), pSolver.N_energy)
    newton_err =
        Array{Array{Float64}}(undef, length(tlist), length(qlist), pSolver.N_energy)
    converged_list = Array{Bool}(undef, length(tlist))
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local converged
        for (qi, q) in enumerate(qlist)
            converged = false
            uinit = generate_uinit_realaxis(uhat_matsubara[:, ti, qi], pSolver, pStackup)
            u[1:N_order_param, ti, qi] = uhat_matsubara[1:N_order_param, ti, qi]
            uguess = uinit[(N_order_param+1):end]
            if qi > 1
                uguess = 0.5 * (uguess .+ u[(N_order_param+1):end, ti, qi-1])
            end
            local slice_u_prev
            for ne = 1:pSolver.N_energy
                slice_g_ne = slice_greens_func_energy(pSolver, pStackup, ne)
                slice_u = slice_theta(pSolver, pStackup)[slice_g_ne]
                if pStackup.jdir == :normal
                    slice_u = sort(union(slice_u, slice_chi(pSolver, pStackup)[slice_g_ne]))
                end
                # shift by N_order_param so that we're indexing into greens function vector
                # slice_u will be unitsteprange, so we can just take the start and end
                slice_ne = (slice_u[1]-N_order_param):(slice_u[end]-N_order_param)
                uguess_ne =
                    ne == 1 ? uguess[slice_ne] :
                    0.5 * (uguess[slice_ne] .+ u[slice_u_prev, ti, qi])
                slice_u_prev = slice_u
                converged = false
                if ne > 1
                    dE = pSolver.energies[ne] - pSolver.energies[ne-1]
                else
                    dE = 0
                end
                E_solve = pSolver.energies[ne]
                E_steps[ti, qi, ne] = 0
                prev_converged = 0
                done = false
                # do E-stepping
                while (E_steps[ti, qi, ne] < max_E_steps)
                    pSolver_ne = SolverParameters(pSolver, [E_solve])
                    # create preconditioner
                    if pSolver.pJFNK.matrix_free
                        Jf_re = jf_approx_realaxis(
                            uguess_ne,
                            uhat_matsubara[1:N_order_param, ti, qi],
                            qtilde[:, ti, qi],
                            t,
                            q,
                            2,
                            pSolver_ne,
                            pStackup,
                        )
                        lu_Jf_re = lu(Jf_re)
                        preconditioner_usadel =
                            (output, input) -> output[:] = lu_Jf_re \ input
                    else
                        preconditioner_usadel = (output, input) -> output = input
                    end
                    converged,
                    gcr_iter[ti, qi, ne],
                    newton_err[ti, qi, ne],
                    u[slice_u, ti, qi] = newton(
                        (uh_t) -> f_usadel_realaxis(
                            uh_t,
                            Float64.(u[1:N_order_param, ti, qi]),
                            t,
                            q,
                            qtilde[:, ti, qi],
                            pSolver_ne,
                            pStackup,
                        ),
                        preconditioner_usadel,
                        uguess_ne,
                        pSolver.pJFNK,
                    )
                    E_steps[ti, qi, ne] += 1
                    if converged
                        uguess_ne = u[slice_u, ti, qi]
                        if E_solve == pSolver.energies[ne]
                            done = true
                            break
                        end
                        if prev_converged > 1
                            E_solve = min(pSolver.energies[ne], E_solve + dE)
                            dE = min(pSolver.energies[2] - pSolver.energies[1], 2dE)
                        else
                            E_solve = min(pSolver.energies[ne], E_solve + dE / 2)
                        end
                        prev_converged += 1
                    else
                        # update preconditioner
                        if pSolver.pJFNK.matrix_free
                            Jf_re = jf_approx_realaxis(
                                uguess_ne,
                                uhat_matsubara[1:N_order_param, ti, qi],
                                qtilde[:, ti, qi],
                                t,
                                q,
                                2,
                                pSolver_ne,
                                pStackup,
                            )
                            lu_Jf_re = lu(Jf_re)
                            preconditioner_usadel =
                                (output, input) -> output[:] = lu_Jf_re \ input
                        end
                        prev_converged = 0
                        if ne == 1
                            # can't resolve by stepping
                            break
                        end
                        dE /= 2
                        E_solve = max(pSolver.energies[ne-1], E_solve - dE)
                    end
                end
                converged = converged & done
                next!(
                    progress;
                    showvalues = [
                        (:t, round(t, sigdigits = 3)),
                        (:q, round(q, sigdigits = 3)),
                        (:E, round(pSolver.energies[ne], sigdigits = 3)),
                        (:E_steps, E_steps[ti, qi, ne]),
                        (:gcr_iter, gcr_iter[ti, qi, ne]),
                        (:newton_err, round.(newton_err[ti, qi, ne], sigdigits = 3)),
                    ],
                )
                if (!converged)
                    u[:, ti, qi] = zeros(ComplexF64, size_u(pSolver, pStackup))
                    error_msg = "did not converge for E = $(round(pSolver.energies[ne], sigdigits=3)), q = $(q), t = $(t), "
                    error_msg *= "E_steps = $(E_steps[ti, qi, ne]) (at E = $(round(E_solve, sigdigits=3))), "
                    error_msg *= "gcr iter = $(gcr_iter[ti, qi, ne]), "
                    error_msg *= "newton err = $(newton_err[ti, qi, ne])"
                    if allow_unconverged
                        println(error_msg)
                        return u, false, E_steps, gcr_iter, newton_err
                    end
                    error(error_msg)
                end
            end
        end
        converged_list[ti] = converged
    end
    return u, reduce(&, converged_list), E_steps, gcr_iter, newton_err
end

"""
    function solve_usadel_matsubara_fixed_point(
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        max_fixed_point_iter::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        progress_bar::Bool;
        allow_unconverged::Bool = false,
        suppress_warning::Bool = false,
    )::Tuple{Array{Float64},Bool,Array{Array{Array{Int}}},Array{Array{Array{Float64}}}}

Solve Matsubara formulation of Usadel equations self-consistently with a fixed-point
iteration scheme. Used for comparing efficacy of fixed-point iteration to the
simultaneous Newton solve implemented by [`solve_usadel_matsubara`](@ref).

This method should not be used unless you are benchmarking different solver
methods as it is much slower and does not have any benefits over the simultaneous
solver implemented in [`solve_usadel_matsubara`](@ref).

If `allow_unconverged` is `true`, then doesn't error when the iterative
method fails to converge and instead returns the result, printing a warning
that the result is unconverged.
If `suppress_warning` is also `true` in addition to `allow_unconverged`, then
the warning will be suppressed.
It is strongly recommended to never set `allow_unconverged` to `true` unless
you are benchmarking different solver methods.

See also [`_f_usadel_theta`](@ref) and [`_f_usadel_delta`](@ref).
"""
function solve_usadel_matsubara_fixed_point(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    max_fixed_point_iter::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    progress_bar::Bool;
    allow_unconverged::Bool = false,
    suppress_warning::Bool = false,
)::Tuple{Array{Float64},Bool,Array{Array{Array{Int}}},Array{Array{Array{Float64}}}}
    # allocate solution
    u = zeros(Float64, size_u(pSolver, pStackup), length(tlist), length(qlist))
    N_order_param = Usadel.size_order_param(pSolver, pStackup) * pStackup.num_S
    # progress bar
    progress = Progress(
        length(qlist) * length(tlist);
        dt = 0.1,
        showspeed = true,
        enabled = progress_bar,
    )
    ProgressMeter.ijulia_behavior(:clear)
    # solver stats
    gcr_iter = Array{Array{Array{Int}}}(undef, length(tlist), length(qlist))
    newton_err = Array{Array{Array{Float64}}}(undef, length(tlist), length(qlist))
    converged_list = Array{Bool}(undef, length(tlist))
    pStackupKL = StackupParameters(
        pStackup.layers,
        pStackup.gamma,
        1e9 * ones(size(pStackup.gamma)),
        pStackup.jdir,
    )
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local converged
        # generate initial guess
        uinit = generate_uinit(t, qlist[1], pSolver, pStackup)
        # create preconditioner
        if pSolver.pJFNK.matrix_free
            qtilde_init = get_qtilde(uinit, qlist[1], pSolver, pStackup)
            Jf_usadel = jf_approx(uinit, qtilde_init, t, qlist[1], 2, pSolver, pStackup)
            Tinv_usadel = lu(Jf_usadel)
            Tinv_greens_func = lu(Jf_usadel[(N_order_param+1):end, (N_order_param+1):end])
            Tinv_order_param = lu(Jf_usadel[1:N_order_param, 1:N_order_param])
            preconditioner_greens_func =
                (output, input) -> output[:] = Tinv_greens_func \ input
            preconditioner_order_param =
                (output, input) -> output[:] = Tinv_order_param \ input
        else
            preconditioner_greens_func = (output, input) -> output[:] = input
            preconditioner_order_param = (output, input) -> output[:] = input
        end
        for (qi, q) in enumerate(qlist)
            if (qi == 1)
                uguess = uinit
            else
                uguess = u[:, ti, qi-1]
            end
            # do fixed-point iteration
            err = Array{Float64}(undef, max_fixed_point_iter + 1)
            gcr_iter[ti, qi] = Array{Array{Int}}(undef, max_fixed_point_iter + 1)
            newton_err[ti, qi] = Array{Array{Float64}}(undef, max_fixed_point_iter + 1)
            pNewton = pSolver.pJFNK.pNewton
            k = 1
            err[1] = norm(uguess, Inf)
            unext = uguess[:]
            converged = false
            while k <= max_fixed_point_iter
                if (err[k] <= max(pNewton.err_abs, pNewton.err_rel * err[1]))
                    gcr_iter[ti, qi] = gcr_iter[ti, qi][1:(k-1)]
                    newton_err[ti, qi] = newton_err[ti, qi][1:(k-1)]
                    break
                end
                # solve for greens function
                converged, gcr_iter_theta, newton_err_theta, unext[(N_order_param+1):end] =
                    newton(
                        (uh_t) -> _f_usadel_theta(
                            uh_t,
                            unext[1:N_order_param],
                            t,
                            q,
                            pSolver,
                            pStackup,
                        ),
                        preconditioner_greens_func,
                        unext[(N_order_param+1):end],
                        pSolver.pJFNK,
                    )
                if (!converged)
                    break
                end
                # solve for order parameter
                converged, gcr_iter_delta, newton_err_delta, unext[1:N_order_param] =
                    newton(
                        (uh_t) -> _f_usadel_delta(
                            uh_t,
                            unext[(N_order_param+1):end],
                            t,
                            q,
                            pSolver,
                            pStackup,
                        ),
                        preconditioner_order_param,
                        unext[1:N_order_param],
                        pSolver.pJFNK,
                    )
                if (!converged)
                    break
                end
                gcr_iter[ti, qi][k] = [gcr_iter_theta; gcr_iter_delta]
                newton_err[ti, qi][k] = [newton_err_theta; newton_err_delta]
                err[k+1] = norm(unext - uguess, Inf)
                uguess = unext[:]
                k = k + 1
            end
            converged = (err[k] <= max(pNewton.err_abs, pNewton.err_rel * err[1]))
            gcr_iter[ti, qi] = gcr_iter[ti, qi][1:(k-1)]
            newton_err[ti, qi] = newton_err[ti, qi][1:(k-1)]
            u[:, ti, qi] = unext
            next!(
                progress;
                showvalues = [
                    (:t, round(t, sigdigits = 3)),
                    (:q, round(q, sigdigits = 3)),
                    (:fp_iter, k - 1),
                    (
                        :gcr_iter,
                        size(gcr_iter[ti, qi], 1) > 1 ?
                        "$(gcr_iter[ti, qi][1])...$(gcr_iter[ti,qi][k-1])" :
                        gcr_iter[ti, qi][1],
                    ),
                    (
                        :newton_err,
                        size(newton_err[ti, qi], 1) > 1 ?
                        "$(round.(newton_err[ti, qi][1], sigdigits=3))...$(round.(newton_err[ti,qi][k-1], sigdigits=3))" :
                        round.(newton_err[ti, qi][1], sigdigits = 3),
                    ),
                ],
            )
            if (!converged)
                u[:, ti, qi] = zeros(size_u(pSolver, pStackup))
                error_msg = "did not converge for t = $(t), q = $(q)\n"
                error_msg *= "gcr iter = $(gcr_iter[ti, qi])\n"
                error_msg *= "newton err = $(newton_err[ti, qi])\n"
                error_msg *= "fixed-point iter = $(k-1)\n"
                error_msg *= "final err = $(err[k])"
                if allow_unconverged
                    if !suppress_warning
                        println(error_msg)
                    end
                    return u, false, gcr_iter, newton_err
                else
                    error(error_msg)
                end
            end
        end
        converged_list[ti] = converged
    end
    return u, reduce(&, converged_list), gcr_iter, newton_err
end

"""
    function solve_usadel_matsubara_nested_newton(
        tlist::AbstractArray{Float64},
        qlist::AbstractArray{Float64},
        max_fixed_point_iter::Int,
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        progress_bar::Bool;
        allow_unconverged::Bool = false,
        suppress_warning::Bool = false,
    )::Tuple{Array{Float64},Bool,Array{Array{Array{Int}}},Array{Array{Array{Float64}}}}

Solve Matsubara formulation of Usadel equations self-consistently with a nested
Newton iteration scheme based on [Virtanen 2025](https://doi.org/10.1103/PhysRevB.111.024510).
Used for comparing efficacy of nested Newton iteration to the simultaneous Newton
solve implemented by [`solve_usadel_matsubara`](@ref).

This method should not be used unless you are benchmarking different solver
methods.

If `allow_unconverged` is `true`, then doesn't error when the iterative
method fails to converge and instead returns the result, printing a warning
that the result is unconverged.
If `suppress_warning` is also `true` in addition to `allow_unconverged`, then
the warning will be suppressed.
It is strongly recommended to never set `allow_unconverged` to `true` unless
you are benchmarking different solver methods.

See also [`_f_usadel_theta`](@ref) and [`_f_usadel_delta`](@ref).
"""
function solve_usadel_matsubara_nested_newton(
    tlist::AbstractArray{Float64},
    qlist::AbstractArray{Float64},
    max_fixed_point_iter::Int,
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    progress_bar::Bool;
    allow_unconverged::Bool = false,
    suppress_warning::Bool = false,
)::Tuple{Array{Float64},Bool,Array{Array{Int}},Array{Array{Float64}}}
    # allocate solution
    u = zeros(Float64, size_u(pSolver, pStackup), length(tlist), length(qlist))
    N_order_param = Usadel.size_order_param(pSolver, pStackup) * pStackup.num_S
    # progress bar
    progress = Progress(
        length(qlist) * length(tlist);
        dt = 0.1,
        showspeed = true,
        enabled = progress_bar,
    )
    ProgressMeter.ijulia_behavior(:clear)
    # solver stats
    gcr_iter = Array{Array{Int}}(undef, length(tlist), length(qlist))
    newton_err = Array{Array{Float64}}(undef, length(tlist), length(qlist))
    converged_list = Array{Bool}(undef, length(tlist))
    pStackupKL = StackupParameters(
        pStackup.layers,
        pStackup.gamma,
        1e9 * ones(size(pStackup.gamma)),
        pStackup.jdir,
    )
    Threads.@threads for ti = 1:length(tlist)
        t = tlist[ti]
        local converged
        current_peak = 0
        # generate initial guess
        uinit = generate_uinit(t, qlist[1], pSolver, pStackup)
        # create preconditioners
        if pSolver.pJFNK.matrix_free
            qtilde_init = get_qtilde(uinit, qlist[1], pSolver, pStackup)
            Jf_usadel = jf_approx(uinit, qtilde_init, t, qlist[1], 2, pSolver, pStackup)
            Tinv_usadel = lu(Jf_usadel)
            Tinv_greens_func = lu(Jf_usadel[(N_order_param+1):end, (N_order_param+1):end])
            Tinv_order_param = lu(Jf_usadel[1:N_order_param, 1:N_order_param])
            preconditioner_greens_func =
                (output, input) -> output[:] = Tinv_greens_func \ input
            preconditioner_order_param =
                (output, input) -> output[:] = Tinv_order_param \ input
        else
            preconditioner_greens_func = (output, input) -> output[:] = input
            preconditioner_order_param = (output, input) -> output[:] = input
        end
        for (qi, q) in enumerate(qlist)
            if (qi == 1)
                uguess = uinit
            else
                uguess = u[:, ti, qi-1]
            end
            uhat_greens_func = uguess[(N_order_param+1):end]
            # solve
            # uhat_greens_func gets modified by _f_usadel_delta_nested
            converged, gcr_iter[ti, qi], newton_err[ti, qi], uhat_order_param = newton(
                (uh_t) -> _f_usadel_delta_nested!(
                    uhat_greens_func,
                    uh_t,
                    preconditioner_greens_func,
                    t,
                    q,
                    pSolver,
                    pStackup,
                ),
                preconditioner_order_param,
                uguess,
                pSolver.pJFNK,
            )
            u[:, ti, qi] = [uhat_order_param; uhat_greens_func]
            # get current
            current = abs(calculate_current_inplane(u[:, ti, qi], t, q, pSolver, pStackup))
            next!(
                progress;
                showvalues = [
                    (:t, round(t, sigdigits = 3)),
                    (:q, round(q, sigdigits = 3)),
                    (:q_steps, q_steps[ti, qi]),
                    (:gcr_iter, gcr_iter[ti, qi]),
                    (:newton_err, round.(newton_err[ti, qi], sigdigits = 3)),
                ],
            )
            if (!converged) || (current < current_peak / 1e3)
                if (!converged)
                    u[:, ti, qi] = zeros(size_u(pSolver, pStackup))
                    qtilde[:, ti, qi] = get_qtilde(u[:, ti, qi], q, pSolver, pStackup)
                    error_msg = "did not converge for t = $(t), q = $(q), "
                    error_msg *= "q_steps = $(q_steps[ti, qi]) (at q = $(round(q_solve, sigdigits=3))), "
                    error_msg *= "gcr iter = $(gcr_iter[ti, qi]), "
                    error_msg *= "newton err = $(newton_err[ti, qi])"
                    if allow_unconverged
                        if !suppress_warning
                            println(error_msg)
                        end
                        return u, qtilde, false, q_steps, gcr_iter, newton_err
                    else
                        error(error_msg)
                    end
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
            qtilde[:, ti, qi] = get_qtilde(u[:, ti, qi], q, pSolver, pStackup)
        end
        converged_list[ti] = converged
    end
    return u, qtilde, reduce(&, converged_list), q_steps, gcr_iter, newton_err
end
