function unitspace(N)
    Usadel._unit_space_setup(N)
    return nothing
end
function expprune(N, N_max)
    Usadel._exp_prune_setup(N, N_max)
    return nothing
end
function sparseir(N, accuracy)
    ir_basis, _ = Usadel._sparse_ir_est_accuracy(N, accuracy)
    Usadel._sparse_ir_setup(ir_basis)
    return nothing
end

function monien(N)
    Usadel.monien_general(N, 2.0, 1.0)
    return nothing
end
function monienfrac(N)
    Usadel.monien_general(N, 1.5, 0.5)
    return nothing
end

function monieneven(N::Int)
    mu_0 = (pi^2) / 6

    # construct Jacobi matrix
    a_n = (2 * pi^2) ./ ((1:4:(4*N-3)) .* (5:4:(4*N+1)))
    a_n[1] = pi^2 / 15
    b_n = (pi^4) ./ ((3:4:(4*N-5)) .* ((5:4:(4*N-3)) .^ 2) .* (7:4:(4*N-1)))
    J = spdiagm(-1 => sqrt.(b_n), 0 => a_n, 1 => sqrt.(b_n))

    # not necessarily the fastest way, but it gets the job done
    lambda, v = eigen(Array(J))

    # normal Golub-Welsh:
    # x_k = lambda
    # w_k = mu_0 .* (v[1, :]) .^ 2
    #
    # however, because p_n(z) are orthogonal polynomials in z = 1/k^2,
    # x_k = 1/sqrt(lambda)
    # w_k are scaled as well by 1/lambda (1/sqrt(lambda)^2)

    x_k = 1 ./ sqrt.(lambda)
    w_k = (mu_0 ./ lambda) .* (v[1, :]) .^ 2
    # abscissae in increasing order
    reverse!(x_k)
    reverse!(w_k)
    # don't actually return anything since we're just benchmarking
    return nothing
end

function apply_matsubara(pSolver::SolverParameters, matsubara_data::Vector{Float64})
    if pSolver.sum_type == :sparseir
        result = real(
            SparseIR.fit(pSolver.matsubara_sampling, matsubara_data)' *
            pSolver.matsubara_weights,
        )
    else
        result = pSolver.matsubara_weights' * matsubara_data
    end
    return result
end

function benchmark_matsubara(N_list)
    # time each technique for setting up quadratures, as well as application
    time = Array{Float64}(undef, length(N_list), 2, 6)
    memory = Array{Float64}(undef, length(N_list), 2, 6)
    progress = Progress(length(N_list) * 6; dt = 0.1, showspeed = true)
    f_list = [unitspace; expprune; sparseir; monieneven; monien; monienfrac]
    method_list = [:unitspace, :expprune, :sparseir, :monieneven, :monien, :monienfrac]
    pJFNK = JFNKParameters() # dummy with default config
    for (n, N) in enumerate(N_list)
        N_max = Usadel.monien_general(max(1, Int(round(log(N)))), 2.0, 1.0)[1][end]
        for (i, f, method) in zip(1:6, f_list, method_list)
            pSolver = SolverParameters(4, N, 1, pJFNK, :finitedifference, method)
            if method == :expprune
                f(N, N_max)
                b = @benchmarkable $f($N, $N_max)
            elseif method == :sparseir
                _, accuracy = Usadel._sparse_ir_est_accuracy(N, 1e-2)
                f(N, accuracy)
                b = @benchmarkable $f($N, $accuracy)
            else
                f(N)
                b = @benchmarkable $f($N)
            end
            # time setup
            result = run(b, seconds = 0.1, samples = 10)
            time[n, 1, i] = minimum(result).time / 1e9
            memory[n, 1, i] = median(result).memory
            # time application
            omega_n = 0.1 * pi * (2 * pSolver.energies .- 1)
            delta = 0.1
            summand = delta ./ omega_n .- delta ./ sqrt.(omega_n .^ 2 .+ delta^2)
            b = @benchmarkable apply_matsubara($pSolver, $summand)
            result = run(b, seconds = 0.1, samples = 10)
            time[n, 2, i] = minimum(result).time / 1e9
            memory[n, 2, i] = median(result).memory
            next!(progress)
        end
    end
    fname = "data/quadrature_method_$(Dates.now()).jld2"
    jldsave(fname; N_list, time, memory, method_list)
    return fname
end

function plot_matsubara_method_comparison(
    fname;
    markercycle = (:utriangle, :rect, :diamond, :star, :dtriangle, :circ),
    colorcycle = (:orange, :green, :purple, :grey, :red, :blue),
    allowed_methods = :all,
    layout = (1, 2),
)
    p_setup = plot()
    p_apply = plot()
    jldopen(fname, "r") do file
        N_list = file["N_list"]
        methods = file["method_list"]
        time = file["time"]
        memory = file["memory"]
        for (i, f) in zip(1:6, methods)
            if allowed_methods != :all
                if !(f in allowed_methods)
                    continue
                end
            end
            plot!(
                p_setup,
                N_list,
                time[:, 1, i],
                label = String(f),
                markershape = markercycle[(i-1)%length(markercycle)+1],
                color = colorcycle[(i-1)%length(colorcycle)+1],
            )
            plot!(
                p_apply,
                N_list,
                time[:, 2, i],
                label = String(f),
                markershape = markercycle[(i-1)%length(markercycle)+1],
                color = colorcycle[(i-1)%length(colorcycle)+1],
            )
        end
        for p in [p_setup, p_apply]
            plot!(p, yaxis = :log)
            lims = [f(l) for (f, l) in zip((floor, ceil), log10.(ylims(p)))]
            plot!(
                p,
                yaxis = :log,
                yticks = 10.0 .^ (lims[1]:1:lims[2]),
                legend = :bottomright,
            )
        end
    end
    plot!(p_setup, ylabel = "setup time [s]", xlabel = L"N_{\textrm{energy}}")
    plot!(p_apply, ylabel = "application time [s]", xlabel = L"N_{\textrm{energy}}")
    plot!(p_setup, framestyle = :box)
    plot!(p_apply, framestyle = :box)
    p = plot(p_setup, p_apply, layout = layout)
    return plot!(p, suptitle = fname)
end
