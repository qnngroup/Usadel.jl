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

function benchmark_matsubara_setups(N_list)
    # time each technique for setting up quadratures
    time = Array{Float64}(undef, length(N_list), 6)
    memory = Array{Float64}(undef, length(N_list), 6)
    progress = Progress(length(N_list) * 6; dt = 0.1, showspeed = true)
    f_list = [unitspace; expprune; sparseir; monieneven; monien; monienfrac]
    for (n, N) in enumerate(N_list)
        N_max = Usadel.monien_general(max(1, Int(round(log(N)))), 2.0, 1.0)[1][end]
        for (i, f) in zip(1:6, f_list)
            if i == 2
                f(N, N_max)
                b = @benchmarkable $f($N, $N_max)
            elseif i == 3
                _, accuracy = Usadel._sparse_ir_est_accuracy(N, 1e-2)
                f(N, accuracy)
                b = @benchmarkable $f($N, $accuracy)
            else
                f(N)
                b = @benchmarkable $f($N)
            end
            result = run(b, seconds = 0.01, samples = 1)
            time[n, i] = minimum(result).time / 1e9
            memory[n, i] = median(result).memory
            next!(progress)
        end
    end
    fname = "data/quadrature_setup_$(Dates.now()).jld2"
    func_names = ["$(f)" for f in f_list]
    jldsave(fname; N_list, time, memory, func_names)
    return fname
end

function plot_matsubara_setups(fname)
    p_time = plot()
    p_memory = plot()
    markers = [:rect, :hexagon, :dtriangle, :diamond, :circ, :utriangle]
    jldopen(fname, "r") do file
        N_list = file["N_list"]
        func_names = file["func_names"]
        time = file["time"]
        memory = file["memory"]
        for (i, f) in zip(1:6, func_names)
            plot!(p_time, N_list, time[:, i], label = f, markershape = markers[i])
            plot!(
                p_memory,
                N_list,
                memory[:, i] / 2^20,
                label = f,
                markershape = markers[i],
            )
        end
        plot!(p_time, yaxis = :log)
        lims = [f(l) for (f, l) in zip((floor, ceil), log10.(ylims(p_time)))]
        plot!(
            p_time,
            yaxis = :log,
            yticks = 10.0 .^ (lims[1]:1:lims[2]),
            ylabel = "runtime [s]",
            legend = :bottomright,
        )
        plot!(p_memory, yaxis = :log)
        lims = [f(l) for (f, l) in zip((floor, ceil), log10.(ylims(p_memory)))]
        return plot!(
            p_memory,
            yticks = 10.0 .^ (lims[1]:1:lims[2]),
            ylabel = "memory [MiB]",
            legend = :bottomright,
        )
    end
    return plot(p_time, p_memory)
end
