using Revise
using Usadel
using Plots, LaTeXStrings
using LinearAlgebra, SparseArrays
using FFTW

function lambda_delta_phonon(omega_nm::Float64, lambda_0::Float64, omega_0::Float64)
    # Einstein phonon spectrum
    return lambda_0 * omega_0^2 / (omega_0^2 + omega_nm^2)
end

function eval_series_at_gridpoint(L::Float64, coeffs::Vector{Float64}, x::Float64)
    grid = 0
    for k = 1:size(coeffs, 1)
        grid += coeffs[k] * cos(2 * (k - 1) * acot(x / L))
    end
    return grid
end

function f_eliashberg(
    z_delta::Vector{Float64},
    T::Float64,
    n::Vector{Float64},
    weight_n::Vector{Float64},
    lambda_0::Float64,
    omega_0::Float64,
)::Vector{Float64}
    N_offset = size(n, 1)
    f = similar(z_delta)
    z = z_delta[1:N_offset]
    delta_hat = z_delta[N_offset+1:end]
    for (ni, ne) in enumerate(n)
        z_sum = 0
        delta_sum = 0
        for (lk, wk) in zip(n, weight_n)
            lambda = lambda_delta_phonon(pi * T * (2 * lk + 1) - pi * T, lambda_0, omega_0)
            for i = 1:(lk == 0 ? 1 : 2)
                lks = lk * (-1)^(i + 1)
                omega = pi * T * (2 * (ne + lks) + 1)
                delta = eval_series_at_gridpoint(omega_0, delta_hat, omega)
                denominator = sqrt(omega^2 + delta^2)
                z_sum += wk * lambda * omega / denominator
                delta_sum += wk * lambda * delta / denominator
            end
        end
        omega_ne = pi * T * (2 * ne + 1)
        z_ne = z[ni]
        delta_ne = eval_series_at_gridpoint(omega_0, delta_hat, omega_ne)
        f[ni] = z_ne - 1 - pi * T / omega_ne * z_sum
        f[ni+N_offset] = z_ne * delta_ne - pi * T * delta_sum
    end
    return f
end


function main()
    pNewton = IterativeParameters(1e-9, 0, 20)
    pGCR = IterativeParameters(1e-5, 0, 100)
    exact_newton = false
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-12, ~exact_newton)

    N_matsubara = 20
    setprecision(2048)
    indices, weights = Usadel.monien_general(N_matsubara)
    solution = Array{Float64}(undef, 2 * N_matsubara)

    k_B = 8.617e-5 # eV/K
    T_0 = 1 # K

    #tlist = 18.0 .* range(0.1, 1.0, 8)
    tlist = [1.8]

    gap_vs_T = similar(tlist)

    delta_omega = plot()
    delta_hat = plot()
    Z_omega = plot()
    for (ti, T) in enumerate(tlist)

        lambda_0 = 1.0
        # 10 meV
        omega_0 = 0.01 / (k_B * T_0)

        n = indices .- 1
        omega_n = pi * T * (2 * n .+ 1)
        weight_n = weights

        if ti == 1
            solution = zeros(2 * N_matsubara)
            #solution[[1,N_matsubara+1, N_matsubara+3]] .= 0.5
            solution[1:N_matsubara] .=
                1 .+ lambda_0 .* omega_0^2 ./ (omega_0^2 .+ omega_n .^ 2)
            solution[N_matsubara+1] = 10
            solution[N_matsubara+2] = -10
        end

        converged, gcr_iter, newton_err, solution = Usadel.newton(
            (u) -> f_eliashberg(u, T, n, weight_n, lambda_0, omega_0),
            lu(sparse(I, N_matsubara * 2, N_matsubara * 2)),
            solution,
            pJFNK,
        )

        # get Jacobian
        Jf = Usadel.Jacobian_FD(
            (u) -> f_eliashberg(u, T, n, weight_n, lambda_0, omega_0),
            solution,
            pJFNK.Jf_fd,
        )

        println(cond(Jf))


        println(converged)
        println(newton_err)
        delta = zeros(N_matsubara)
        for k = 1:N_matsubara
            delta[k] =
                eval_series_at_gridpoint(omega_0, solution[N_matsubara+1:end], omega_n[k])
            #for j = 1:N_matsubara
            #    println("Theta_$j contribution = $(solution[N_matsubara+j] * cos(2 * (j - 1) * acot(omega_n[k] / omega_0)))")
            #end
        end
        gap_vs_T[ti] = eval_series_at_gridpoint(omega_0, solution[N_matsubara+1:end], 0.0)

        plot!(
            delta_omega,
            omega_n * (k_B * T_0) * 1000,
            delta * (k_B * T_0) * 1000,
            markershape = :auto,
            label = L"T = %$(round(T,sigdigits=3))",
        )
        plot!(
            delta_omega,
            xlabel = L"\omega_n [meV]",
            ylabel = L"\Delta(i\omega_n) [meV]",
            xaxis = :log,
            yaxis = :log,
            #ylim = (-0.1, 5),
        )
        plot!(
            delta_hat,
            1:2:2*N_matsubara,
            abs.(solution[N_matsubara+1:end]) * (k_B * T_0) * 1000,
            markershape = :auto,
            label = L"T = %$(round(T,sigdigits=3))",
        )
        plot!(
            delta_hat,
            xlabel = L"k",
            ylabel = L"\hat{\Delta}_k [meV]",
            yaxis = :log,
            legend = :bottomright,
        )
        plot!(
            Z_omega,
            omega_n * (k_B * T_0) * 1000,
            solution[1:N_matsubara] .- 1,
            markershape = :auto,
            label = L"T = %$(round(T,sigdigits=3))",
        )
        plot!(
            Z_omega,
            xlabel = L"\omega_n [meV]",
            ylabel = L"Z(i\omega_n) - 1 [meV]",
            xaxis = :log,
            legend = :topright,
        )
    end
    delta_T = plot()
    plot!(delta_T, tlist, gap_vs_T .* (k_B * T_0) * 1000, markershape = :circ)
    plot!(delta_T, xlabel = L"T [K]", ylabel = L"\Delta(0)")
    hline!(delta_T, [1.76 * (k_B * 13.5) * 1000])
    return plot(Z_omega, delta_omega, delta_hat, delta_T)
end

function chebyshev_rational_test()
    N_matsubara = 20
    setprecision(4096)
    indices, weights = Usadel.monien_general(N_matsubara)

    x_n = cos.((pi / N_matsubara) .* ((0:N_matsubara-1) .+ 0.5))
    L = 100.0
    # semi-infinite mapping performs much worse than infinite mapping
    #y_n = L .* (1 .+ x_n) ./ (1 .- x_n)
    y_n = L .* x_n ./ sqrt.(1 .- x_n .^ 2)
    delta_n = 100^2 ./ (100^2 .+ y_n .^ 2)

    delta_hat = delta_n[:]
    u = rand(N_matsubara)
    pC2G = FFTW.plan_r2r!(u, FFTW.REDFT01, 1, flags = FFTW.EXHAUSTIVE)
    pG2C = FFTW.plan_r2r!(u, FFTW.REDFT10, 1, flags = FFTW.EXHAUSTIVE)

    pG2C * delta_hat
    delta_hat ./= N_matsubara
    delta_hat[1] /= 2.0

    delta_monien = similar(indices)
    for (n, index) in enumerate(indices)
        delta_monien[n] = eval_series_at_gridpoint(L, delta_hat[1:2:end], index)
    end

    y_cont = 10 .^ range(log10(minimum(abs.(y_n))), log10(maximum(abs.(y_n))), 100)
    delta_continuous = 100^2 ./ (100^2 .+ y_cont .^ 2)

    p = plot()
    plot!(p, y_cont, delta_continuous)
    plot!(p, indices, delta_monien, markershape = :circ)
    plot!(p, xaxis = :log, yaxis = :log)
    plot!(p, ylim = (1e-5, 1e1))
    err = plot()
    plot!(
        err,
        abs.(delta_monien .- 100^2 ./ (100^2 .+ indices .^ 2)) .+ 1e-19,
        markershape = :circ,
    )
    plot!(err, yaxis = :log)
    plot!(err, ylim = (1e-20, 1e-10))
    return plot(p, err)
end

main()
#chebyshev_rational_test()
