using Revise
using Usadel
using Plots, LaTeXStrings
using LinearAlgebra, SparseArrays
using FFTW

function lambda_delta_phonon(omega_nm::Float64, lambda_0::Float64, omega_0::Float64)
    # Einstein phonon spectrum
    return lambda_0 * omega_0^2 / (omega_0^2 + omega_nm^2)
end

function f_eliashberg(
    z_delta::Vector{Float64},
    T::Float64,
    omega_n::Vector{Float64},
    weight_n::Vector{Float64},
    lambda_0::Float64,
    omega_0::Float64,
)::Vector{Float64}
    N_offset = size(omega_n, 1)
    f = similar(z_delta)
    for (ne, omega_ne) in enumerate(omega_n)
        z_sum = 0
        delta_sum = 0
        for (me, omega_me) in enumerate(omega_n)
            delta = z_delta[me+N_offset]
            denominator = sqrt(omega_me^2 + delta^2)
            for i = 1:2
                lambda =
                    lambda_delta_phonon(omega_me + (-1)^i * omega_ne, lambda_0, omega_0)
                z_sum += weight_n[me] * lambda * (-1)^(i + 1) * omega_me / denominator
            end
        end
        for (me, omega_me) in enumerate(omega_n)
            delta = z_delta[me+N_offset]
            denominator = sqrt(omega_me^2 + delta^2)
            spectral_fn = abs(delta) / denominator
            for i = 1:2
                lambda =
                    lambda_delta_phonon(omega_me + (-1)^i * omega_ne, lambda_0, omega_0)
                delta_sum += weight_n[me] * lambda * spectral_fn
            end
        end
        f[ne] = z_delta[ne] - 1 - (pi * T / omega_ne) * z_sum
        f[ne+N_offset] = z_delta[ne+N_offset] * z_delta[ne] - pi * T * delta_sum
    end
    return f
end


function main()
    pNewton = IterativeParameters(1e-9, 0, 30)
    pGCR = IterativeParameters(1e-9, 0, 1000)
    exact_newton = true
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-3, ~exact_newton)

    N_matsubara = 20
    setprecision(2048)
    indices, weights = Usadel.monien_general(N_matsubara)
    solution = Array{Float64}(undef, 2 * N_matsubara)

    k_B = 8.617e-5 # eV/K
    T_0 = 1 # K

    tlist = 18.0 .* range(0.1, 1.0, 8)

    gap_vs_T = similar(tlist)

    delta_omega = plot()
    Z_omega = plot()
    for (ti, T) in enumerate(tlist)

        lambda_0 = 1.0
        # 10 meV
        omega_0 = 0.01 / (k_B * T_0)

        omega_n = pi * T .* (2 .* indices .- 1)
        weight_n = weights

        if ti == 1
            solution = 20 * ones(2 * N_matsubara)
        end

        converged, gcr_iter, newton_err, solution = Usadel.newton(
            (u) -> f_eliashberg(u, T, omega_n, weight_n, lambda_0, omega_0),
            lu(sparse(I, 1, 1)),
            solution,
            pJFNK,
        )

        gap_vs_T[ti] = solution[N_matsubara+1]

        println(converged)
        println(newton_err)
        plot!(
            delta_omega,
            omega_n * (k_B * T_0) * 1000,
            solution[end-N_matsubara+1:end] * (k_B * T_0) * 1000,
            markershape = :auto,
            label = L"T = %$(round(T,sigdigits=3))",
        )
        plot!(
            delta_omega,
            xlabel = L"\omega_n [meV]",
            ylabel = L"\Delta(i\omega_n) [meV]",
            xaxis = :log,
            yaxis = :log,
            #xlim = (0, 100),
            ylim = (1e-5, 1e1),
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
            legend = :bottomleft,
        )
    end
    delta_T = plot()
    plot!(delta_T, tlist, gap_vs_T .* (k_B * T_0) * 1000, markershape = :circ)
    hline!(delta_T, [1.76 * (k_B * 13.5) * 1000])
    return plot(Z_omega, delta_omega, delta_T)
end

function quadrature_test()
    N_matsubara = 40
    setprecision(4096)
    indices, weights = Usadel.monien_general(N_matsubara)
    n_quad, _ = Usadel.monien_general(40)
    n_cont = 10 .^ range(0, 4, 10000)


    p = plot()
    for omega_0 in [11.6 116.0]
        T = 0.1
        lambda_0 = 1.0
        omega_quad = pi * T .* (2 .* n_quad .- 1)
        omega_cont = pi * T .* (2 .* n_cont .- 1)
        omega_sum = pi * T .* (2 .* indices .- 1)
        Z_quad = similar(omega_quad)
        Z_cont = similar(omega_cont)
        for ni = 1:size(omega_quad, 1)
            sumval = 0
            for ki = 1:size(omega_sum, 1)
                lambda = lambda_delta_phonon(omega_sum[ki], lambda_0, omega_0)
                omega_nk = omega_quad[ni] + omega_sum[ki]
                sumval += weights[ki] * lambda * sign(omega_nk)
                omega_nk = omega_quad[ni] - omega_sum[ki]
                sumval += weights[ki] * lambda * sign(omega_nk)
            end
            Z_quad[ni] = 1 + pi * T / omega_quad[ni] * sumval
        end
        for ni = 1:size(omega_cont, 1)
            sumval = 0
            for mi = 1:N_matsubara
                lambda_p = lambda_delta_phonon(omega_cont[ni] - omega_sum[mi], 1.0, omega_0)
                lambda_n = lambda_delta_phonon(omega_cont[ni] + omega_sum[mi], 1.0, omega_0)
                sumval += weights[mi] * (lambda_p - lambda_n)
            end
            Z_cont[ni] = 1 + pi * T / omega_cont[ni] * sumval
        end
        k_B = 8.617e-5 # eV/K
        plot!(p, omega_cont * k_B * 1000, Z_cont .- 1, label = "continuous n")
        plot!(
            p,
            omega_quad * k_B * 1000,
            Z_quad .- 1,
            label = "quadrature n",
            markershape = :circ,
        )
        plot!(
            p,
            omega_cont * k_B * 1000,
            atan.(omega_cont ./ omega_0) ./ (omega_cont / omega_0),
            label = "analytical",
        )
        #plot!(yaxis = :log, xaxis = :log)
        plot!(xaxis = :log)
        #plot!(xlim=(0.5e3, 2e3), ylim=(1,1.05))
    end
    plot!(p, xlabel = L"\omega_n [meV]", ylabel = L"Z(i\omega_n) - 1")
    return p
end

function interpolation_test()

    ne = 39
    i = 1

    N_matsubara = 40
    setprecision(1024)
    indices, weights = Usadel.monien_general(N_matsubara)
    delta = 100^2 ./ (100^2 .+ indices .^ 2)
    omega_n = pi .* (2 .* indices .- 1)
    delta_spline = Spline1D(omega_n, delta, k = 2, bc = "nearest", s = 0.0)
    omega_ne = omega_n[ne]
    omega_nk = omega_ne .+ (-1)^i .* omega_n
    delta_interp = delta_spline(abs.(omega_nk))
    p = plot()
    plot!(p, omega_n, delta)
    plot!(p, abs.(omega_nk), delta_interp, markershape = :circ)
    plot!(xaxis = :log, yaxis = :log)
    plot!(xlim = (1e0, 1e7))
    plot!(ylim = (1e-5, 1e1))
    return p
end

function chebyshev_rational_test()
    N_matsubara = 20
    setprecision(4096)
    indices, weights = Usadel.monien_general(N_matsubara)

    x_n = cos.((pi / N_matsubara) .* ((0:N_matsubara-1) .+ 0.5))
    L = 100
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

    # Evaluate at Monien quadrature points from Chebyshev coefficients
    delta_matsubara = zeros(N_matsubara)
    for (n, x) in enumerate(indices)
        for k = 1:N_matsubara
            delta_matsubara[n] += delta_hat[k] * cos((k - 1) * acot(x / L))
        end
    end

    y_cont = 10 .^ range(log10(minimum(abs.(y_n))), log10(maximum(abs.(y_n))), 100)
    delta_continuous = 100^2 ./ (100^2 .+ y_cont .^ 2)

    p = plot()
    plot!(y_cont, delta_continuous)
    plot!(indices, delta_matsubara, markershape = :circ)
    plot!(xaxis = :log, yaxis = :log)
    plot!(ylim = (1e-5, 1e1))
    return p
end

#quadrature_test()
#main()
#interpolation_test()
chebyshev_rational_test()
