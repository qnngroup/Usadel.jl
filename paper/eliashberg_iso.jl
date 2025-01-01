using Revise
using Usadel
using Plots, LaTeXStrings
using LinearAlgebra, SparseArrays
using Dierckx

function lambda_delta_phonon(omega_nm::Float64, lambda_0::Float64, omega_0::Float64)
    # Einstein phonon spectrum
    return lambda_0 * omega_0^2 / (omega_0^2 + omega_nm^2)
    # Debye phonon spectrum (omega_D = omega_0)
    #if omega_nm == 0
    #    return lambda_0
    #else
    #    return lambda_0 *
    #           (1 + (omega_nm / omega_0)^2 * log(omega_nm^2 / (omega_0^2 + omega_nm^2)))
    #end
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
    delta_spline = Spline1D(
        [-reverse(omega_n); omega_n],
        [reverse(z_delta[N_offset+1:end]); z_delta[N_offset+1:end]],
        k = 2,
        bc = "nearest",
        s = 0.0,
    )
    for (ne, omega_ne) in enumerate(omega_n)
        z_sum = 0
        delta_sum = 0
        for (ke, omega_ke) in enumerate(omega_n)
            lambda = lambda_delta_phonon(omega_ke, lambda_0, omega_0)
            for i = 1:2
                omega_nk = omega_ne + (-1)^i * omega_ke
                # interpolate delta
                delta = delta_spline(omega_nk)
                denominator = sqrt(omega_nk^2 + delta^2)
                z_sum += weight_n[ke] * lambda * omega_nk / denominator
            end
        end
        #for (me, omega_me) in enumerate(omega_n)
        #    delta = z_delta[me+N_offset]
        #    denominator = sqrt(omega_me^2 + delta^2)
        #    for i = 1:2
        #        lambda = lambda_delta_phonon(omega_me + (-1)^i * omega_ne, lambda_0, omega_0)
        #        z_sum += weight_n[me] * lambda * (-1)^(i+1) * omega_me / denominator
        #    end
        #end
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
        #delta_ne = z_delta[ne+N_offset]
        #denominator = sqrt(omega_ne^2 + delta_ne^2)
        #z_sum -= lambda_0 * omega_ne * weight_n[ne] / denominator
        #delta_sum -= lambda_0 * delta_ne * weight_n[ne] / denominator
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
            #xlim = (0, 100),
            #ylim = (-0.1, 3),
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

    ne = 10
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

#quadrature_test()
main()
#interpolation_test()
