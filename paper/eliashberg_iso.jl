using Revise
using Usadel
using Plots, LaTeXStrings
using LinearAlgebra, SparseArrays

function lambda_delta_phonon(omega_nm::Float64, lambda_0::Float64, omega_0::Float64)
    # Delta phonon spectrum
    #return lambda_0 * omega_0^2 / (omega_0^2 + omega_nm^2)
    # Debye phonon spectrum (omega_D = omega_0)
    if omega_nm == 0
        return lambda_0
    else
        return lambda_0 *
               (1 + (omega_nm / omega_0)^2 * log(omega_nm^2 / (omega_0^2 + omega_nm^2)))
    end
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
            lambda_n = lambda_delta_phonon(omega_ne + omega_me, lambda_0, omega_0)
            lambda_p = lambda_delta_phonon(omega_ne - omega_me, lambda_0, omega_0)
            delta = z_delta[me+N_offset]
            z = z_delta[me]
            denominator = sqrt(omega_me^2 + delta^2)
            z_sum += weight_n[me] * (lambda_p - lambda_n) * omega_me / denominator
            delta_sum += weight_n[me] * (lambda_p + lambda_n) * abs(delta) / denominator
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
    pJFNK = JFNKParameters(pNewton, pGCR, 1e-6, ~exact_newton)

    N_matsubara = 40
    setprecision(2048)
    indices, weights = Usadel.monien_general(N_matsubara)
    solution = Array{Float64}(undef, 2 * N_matsubara)

    k_B = 8.617e-5 # eV/K
    T_0 = 1 # K

    tlist = 10.0 .* range(0.01, 1.0, 8)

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
            xlim = (0, 100),
            #ylim = (-0.1, 3),
        )
        plot!(
            Z_omega,
            omega_n * (k_B * T_0) * 1000,
            solution[1:N_matsubara],
            markershape = :auto,
            label = L"T = %$(round(T,sigdigits=3))",
        )
        plot!(
            Z_omega,
            xlabel = L"\omega_n [meV]",
            ylabel = L"\Delta(i\omega_n) [meV]",
            xaxis = :log,
            legend = :bottomleft,
        )
    end
    delta_T = plot()
    plot!(delta_T, tlist, gap_vs_T .* (k_B * T_0) * 1000, markershape = :circ)
    hline!(delta_T, [1.76 * (k_B * 8) * 1000])
    return plot(Z_omega, delta_omega, delta_T)
end

main()
