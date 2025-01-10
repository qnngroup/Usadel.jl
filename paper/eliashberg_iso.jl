using Revise
using Usadel
using Plots, LaTeXStrings
using LinearAlgebra, SparseArrays

# for comparison with linearized equation for Z (Delta-> 0), which has a nice
# closed form in terms of digamma functions
using SpecialFunctions

function lambda_delta_phonon(omega_nm::Float64, lambda_0::Float64, omega_0::Float64)
    # Einstein phonon spectrum
    return lambda_0 * omega_0^2 / (omega_0^2 + omega_nm^2)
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
    delta = z_delta[N_offset+1:end]
    # Tc ~ 1.13/sqrt(e) * omega_0 * exp(-1/lambda_0)
    t = T * sqrt(exp(1)) / 1.13 / omega_0 / exp(-1 / lambda_0)
    omega_c = t < 1 ? t^(3 / 4) : t
    omega_c *= 10 * omega_0
    for (ni, ne) in enumerate(n)
        z_sum = 0
        delta_sum = 0
        #omega_ratio = pi * T * (2 * ne + 1) < 0.1 * omega_c ? 0 : (pi * T * (2 * ne + 1))/omega_c
        omega_ratio = (pi * T * (2 * ne + 1)) / omega_c
        weight_low_z = 1 / (1 + omega_ratio^2)
        weight_high_z = 1 - weight_low_z
        for (mi, me) in enumerate(n)
            wm = weight_n[mi]
            for i = 1:(mi == 1 ? 1 : 2)
                me_signed = me * (-1)^(i + 1)
                omega = pi * T * (2 * me_signed + 1)
                lambda =
                    lambda_delta_phonon(pi * T * (2 * ne + 1) - omega, lambda_0, omega_0)
                denominator = sqrt(omega^2 + delta[mi]^2)
                z_sum += wm * lambda * omega / denominator * weight_low_z
                delta_sum += wm * lambda * abs(delta[mi]) / denominator
            end

            for i = 1:(mi == 1 ? 1 : 2)
                me_signed = me * (-1)^(i + 1)
                omega = pi * T * (2 * (ne + me_signed) + 1)
                lambda = lambda_delta_phonon(pi * T * 2 * me_signed, lambda_0, omega_0)
                z_sum += wm * lambda * sign(omega) * weight_high_z
            end
        end
        omega_ne = pi * T * (2 * ne + 1)
        z_ne = z[ni]
        delta_ne = delta[ni]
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

    N_matsubara = 50
    setprecision(4096)
    indices, weights = Usadel.monien_general(N_matsubara)
    #indices = Float64.(collect(1:N_matsubara))
    #weights = ones(N_matsubara)
    solution = Array{Float64}(undef, 2 * N_matsubara)

    k_B = 8.617e-5 # eV/K
    T_0 = 1 # K

    #tlist = 100000.0 .* 10 .^ range(-6.0,0,20)
    tlist = 50.0 .* 10 .^ range(-2, 0, 8)
    #tlist = [1.8]

    gap_vs_T = similar(tlist)

    Z_omega = plot()
    Z_omega_error = plot()
    Delta_omega = plot()
    omega_diverge = zeros(size(tlist, 1))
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
            #solution[N_matsubara+1:end] .= 25 * omega_0^2 ./ (omega_0^2 .+ omega_n .^ 2)
            #solution[N_matsubara+1] = 10
            #solution[N_matsubara+2] = -10
        end

        converged, gcr_iter, newton_err, solution = Usadel.newton(
            (u) -> f_eliashberg(u, T, n, weight_n, lambda_0, omega_0),
            lu(sparse(I, N_matsubara * 2, N_matsubara * 2)),
            solution,
            pJFNK,
        )

        println(converged)
        println(newton_err)

        Delta = solution[N_matsubara+1:end]

        # compare with closed form for linearized equation
        Z = solution[1:N_matsubara]
        a = 1im * omega_0 / (2 * pi * T)

        dg = (z) -> digamma(z)
        Z_ref = (dg.(-a .- n) .- dg.(a .- n) .- dg.(-a .+ n .+ 1) .+ dg.(a .+ n .+ 1))
        Z_ref = 1 .+ real.((1im * omega_0 * lambda_0 / 4) .* Z_ref ./ omega_n)
        #Z_ref = 1 .+ lambda_0 .* atan.(omega_n ./ omega_0) ./ (omega_n ./ omega_0)

        # get Jacobian
        Jf = Usadel.Jacobian_FD(
            (u) -> f_eliashberg(u, T, n, weight_n, lambda_0, omega_0),
            solution,
            pJFNK.Jf_fd,
        )
        println(cond(Jf))

        plot!(
            Z_omega,
            omega_n * (k_B * T_0) * 1000,
            Z .- 1,
            markershape = :auto,
            label = L"T = %$(round(T,sigdigits=3))",
        )
        #plot!(
        #    Z_omega,
        #    omega_n * (k_B * T_0) * 1000,
        #    Z_ref .- 1,
        #    label = "",
        #)
        plot!(
            Z_omega,
            xlabel = L"\omega_n [meV]",
            ylabel = L"Z(i\omega_n) - 1",
            xaxis = :log,
            yaxis = :log,
            #xlim = (5e-1, 2e4),
            legend = :bottomleft,
        )
        plot!(
            Z_omega_error,
            #omega_n * (k_B * T_0) * 1000,
            abs.(Z .- Z_ref) ./ abs.(Z_ref) .+ 1e-19,
            markershape = :auto,
            label = L"T = %$(round(T,sigdigits=3))",
        )
        plot!(
            Z_omega_error,
            xlabel = L"\omega_n [meV]",
            ylabel = L"|Z(i\omega_n) - Z_{\rm ref}(i\omega_n)|_2/|Z_{\rm ref}(i\omega_n)|_2",
            #xaxis = :log,
            #xlim = (5e-1, 2e4),
            yaxis = :log,
            ylim = (1e-20, 1e1),
            legend = :topright,
        )

        plot!(
            Delta_omega,
            omega_n * (k_B * T_0) * 1000,
            Delta,
            markershape = :auto,
            label = L"T = %$(round(T,sigdigits=3))",
        )
        plot!(
            Delta_omega,
            xlabel = L"\omega_n [meV]",
            ylabel = L"\Delta(i\omega_n)",
            xaxis = :log,
            legend = :topright,
        )
        #break
        n_diverge = 1
        if ti == size(tlist, 1)
            println(abs.(Z - Z_ref))
        end
        for ni = 1:N_matsubara
            if abs(Z[ni] - Z_ref[ni]) > 1e-5
                println("found Z[$ni] = $(Z[ni]) different from Z_ref[$ni] = $(Z_ref[ni])")
                println("n_diverge = $n_diverge")
                break
            end
            n_diverge += 1
        end
        #omega_diverge[ti] = omega_n[n_diverge]
        omega_diverge[ti] = n_diverge#indices[n_diverge]
        #break
    end
    #p_omega_diverge = plot(tlist, omega_diverge * (k_B * T_0) * 1000, xaxis=:log, yaxis=:log, markershape=:circ)
    p_omega_diverge = plot(tlist, omega_diverge, xaxis = :log, markershape = :circ)
    #tcont = 10 .^ range(-1, 4, 100)
    #plot!(p_omega_diverge, tcont, 1e2 .* tcont * (k_B * T_0) * 1000)
    #plot!(p_omega_diverge, tcont, 2e2 .* tcont.^(3/4) * (k_B * T_0) * 1000)
    plot!(
        p_omega_diverge,
        xlabel = L"T [K]",
        ylabel = L"\omega_{\rm diverge} [meV]",
        legend = false,
    )
    return plot(Z_omega, Z_omega_error, Delta_omega, p_omega_diverge, size = (800, 600))
end

main()
