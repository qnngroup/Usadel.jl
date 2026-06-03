using Usadel
using QuadGK
using Test

function iavg_integrand(phi, beta, r, Z)
    t1 = r * cos(phi)
    t2 = sqrt(1 - r^2 * sin(phi)^2)
    T = 4 * t1 * t2/(4*r*Z^2 + (t1 + t2)^2)
    return cos(phi) * 4 * T/(4 + T * (beta - 2))
end

@testset verbose = true "usadelequations" begin
    @testset "tanaka-nazarov-Iavg" begin
        weights, angles = Usadel._tn_quadrature_setup(200)
        for Z in [0; 10.0 .^ (-12:2:12); 10.0 .^ (24 * rand(5) .- 12)]
            for r in [0.1; 0.2; 0.5; 0.9; 0.99; 1.0]
                for theta_1 in [0:0.6:(pi/2); pi / 2]
                    for theta_2 in [0:0.6:(pi/2); pi / 2]
                        for chi_1 in [0:1.2:pi; pi]
                            for chi_2 in [0:1.2:pi; pi]
                                if cos(chi_2 - chi_1) < 0
                                    continue
                                end
                                theta = [theta_1; theta_2]
                                chi = [chi_1; chi_2]
                                beta =
                                    2 * cos(theta[1]) * cos(theta[2]) +
                                    2 * cos(chi[2] - chi[1]) * sin(theta[1]) * sin(theta[2])
                                I_numeric =
                                    Usadel.tanaka_nazarov_I_avg(beta, r, Z, weights, angles)
                                local I_quad
                                try
                                    I_quad = quadgk(
                                        phi -> iavg_integrand(phi, beta, r, Z),
                                        -pi/2,
                                        pi/2,
                                        rtol = 1e-15,
                                    )
                                catch DomainError
                                    println("got NaN quadgk result")
                                    I_quad = (NaN, 0)
                                end
                                if !isapprox(I_numeric, I_quad[1]; rtol = 1e-9)
                                    println("Z = ", Z)
                                    println("r = ", r)
                                    println("theta = ", theta, ", chi = ", chi)
                                    println("beta = ", beta)
                                    println(
                                        "I_numeric = ",
                                        I_numeric,
                                        ", I_quad = ",
                                        I_quad,
                                    )
                                    println("error = ", (I_numeric - I_quad[1])/I_quad[1])
                                end
                                @test isapprox(I_numeric, I_quad[1]; rtol = 1e-9)
                            end
                        end
                    end
                end
            end
        end
    end
end
