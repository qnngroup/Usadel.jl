using Usadel
using QuadGK
using Test

@testset verbose = true "usadelequations" begin
    @testset "tanaka-nazarov-Iavg" begin
        for Z in [0; 10.0 .^ (-12:2:12); 10.0 .^ (24 * rand(5) .- 12)]
            for theta_1 in [0:0.6:(pi/2); pi / 2]
                for theta_2 in [0:0.6:(pi/2); pi / 2]
                    for chi_1 in [0:1.2:pi; pi]
                        for chi_2 in [0:1.2:pi; pi]
                            theta = [theta_1; theta_2]
                            chi = [chi_1; chi_2]
                            sigma = phi -> cos(phi)^2 / (Z^2 + cos(phi)^2)
                            beta =
                                1 - cos(theta[1]) * cos(theta[2]) -
                                cos(chi[2] - chi[1]) * sin(theta[1]) * sin(theta[2])
                            f_num = phi -> cos(phi) * sigma(phi) / (2 - beta * sigma(phi))
                            f_den = phi -> cos(phi) * sigma(phi)
                            if real(beta) >= 2 && Z != 0
                                numerator = 2 / (3 * Z^2)
                            else
                                beta = Usadel._limit_beta(beta)
                                numerator, _ =
                                    quadgk(phi -> f_num(phi), -pi / 2, pi / 2, rtol = 1e-15)
                            end
                            denominator, _ =
                                quadgk(phi -> f_den(phi), -pi / 2, pi / 2, rtol = 1e-15)
                            I_numeric = Usadel.tanaka_nazarov_I_avg(theta, chi, Z)
                            if !isapprox(I_numeric, numerator / denominator; rtol = 1e-7)
                                println("Z = ", Z)
                                println("theta = ", theta, ", chi = ", chi)
                                println("beta = ", beta)
                            end
                            @test isapprox(I_numeric, numerator / denominator; rtol = 1e-7)
                        end
                    end
                end
            end
        end
    end
end
