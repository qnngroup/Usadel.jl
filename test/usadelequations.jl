using Usadel
using QuadGK
using Test

@testset verbose = true "numerics" begin
    @testset "tanaka-nazarov-Iavg" begin
        for i = 1:1000
            theta = rand(2)*pi/2
            chi = rand(2)*pi/2
            Z = 10^(4*rand()-2)
            sigma = phi -> cos(phi)^2 / (cos(phi)^2 + Z^2)
            f_num =
                phi ->
                    cos(phi) * 2 * sigma(phi) / (
                        4 -
                        (
                            2 +
                            2 * cos(theta[1]) * cos(theta[2]) +
                            2*cos(chi[1]-chi[2])*sin(theta[1])*sin(theta[2])
                        )*sigma(phi)
                    )
            f_den = phi -> cos(phi) * sigma(phi)
            numerator, _ = quadgk(phi -> f_num(phi), -pi/2, pi/2, rtol = 1e-15)
            denominator, _ = quadgk(phi -> f_den(phi), -pi/2, pi/2, rtol = 1e-15)
            I_numeric = Usadel.tanaka_nazarov_I_avg(theta, chi, Z)
            if !isapprox(I_numeric, numerator/denominator)
                println("Z = ", Z)
            end
            @test isapprox(I_numeric, numerator/denominator)
        end
    end
end
