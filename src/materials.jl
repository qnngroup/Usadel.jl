# simulation setup: material parameters and bilayer settings

struct Material
    n::Float64 # carrier density /m^3
    rho::Float64 # resitivity Ohm*m
    d::Float64 # thickness in m
    D::Float64 # diffusivity in m^2/s
    vf::Float64 # fermi velocity in m/s
    xi::Float64 # coherence length in m
    N0::Float64 # single-spin electron density of states at fermi level in normal state in 1/J/m^3
    Tc::Float64 # critical temperature in Kelvin
    function Material(n::Float64, rho::Float64, d::Float64, Tc::Float64)
        vf = hbar * (3 * pi * n)^(1 / 3) / me
        l = me * vf / (n * e^2 * rho)
        D = vf * l / 3
        N0 = 1 / (2 * rho * e^2 * D)
        return new(n, rho, d, D, vf, sqrt(hbar * D / (2 * kB * Tc)), N0, Tc)
    end
end

struct SolverParameters
    N_grid::Int # number of gridpoints
    N_energy::Int # maximum number of energies/matsubara frequencies
    use_spectral::Bool

    pJFNK::JFNKParameters

    continuous_energy::Bool
    energies::Vector{Float64}
    delta_harmonic_sum::Float64

    neumann::Array{Float64}
    dirichlet::Array{Float64}
    int_Tn::Array{Float64} # integral of nth Chebyshev T polynomial
    D1::SparseMatrixCSC{Float64,Int}
    D2::SparseMatrixCSC{Float64,Int}
    S1S0::SparseMatrixCSC{Float64,Int}
    dct1_plan::FFTW.Plan
    dct2_plan::FFTW.Plan
    dct3_plan::FFTW.Plan
    function SolverParameters(
        N_grid::Int,
        N_energy::Int,
        use_spectral::Bool,
        pJFNK::JFNKParameters,
        continuous_energy::Bool,
        energies::Vector{Float64},
    )
        u = rand(continuous_energy ? ComplexF64 : Float64, N_grid)
        # https://www.fftw.org/fftw3_doc/Planner-Flags.html
        pDCT1 = FFTW.plan_r2r!(u, FFTW.REDFT00, 1, flags = FFTW.EXHAUSTIVE)
        pDCT2 = FFTW.plan_r2r!(u, FFTW.REDFT10, 1, flags = FFTW.EXHAUSTIVE)
        pDCT3 = FFTW.plan_r2r!(u, FFTW.REDFT01, 1, flags = FFTW.EXHAUSTIVE)
        neumann = [(-1) .^ (1:N_grid) .* (0:N_grid-1) .^ 2 (0:N_grid-1) .^ 2]'
        dirichlet = [(-1) .^ (0:N_grid-1) ones(N_grid)]'
        return new(
            N_grid,
            N_energy,
            use_spectral,
            pJFNK,
            continuous_energy,
            energies,
            delta_harmonic_sum(energies),
            neumann,
            dirichlet,
            int_ChebyTn(N_grid),
            diff(N_grid, 1),
            diff(N_grid, 2),
            sconv(N_grid, 1) * sconv(N_grid, 0),
            pDCT1,
            pDCT2,
            pDCT3,
        )
    end
end

struct MatsubaraApprox
    N_energy::Int # maximum number of energies/matsubara frequencies
    L_ChebyRational::Float64 # length scale for unbounded interval
    M_ChebyT::Float64 # length of bounded interval
    derivative_terms::Array{Float64}
    integral_terms::Array{Float64}
    dct1_plan::FFTW.Plan
    dct2_plan::FFTW.Plan
    dct3_plan::FFTW.Plan
    function MatsubaraApprox(
        N_integral::Int,
        N_derivative::Int,
        L_ChebyRational::Float64,
        M_ChebyT::Float64,
    )
        u = rand(Float64, N_integral)
        # https://www.fftw.org/fftw3_doc/Planner-Flags.html
        pDCT2 = FFTW.plan_r2r!(u, FFTW.REDFT10, 1, flags = FFTW.EXHAUSTIVE)
        pDCT3 = FFTW.plan_r2r!(u, FFTW.REDFT01, 1, flags = FFTW.EXHAUSTIVE)
        u = rand(Float64, N_derivative)
        pDCT1 = FFTW.plan_r2r!(u, FFTW.REDFT00, 1, flags = FFTW.EXHAUSTIVE)
        return new(
            N_integral + N_derivative,
            L_ChebyRational,
            M_ChebyT,
            euler_maclaurin_derivatives(N_derivative),
            int_ChebyTn(N_integral),
            pDCT1,
            pDCT2,
            pDCT3,
        )
    end
end

struct BilayerParameters
    ls::Float64 # dimensionless S-layer thickness (in xi)
    ln::Float64 # dimensionless N-layer thickness (in xi)
    l::Float64 # dimensionless total thickness (in xi)
    Dr::Float64 # dimensionless ratio of diffusivities (DN/DS)
    Nr::Float64 # dimensionless ratio of single-spin electron DOS at fermi level in normal state (N0N/N0S)
    Tr::Float64 # dimensionless ratio of critical temperatures for SS' bilayer (Tc0,S'/Tc0,S)
    xi::Float64
    S_layer::Material
    N_layer::Material
    ss::Bool # true if structure is SS' instead of SN
    function BilayerParameters(S_layer::Material, N_layer::Material)
        ls = S_layer.d / S_layer.xi
        ln = N_layer.d / S_layer.xi
        Dr = N_layer.D / S_layer.D
        Nr = N_layer.N0 / S_layer.N0
        Tr = N_layer.Tc / S_layer.Tc
        return new(
            ls,
            ln,
            ls + ln,
            Dr,
            Nr,
            Tr,
            S_layer.xi,
            S_layer,
            N_layer,
            N_layer.Tc > 0,
        )
    end
end

function delta_harmonic_sum(energies::Vector{<:Number})::Float64
    return sum(1 ./ (2 .* (0:Int(energies[end])) .+ 1))
end

function int_ChebyTn(N::Int)::Array{Float64}
    int_Tn = (1 .+ (-1) .^ (0:N-1)) ./ (1 .- (0:N-1) .^ 2)
    if N >= 2
        int_Tn[2] = 0
    end
    return int_Tn
end

function int_ChebyTn_sqrt1n(N::Int)::Array{Float64}
    int_Tn_sqrt1n = (-1) .^ (1:N) .* (2 * sqrt(2)) ./ ((2 .* (0:N-1)) .^ 2 .- 1)
    return int_Tn_sqrt1n
end

function euler_maclaurin_derivatives(N::Int)::Array{BigFloat}
    bernoulli_num = bernoulli_over_factorial(N)
    dk_Tn = zeros(BigFloat, N, N)
    for k = 0:N-1
        for n = 0:N-1
            dk_Tn[k+1, n+1] = (-1)^(k + n) * bernoulli_num[k+2]
            for l = 0:k-1
                dk_Tn[k+1, n+1] *= big(n^2 - l^2) / big(2 * l + 1)
            end
        end
    end
    return dk_Tn
end

function bernoulli_over_factorial(N_max)::Array{BigFloat}
    Bn = Array{BigFloat}(undef, N_max + 1)
    for n = 0:N_max
        krange = 0:n-1
        if (n > 1) & (n % 2 == 1)
            Bn[n+1] = 0
        else
            Bn[n+1] =
                (n == 0 ? 1 : 0) / factorial(big(n)) -
                sum(Bn[1:n] ./ (n .- krange .+ 1) ./ factorial.(big.(n .- krange)))
        end
    end
    return Bn
end
