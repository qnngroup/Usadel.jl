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

struct BilayerParameters
    N_grid::Int # number of gridpoints
    N_energy::Int # number of quadrature points for Matsubara sum
    N_matsubara::Int # index of Matsubara frequency at which to truncate (N_matsubara >> N_energy)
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
    neumann::Array{Float64}
    dirichlet::Array{Float64}
    euler_maclaurin::Array{Float64}
    D1::SparseMatrixCSC{Float64,Int}
    D2::SparseMatrixCSC{Float64,Int}
    S1S0::SparseMatrixCSC{Float64,Int}
    r2r_plan::FFTW.Plan
    function BilayerParameters(
        N_grid::Int,
        N_energy::Int,
        N_matsubara::Int,
        continuous_energy::Bool,
        S_layer::Material,
        N_layer::Material,
    )
        u = rand(continuous_energy ? ComplexF64 : Float64, N_grid)
        # https://www.fftw.org/fftw3_doc/Planner-Flags.html
        pDCT = FFTW.plan_r2r!(u, FFTW.REDFT00, 1, flags = FFTW.EXHAUSTIVE)
        neumann = [(-1) .^ (1:N_grid) .* (0:N_grid-1) .^ 2 (0:N_grid-1) .^ 2]'
        dirichlet = [(-1) .^ (0:N_grid-1) ones(N_grid)]'
        euler_maclaurin = construct_euler_maclaurin_terms(N_energy, N_matsubara)
        ls = S_layer.d / S_layer.xi
        ln = N_layer.d / S_layer.xi
        Dr = N_layer.D / S_layer.D
        Nr = N_layer.N0 / S_layer.N0
        Tr = N_layer.Tc / S_layer.Tc
        return new(
            N_grid,
            N_energy_max,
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
            neumann,
            dirichlet,
            euler_maclaurin,
            diff(N_grid, 1),
            diff(N_grid, 2),
            sconv(N_grid, 1) * sconv(N_grid, 0),
            pDCT,
        )
    end
end

function construct_euler_maclaurin_terms(N_energy::Int, N_matsubara::Int)::Array{Float64}
    terms = zeros(N_energy)
    terms[1:2:end] = N_matsubara ./ (1 .- (0:2:N_energy-1) .^ 2)
    bernoulli_num = bernoulli_terms(2 * N_energy)
    for n = 0:Int(floor((N_energy - 1) / 2))
        terms[2*n+1] += -1
        for k = 1:n
            mrange = 0:2*k-2
            terms[2*n+1] +=
                2 *
                bernoulli_num[2*k+1] *
                (2 / N_matsubara)^(2 * k - 1) *
                prod((4 * n^2 .- mrange .^ 2) ./ (2 .* mrange .+ 1))
        end
    end
    return terms
end

function bernoulli_terms(N_max)::Array{BigFloat}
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

struct EnergyParameters
    N_energy::Int
    N_unitspaced_energy::Int # number of unit-spaced energies
    continuous_energy::Bool
    matsubara_freqs::Vector{Int} # matsubara frequency indices
    energies::Vector{Float64}
    delta_harmonic_sum::Float64
    harmonic_numbers::Array{Float64}
    function EnergyParameters(
        matsubara_freqs::Vector{<:Number},
        energies::Vector{Float64},
        continuous_energy::Bool,
    )
        n = 1
        while (n < length(matsubara_freqs) - 1) &&
            (matsubara_freqs[n] == matsubara_freqs[n+1] - 1)
            n += 1
        end
        return new(
            continuous_energy ? length(energies) : length(matsubara_freqs),
            n,
            continuous_energy,
            matsubara_freqs,
            energies,
            delta_harmonic_sum(matsubara_freqs),
            harmonic_numbers(matsubara_freqs),
        )
    end
end

function harmonic_numbers(matsubara_freqs::Vector{Int})::Array{Float64}
    nums = zeros(2, length(matsubara_freqs) + 1)
    for r = 1:2
        for (m, nm) in enumerate(matsubara_freqs)
            nums[r, m] = sum(1 ./ (1:nm) .^ r)
        end
        nums[r, end] = sum(1 ./ (1:matsubara_freqs[end]+1) .^ r)
    end
    return nums
end

function delta_harmonic_sum(N::Int)::Float64
    return sum(1 ./ (2 .* (0:N-1) .+ 1))
end

function construct_energies(N_mid::Int, E_max::Int, N_energy::Int)::Vector{Int}
    logspace = Int.(round.(2 .^ range(1.1 * log2(N_mid), log2(E_max), N_energy - N_mid)))
    return [0:N_mid-1; logspace]
end

function delta_harmonic_sum(matsubara_freqs::Vector{Int})::Float64
    return sum(1 ./ (2 .* (0:matsubara_freqs[end]) .+ 1))
end
