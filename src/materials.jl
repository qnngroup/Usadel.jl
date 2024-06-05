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
        vf = hbar * (3*pi*n)^(1/3) / me
        l = me*vf/(n*e^2*rho)
        D = vf*l/3
        N0 = 1/(2*rho*e^2*D)
        return new(n, rho, d, D, vf, sqrt(hbar*D/(2*kB*Tc)), N0, Tc)
    end
end

struct BilayerParameters
    N_grid::Int # number of gridpoints
    N_energy_max::Int # maximum number of energies/matsubara frequencies
    ls::Float64 # dimensionless S-layer thickness (in xi)
    ln::Float64 # dimensionless N-layer thickness (in xi)
    l::Float64 # dimensionless total thickness (in xi)
    Dr::Float64 # dimensionless ratio of diffusivities (DN/DS)
    Nr::Float64 # dimensionless ratio of single-spin electron DOS at fermi level in normal state (N0N/N0S)
    xi::Float64
    S_layer::Material
    N_layer::Material
    ss::Bool # true if structure is SS' instead of SN
    neumann::Array{Float64}
    dirichlet::Array{Float64}
    D1::SparseMatrixCSC{Float64,Int}
    D2::SparseMatrixCSC{Float64,Int}
    S1S0::SparseMatrixCSC{Float64,Int}
    r2r_plan::FFTW.Plan
    function BilayerParameters(N_grid::Int, N_energy_max::Int, continuous_energy::Bool, S_layer::Material, N_layer::Material)
        u = rand(continuous_energy ? ComplexF64 : Float64, N_grid)
        # https://www.fftw.org/fftw3_doc/Planner-Flags.html
        pDCT = FFTW.plan_r2r(u, FFTW.REDFT00, 1, flags=FFTW.EXHAUSTIVE)
        neumann = [(-1).^(1:N_grid).*(0:N_grid-1).^2 (0:N_grid-1).^2]'
        dirichlet = [(-1).^(0:N_grid-1) ones(N_grid)]'
        ls = S_layer.d/S_layer.xi
        ln = N_layer.d/S_layer.xi
        Dr = N_layer.D/S_layer.D
        Nr = N_layer.N0/S_layer.N0
        return new(
            N_grid,
            N_energy_max,
            ls, ln, ls + ln,
            Dr, Nr,
            S_layer.xi,
            S_layer, N_layer,
            N_layer.Tc > 0,
            neumann, dirichlet,
            diff(N_grid,1), diff(N_grid,2),
            sconv(N_grid,1)*sconv(N_grid,0),
            pDCT
        )
    end
end

struct EnergyParameters
    N_energy::Int
    N_unitspaced_energy::Int # number of unit-spaced energies
    continuous_energy::Bool # if true, use iE representation instead of omega_n
    matsubara_freqs::Vector{Int} # matsubara frequency indices
    delta_harmonic_sum::Float64
    harmonic_numbers::Array{Float64}
    function EnergyParameters(matsubara_freqs::Vector{Int}, continuous_energy::Bool)
        n = 1
        while (n < length(matsubara_freqs) - 1) && (matsubara_freqs[n] == matsubara_freqs[n+1] - 1)
            n += 1
        end
        return new(
            length(matsubara_freqs),
            n,
            continuous_energy,
            matsubara_freqs,
            delta_harmonic_sum(matsubara_freqs),
            harmonic_numbers(matsubara_freqs)
        )
    end
end

function harmonic_numbers(matsubara_freqs::Vector{Int})::Array{Float64}
    nums = zeros(2,length(matsubara_freqs)+1)
    for r=1:2
        for (m, nm) in enumerate(matsubara_freqs)
            nums[r,m] = sum(1 ./(1:nm).^r)
        end
        nums[r,end] = sum(1 ./(1:matsubara_freqs[end]+1).^r)
    end
    return nums
end

function delta_harmonic_sum(N::Int)::Float64
    return sum(1 ./(2 .* (0:N-1) .+ 1))
end

function construct_energies(N_unitspaced_energy::Int, E_max::Int, N_energy::Int)::Vector{Int}
    logspace = Int.(round.(2 .^ range(1.1*log2(N_mid), log2(E_max), N_energy-N_mid)))
    return [0:N_mid-1; logspace]
end

function delta_harmonic_sum(matsubara_freqs::Vector{Int})::Float64
    return sum(1 ./ (2 .* (0:matsubara_freqs[end]) .+ 1))
end

# functions for indexing unknown variable
function slice_delta(p::BilayerParameters)::UnitRange{Int64}
    return p.ss ? (1:2*p.N_grid) : (1:p.N_grid)
end

function slice_delta_bot(p::BilayerParameters)::StepRange{Int64, Int64}
    return p.ss ? (1:2:2*p.N_grid) : (1:p.N_grid)
end

function slice_delta_top(p::BilayerParameters)::StepRange{Int64, Int64}
    return 2:2:2*p.N_grid
end

function slice_theta(p::BilayerParameters, pE::EnergyParameters)::UnitRange{Int64}
    return (p.ss ? 0 : -p.N_grid) .+ 2*p.N_grid+1:(2*pE.N_energy+2)*p.N_grid
end

function slice_theta_ne(ne::Int64, p::BilayerParameters)::UnitRange{Int64}
    return (p.ss ? 0 : -p.N_grid) .+ (2*ne)*p.N_grid+1:(2*ne+2)*p.N_grid
end

function slice_theta_bot_ne(ne::Int64, p::BilayerParameters)::StepRange{Int64, Int64}
    return (2*ne-2)*p.N_grid+1:2:2*ne*p.N_grid
end

function slice_theta_top_ne(ne::Int64, p::BilayerParameters)::StepRange{Int64, Int64}
    return (2*ne-2)*p.N_grid+2:2:2*ne*p.N_grid
end
