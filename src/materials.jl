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
end;

struct BilayerParameters
    N_grid::Int # number of gridpoints
    N_energy::Int # number of Matsubura frequencies to solve for
    N_debye::Int # number of Matsubara frequencies to sum over
    continous_energy::Bool # if false, use -iE -> omega_n Matsubara reperesentation
    ls::Float64 # dimensionless S-layer thickness (in xi)
    ln::Float64 # dimensionless N-layer thickness (in xi)
    Dr::Float64 # dimensionless ratio of diffusivities (DN/DS)
    Nr::Float64 # dimensionless ratio of single-spin electron DOS at fermi level in normal state (N0N/N0S)
    xi::Float64
    S_layer::Material
    N_layer::Material
    delta_harmonic_sum::Float64
    neumann::Array{Float64}
    dirichlet::Array{Float64}
    D1::SparseMatrixCSC{Float64,Int}
    D2::SparseMatrixCSC{Float64,Int}
    S1S0::SparseMatrixCSC{Float64,Int}
    r2r_plan::FFTW.Plan
    function BilayerParameters(N_grid::Int, N_energy::Int, N_debye::Int, continous_energy::Bool, S_layer::Material, N_layer::Material)
        u = rand(continous_energy ? ComplexF64 : Float64, N_grid)
        # https://www.fftw.org/fftw3_doc/Planner-Flags.html
        pDCT = FFTW.plan_r2r(u, FFTW.REDFT00, 1, flags=FFTW.EXHAUSTIVE)
        delta_harmonic_sum = sum(1 ./ (2 .* (0:N_debye-1) .+ 1))
        neumann = [(-1).^(1:N_grid).*(0:N_grid-1).^2 (0:N_grid-1).^2]'
        dirichlet = [(-1).^(0:N_grid-1) ones(N_grid)]'
        ls = S_layer.d/S_layer.xi
        ln = N_layer.d/S_layer.xi
        Dr = N_layer.D/S_layer.D
        Nr = N_layer.N0/S_layer.N0
        return new(
            N_grid,
            N_energy,
            N_debye,
            continous_energy,
            ls, ln,
            Dr, Nr,
            S_layer.xi,
            S_layer, N_layer,
            delta_harmonic_sum,
            neumann, dirichlet,
            diff(N_grid,1), diff(N_grid,2),
            sconv(N_grid,1)*sconv(N_grid,0),
            pDCT
        )
    end
end;
