# functions to split and index into unknown variable

# uhat_matsubara
#   Theta^M(omega_n)
#   Z^M(omega_n)
#   Phi^M(omega_n)
#
#   Z, Phi are not saved for normal metal layers (assumed = 0)
#
#   Order parameter can be calculated with: Delta(omega_n) = Phi^M(omega_n)/Z^M(omega_n)
#
# uhat_real
#   Theta(omega)
#   Z(omega)
#   Phi(omega)

# to access a specific X = {Theta, Z, Phi} with energy ne on layer: u[slice_X()[slice_X_ne()[slice_X_layer()]]]

"""
    @inline function size_u(pSolver::SolverParameters, pStackup::StackupParameters)::Int

Function to determine size of unknown vector containing Theta, Z, and Phi. Uses
configuration `pSolver` and `pStackup`.
"""
@inline function size_u(pSolver::SolverParameters, pStackup::StackupParameters)::Int
    return size_theta(pSolver, pStackup) + 2 * size_order(pSolver, pStackup)
end

"""
    @inline function size_theta(pSolver::SolverParameters, pStackup::StackupParameters)::Int

Function to determine size of unknown vector Theta. Uses configuration
`pSolver` and `pStackup`.
"""
@inline function size_theta(pSolver::SolverParameters, pStackup::StackupParameters)::Int
    return pSolver.N_grid * pSolver.N_matsubara * pStackup.N_layer
end

"""
    @inline function size_order(pSolver::SolverParameters, pStackup::StackupParameters)::Int

Function to determine size of unknown vector Theta. Uses configuration
`pSolver` and `pStackup`.
"""
@inline function size_order(pSolver::SolverParameters, pStackup::StackupParameters)::Int
    return pSolver.N_grid * pSolver.N_matsubara * pStackup.N_S
end

"""
    @inline function slice_theta(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::UnitRange{Int64}

Get indices for ``\\Theta``, to index into an unknown vector ``u`` or
``\\hat{u}``.
"""
@inline function slice_theta(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::UnitRange{Int64}
    return 1:size_theta(pSolver, pStackup)
end

"""
    @inline function slice_theta_ne(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        ne::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific ``\\Theta_{ne}`` out of a ``\\Theta`` vector
"""
@inline function slice_theta_ne(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    ne::Int64,
)::UnitRange{Int64}
    offset = (ne - 1) * (pStackup.N_layer) * pSolver.N_grid + 1
    return offset:(offset-1+(pStackup.N_layer)*pSolver.N_grid)
end

"""
    @inline function slice_theta_layer(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        ne::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific layer out of a ``\\Theta_{ne}`` vector
"""
@inline function slice_theta_layer(
    pSolver::SolverParameters,
    layer::Int64,
)::UnitRange{Int64}
    offset = (layer - 1) * pSolver.N_grid + 1
    return offset:(offset-1+pSolver.N_grid)
end

"""
    @inline function slice_z(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::UnitRange{Int64}

Get indices for ``Z``, to index into an unknown vector ``u`` or
``\\hat{u}``.
"""
@inline function slice_z(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::UnitRange{Int64}
    offset = size_theta(pSolver, pStackup) + 1
    return offset:(offset-1+size_order(pSolver, pStackup))
end

"""
    @inline function slice_z_ne(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        ne::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific ``Z_{ne}`` out of a ``Z`` vector
"""
@inline function slice_z_ne(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    ne::Int64,
)::UnitRange{Int64}
    offset = (ne - 1) * (pStackup.N_S) * pSolver.N_grid + 1
    return offset:(offset-1+(pStackup.N_S)*pSolver.N_grid)
end

"""
    @inline function slice_z_layer(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        layer::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific layer of a ``Z_{ne}`` vector
"""
@inline function slice_z_layer(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    layer::Int64,
)::UnitRange{Int64}
    offset = (sum(1 .- pStackup.is_N[1:layer]) - 1) * pSolver.N_grid + 1
    return offset:(offset-1+pSolver.N_grid)
end

"""
    @inline function slice_phi(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::UnitRange{Int64}

Get indices for ``\\phi``, to index into an unknown vector ``u`` or
``\\hat{u}``.
"""
@inline function slice_phi(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::UnitRange{Int64}
    offset = size_theta(pSolver, pStackup) + size_order(pSolver, pStackup) + 1
    return offset:(offset-1+size_order(pSolver, pStackup))
end

"""
    @inline function slice_phi_ne(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        ne::Int64
    )::UnitRange{Int64}

Alias to [`slice_z_ne`](@ref)
"""
@inline function slice_phi_ne(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    ne::Int64,
)::UnitRange{Int64}
    return slice_z_ne(pSolver, pStackup, ne)
end

"""
    @inline function slice_phi_layer(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        layer::Int64
    )::UnitRange{Int64}

Alias to [`slice_z_layer`](@ref)
"""
@inline function slice_phi_layer(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    layer::Int64,
)::UnitRange{Int64}
    return slice_z_layer(pSolver, pStackup, layer)
end

"""
    function split_thetahat(
        thetahat::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        reverse_output::Bool,
    )::Array{Float64}

Convert vector ``\\hat{\\Theta}`` into an array of ``\\Theta`` (of size `N_grid`
``\\times`` `N_matsubara` ``\\times`` `N_layer`). If `reverse_output` is `true`,
then reverse the ``\\Theta`` vectors after applying a Chebyshev transform (useful
for plotting)
"""
function split_thetahat(
    thetahat::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    reverse_output::Bool,
)::Array{Float64}
    theta = Array{eltype(thetahat)}(
        undef,
        pSolver.N_grid,
        pSolver.N_matsubara,
        pStackup.N_layer,
    )
    theta_layer = Vector{eltype(thetahat)}(undef, pSolver.N_grid)
    for layer = 1:pStackup.N_layer
        for ne = 1:pSolver.N_matsubara
            theta_layer = thetahat[slice_theta_ne(pSolver, pStackup, ne)[slice_theta_layer(
                pSolver,
                layer,
            )]]
            if (pSolver.use_spectral)
                chebyshev_values!(theta_layer, pSolver.dct_plan)
                if (reverse_output)
                    reverse!(theta_layer)
                end
            end
            theta[:, ne, layer] = theta_layer
        end

    end
    return theta
end

"""
    function split_zphi(
        zhat::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        fill_elem::Float64,
    )::Array{Float64}

Convert vector ``Z`` or ``\\phi`` into an array (of size `N_grid` ``\\times``
`N_matsubara` ``\\times`` `N_layer`). No Chebyshev transform is performed.  Fill
all `N` layers (``T_c = 0``) with `fill_elem` (1 for ``Z``, 0 for ``\\psi``).
"""
function split_zphi(
    zphi::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    fill_elem::Float64,
)::Array{Float64}
    zphi_arr =
        Array{eltype(zphi)}(undef, pSolver.N_grid, pSolver.N_matsubara, pStackup.N_layer)
    for layer = 1:pStackup.N_layer
        if (pStackup.is_N[layer])
            zphi_arr[:, :, layer] = fill_elem .* ones(pSolver.N_grid, pSolver.N_matsubara)
        else
            for ne = 1:pSolver.N_matsubara
                # same slice for Z and phi
                zphi_arr[:, ne, layer] =
                    zphi[slice_z_ne(pSolver, pStackup, ne)[slice_z_layer(
                        pSolver,
                        pStackup,
                        layer,
                    )]]
            end
        end
    end
    return zphi_arr
end

"""
    function split_uhat(
        uhat::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        reverse_output::Bool,
    )::Tuple{Array{Float64},Array{Float64},Array{Float64}}

Convert unknown vector ``\\hat{u}`` into arrays of ``\\Theta``, ``Z``, and
``\\phi``. If `reverse_output` is `true`, then reverse the elements of each
vector after applying a Chebyshev transform (useful for plotting).
"""
function split_uhat(
    uhat::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    reverse_output::Bool,
)::Tuple{Array{Float64},Array{Float64},Array{Float64}}
    theta = split_thetahat(
        uhat[slice_theta(pSolver, pStackup)],
        pSolver,
        pStackup,
        reverse_output,
    )
    z = split_zphi(uhat[slice_z(pSolver, pStackup)], pSolver, pStackup, 1.0)
    phi = split_zphi(uhat[slice_phi(pSolver, pStackup)], pSolver, pStackup, 0.0)
    return theta, z, phi
end

"""
    function generate_uhat!(
        theta::Array{Float64},
        z::Array{Float64},
        phi::Array{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{Float64}

Use arrays of ``\\Theta(x, ne, layer)``, ``Z(x, ne, layer)``, and
``\\phi(x, ne, layer)`` to construct an unknown vector ``\\hat{u}``. Spatial
discretization must be on a Chebyshev extrema grid if `pSolver.use_spectral`
is `true`.
"""
function generate_uhat!(
    theta::Array{Float64},
    z::Array{Float64},
    phi::Array{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{Float64}
    uhat = Vector{eltype(theta)}(undef, size_u(pSolver, pStackup))
    # keep track of which S layer we're on
    s_layer_index = 0
    for layer = 1:pStackup.N_layer
        if !pStackup.is_N[layer]
            s_layer_index += 1
        end
        for ne = 1:pSolver.N_matsubara
            if !pStackup.is_N[layer]
                # Z, phi
                z_layer = z[:, ne, s_layer_index]
                phi_layer = phi[:, ne, s_layer_index]
                # same slice for z/phi
                slice_ne = slice_z_ne(pSolver, pStackup, ne)
                slice_layer = slice_ne[slice_z_layer(pSolver, pStackup, layer)]
                if (pSolver.use_spectral)
                    reverse!(z_layer)
                    reverse!(phi_layer)
                    chebyshev_coeffs!(z_layer, pSolver.dct_plan)
                    chebyshev_coeffs!(phi_layer, pSolver.dct_plan)
                end
                uhat[slice_z(pSolver, pStackup)[slice_layer]] = z_layer
                uhat[slice_phi(pSolver, pStackup)[slice_layer]] = phi_layer
            end
            # theta
            slice_ne = slice_theta_ne(pSolver, pStackup, ne)
            slice_layer = slice_ne[slice_theta_layer(pSolver, layer)]
            theta_layer = theta[:, ne, layer]
            if (pSolver.use_spectral)
                reverse!(theta_layer)
                chebyshev_coeffs!(theta_layer, pSolver.dct_plan)
            end
            uhat[slice_theta(pSolver, pStackup)[slice_layer]] = theta_layer
        end
    end
    return uhat
end
