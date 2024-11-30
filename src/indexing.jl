# functions to split and index into unknown variable
"""
    @inline function size_u(pSolver::SolverParameters, pStackup::StackupParameters)::Int

Function to determine size of unknown vector with configuration `pSolver` and
`pStackup`.
"""
@inline function size_u(pSolver::SolverParameters, pStackup::StackupParameters)::Int
    return pSolver.N_grid * (pStackup.num_S + pStackup.num_layer * pSolver.N_energy)
end

"""
    @inline function slice_delta(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::UnitRange{Int64}

Get indices for ``\\Delta``, to index into an unknown vector ``u`` or
``\\hat{u}``.
"""
@inline function slice_delta(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::UnitRange{Int64}
    return 1:(pStackup.num_S*pSolver.N_grid)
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
    return (pStackup.num_S*pSolver.N_grid+1):size_u(pSolver, pStackup)
end

"""
    @inline function slice_delta_layer(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        layer::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific layer of a ``\\Delta`` vector
"""
@inline function slice_delta_layer(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    layer::Int64,
)::UnitRange{Int64}
    offset = (sum(1 .- pStackup.is_N[1:layer]) - 1) * pSolver.N_grid + 1
    return offset:(offset-1+pSolver.N_grid)
end

"""
    @inline function slice_theta_ne(
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        ne::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific ``\\Theta_e`` out of a ``\\Theta`` vector
"""
@inline function slice_theta_ne(
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    ne::Int64,
)::UnitRange{Int64}
    offset = (ne - 1) * (pStackup.num_layer) * pSolver.N_grid + 1
    return offset:(offset-1+(pStackup.num_layer)*pSolver.N_grid)
end

"""
    @inline function slice_theta_layer(
        pSolver::SolverParameters,
        layer::Int64
    )::UnitRange{Int64}

Get indices for selecting a specific layer of a ``\\Theta_e`` vector
"""
@inline function slice_theta_layer(
    pSolver::SolverParameters,
    layer::Int64,
)::UnitRange{Int64}
    offset = (layer - 1) * pSolver.N_grid + 1
    return offset:(offset-1+pSolver.N_grid)
end
"""
    function split_thetahat(
        thetahat::Vector{<:Number},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        reverse_theta::Bool,
    )::Array{<:Number}

Convert vector ``\\hat{\\Theta}`` into an array of ``\\Theta`` (a vector for
each layer). If `reverse_theta` is `true`, then reverse the ``\\Theta`` vectors
after applying a Chebyshev transform (useful for plotting).
"""
function split_thetahat(
    thetahat::Vector{<:Number},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    reverse_theta::Bool,
)::Array{<:Number}
    theta =
        Array{eltype(thetahat)}(undef, pSolver.N_grid, pSolver.N_energy, pStackup.num_layer)
    theta_layer = Vector{eltype(thetahat)}(undef, pSolver.N_grid)
    for ne = 1:pSolver.N_energy
        ne_slice = slice_theta_ne(pSolver, pStackup, ne)
        for layer = 1:pStackup.num_layer
            theta_layer = thetahat[ne_slice[slice_theta_layer(pSolver, layer)]]
            if (pSolver.use_spectral)
                chebyshev_values!(theta_layer, pSolver.x_dct_plan_theta)
                if (reverse_theta)
                    reverse!(theta_layer)
                end
            end
            theta[:, ne, layer] = theta_layer
        end
    end
    return theta
end

"""
    function split_deltahat(
        deltahat::Vector{Float64},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        reverse_delta::Bool,
    )::Array{Float64}

Convert vector ``\\hat{\\Delta}`` into an array of ``\\Delta`` (a vector for
each layer). If `reverse_theta` is `true`, then reverse the ``\\Delta`` vectors
after applying a Chebyshev transform (useful for plotting).
"""
function split_deltahat(
    deltahat::Vector{Float64},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    reverse_delta::Bool,
)::Array{Float64}
    delta = Array{Float64}(undef, pSolver.N_grid, pStackup.num_layer)
    delta_layer = Vector{Float64}(undef, pSolver.N_grid)
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            delta_layer = zeros(pSolver.N_grid)
        else
            delta_layer = deltahat[slice_delta_layer(pSolver, pStackup, layer)]
            if (pSolver.use_spectral)
                chebyshev_values!(delta_layer, pSolver.x_dct_plan_delta)
                if (reverse_delta)
                    reverse!(delta_layer)
                end
            end
        end
        delta[:, layer] = delta_layer
    end
    return delta
end

"""
    function split_uhat(
        uhat::Vector{<:Number},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
        reverse_u::Bool,
    )::Tuple{Array{<:Number},Array{<:Number}}

Convert unknown vector ``\\hat{u}`` into arrays of ``\\Delta`` and ``\\Theta``.
If `reverse_theta` is `true`, then reverse the ``\\Delta`` and ``\\Theta``
vectors after applying a Chebyshev transform (useful for plotting).
"""
function split_uhat(
    uhat::Vector{<:Number},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
    reverse_u::Bool,
)::Tuple{Array{<:Number},Array{<:Number}}
    delta =
        split_deltahat(uhat[slice_delta(pSolver, pStackup)], pSolver, pStackup, reverse_u)
    theta =
        split_thetahat(uhat[slice_theta(pSolver, pStackup)], pSolver, pStackup, reverse_u)
    return theta, delta
end

"""
    function generate_uhat!(
        delta::Array{<:Number},
        theta::Array{<:Number},
        pSolver::SolverParameters,
        pStackup::StackupParameters,
    )::Vector{<:Number}

Use arrays of ``\\Theta(x)`` and ``\\Delta(x)`` to construct an unknown vector
``\\hat{u}``. Spatial discretization must be on a Chebyshev extrema grid if
`pSolver.use_spectral` is `true`.
"""
function generate_uhat!(
    delta::Array{<:Number},
    theta::Array{<:Number},
    pSolver::SolverParameters,
    pStackup::StackupParameters,
)::Vector{<:Number}
    uhat = Vector{eltype(theta)}(undef, size_u(pSolver, pStackup))
    layer_index = 0
    for layer = 1:pStackup.num_layer
        if pStackup.is_N[layer]
            continue
        end
        layer_index += 1
        delta_slice = delta[:, layer_index]
        if (pSolver.use_spectral)
            reverse!(delta_slice)
            chebyshev_coeffs!(delta_slice, pSolver.x_dct_plan_delta)
        end
        uhat[slice_delta(pSolver, pStackup)[slice_delta_layer(pSolver, pStackup, layer)]] =
            delta_slice
    end
    for layer = 1:pStackup.num_layer
        for ne = 1:pSolver.N_energy
            theta_slice = theta[(ne-1)*pSolver.N_grid+1:ne*pSolver.N_grid, layer]
            if (pSolver.use_spectral)
                reverse!(theta_slice)
                chebyshev_coeffs!(theta_slice, pSolver.x_dct_plan_theta)
            end
            uhat[slice_theta(pSolver, pStackup)[slice_theta_ne(pSolver, pStackup, ne)[slice_theta_layer(
                pSolver,
                layer,
            )]]] = theta_slice
        end
    end
    return uhat
end
