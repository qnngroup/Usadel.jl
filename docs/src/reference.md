# Reference

```@meta
CollapsedDocStrings = true
```

```@contents
Pages = ["reference.md"]
Depth = 2:3
```

## Public functions

### Problem configuration
```@docs
Material
Material(::Float64, ::Float64, ::Float64, ::Float64)
StackupParameters
StackupParameters(::Material, ::Symbol)
StackupParameters(::Vector{Material}, ::Symbol)
StackupParameters(::Vector{Material}, ::Vector{Float64}, ::Symbol)
```

### Solver configuration
```@docs
IterativeParameters
JFNKParameters
JFNKParameters()
JFNKParameters(::Int, ::Int)
JFNKParameters(::Int)
SolverParameters
SolverParameters(::SolverParameters, ::Vector{Float64})
SolverParameters(::Int, ::Int, ::Int, ::JFNKParameters, ::Symbol, ::Symbol)
```

### Solver methods
```@docs
solve_usadel_realaxis
solve_usadel_matsubara
calculate_current
split_uhat
chebyshev_nodes
chebyshev_coeffs!
chebyshev_values!
```

## Private functions

### Numerics
```@autodocs
Modules = [Usadel]
Order = [:function, :type]
Pages = ["numerics.jl"]
Public = false
```

### Configuration
```@autodocs
Modules = [Usadel]
Order = [:function, :type]
Pages = ["configuration.jl"]
Public = false
```

### Monien
```@autodocs
Modules = [Usadel]
Order = [:function, :type]
Pages = ["monien.jl"]
Public = false
```

### Preconditioning
```@autodocs
Modules = [Usadel]
Order = [:function, :type]
Pages = ["preconditioner.jl"]
Public = false
```

### Usadel equations
```@autodocs
Modules = [Usadel]
Order = [:function, :type]
Pages = ["usadelequations.jl"]
Public = false
```

### Solver utilities
```@autodocs
Modules = [Usadel]
Order = [:function, :type]
Pages = ["solverutil.jl"]
Public = false
```

### Solvers
```@autodocs
Modules = [Usadel]
Order = [:function, :type]
Pages = ["solver.jl"]
Public = false
```

## Index

```@index
```
