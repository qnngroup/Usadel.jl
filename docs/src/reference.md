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
StackupParameters
```

### Solver configuration
```@docs
IterativeParameters
JFNKParameters
JFNKParameters()
JFNKParameters(::Int, ::Int)
JFNKParameters(::Int)
SolverParameters
```

### Solver methods
```@docs
solve_usadel_realaxis
solve_usadel_matsubara
calculate_current
split_uhat
chebyshev_nodes
```

## Private functions

```@autodocs
Modules = [Usadel]
Order = [:function, :type]
Public = false
```

## Index

```@index
```
