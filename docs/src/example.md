# Example

```@contents
Pages = ["example.md"]
Depth = 2:3
```

## Setup of example

First, in the package prompt (get here by pressing `]` after entering the Julia REPL), activate an environment:
```
] activate .
```
Now add the necessary packages for plotting
```
] add Plots
] add LaTeXStrings
```
Now either `add` or `dev` the UsadelBilayer package:
```
] add UsadelBilayer
```

## Calculating density of states for a monolayer

Now, back in the Julia REPL (get here by pressing backspace), we can get started with an example:
```
> using Revise; include("example.jl")
> plot_dos(0.5, collect(range(0,0.6,4)), collect(range(0.01, 5, 20)), 1, solve_equilibrium_theta)
```

This will plot the density of states for a single layer of material at ``t = 0.5`` for ``q \in \{0, 0.2, 0.4, 0.6\}``:

![density of states for monolayer of material shows broadening of density of states peak for increasing ``q``](example_monolayer_dos.svg)

Note that for ``q = 0``, the solution reduces to the BCS case.

## Density of states in a proximitized system

Now, lets try plotting the density of states as a function of position in a superconductor-metal bilayer:
```
> plot_dos(0.5, [0.0 0.2 0.4 0.6], collect(range(0.01, 5, 20)), 1, solve_equilibrium_theta)
```

![density of states for bilayer of material shows supression of superconducting gap near SN interface](example_bilayer_dos.svg)
We can see the gap is close to the BCS solution deep in the superconducting layer on the left, but as we approach the normal metal on the right, the size of the gap shrinks, and the peak is smeared.
Note there is still a finite gap in the normal metal.
For a thicker metal layer, this gap shrinks until it becomes zero in the limit of an infinite normal reservoir.
