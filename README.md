# Usadel.jl

Julia package for solving 1D Usadel equations self-consistently on the imaginary frequency axis (Matsubara).
The self-consistent gap solution can be used to directly solve for the pairing angle on the real axis rather than using numerical analytical continuation.
The laplace operator is discretized with an ultraspherical spectral method [[1](#us)], and the Matsubara sum in the self-consistency equation is evaluated using a gaussian quadrature technique for sums due to Monien [[2](#monien-even), [3](#monien-general)], and both the diffusion equation (+boundary conditions) and self-consistency equation are solved simultaenously.

## Generating documentation

Set up the docgen project (required only once for initial setup, or whenever requirements/dependencies of `Usadel.jl` change)
```
$ julia --project=docs/ -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
```

Generate the docs with the following command (must be rerun every time the source code is changed)
```
$ julia --project=docs/ docs/make.jl
```

The output of the docgen should be under `docs/build`. The docgen is configured to generate links that will work for github pages (so that documentation can be hosted with the repo), but the links don't work super well for local files, so you may have to manually poke around the directory a bit to find the appropriate docs.

# References
<a name="us"></a>
[1] Olver, Townsend, "A Fast and Well-Conditioned Spectral Method", SIAM REVIEW vol. 55 (3), 2013, p 462-489, [10.1137/120865458](https://doi.org/10.1137/120865458)

<a name="monien-even"></a>
[2] Monien, “Gaussian quadrature for sums: a rapidly convergent summation scheme”, Mathematics of Computation vol. 79 (270), 2010, p 857–869, [10.1090/S0025-5718-09-02289-3](https://doi.org/10.1090/S0025-5718-09-02289-3)

<a name="monien-general"></a>
[3] Monien, "Gaussian summation", Explicit Methods in Number Theory, Oberwolfach Rep. vol. 12 (3), 2016, p 1809-1866, [10.14760/OWR-2015-32](https://doi.org/10.14760/OWR-2015-32)
