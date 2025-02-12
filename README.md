# Usadel.jl

Julia package for solving 1D Usadel equations self-consistently on the imaginary axis. The self-consistent gap solution can be used to solve for the pairing angle on the real axis.
The laplace operator is discretized with a spectral derivative, and the Matsubara sum in the self-consistency equation is evaluated using a gaussian quadrature technique for sums due to Monien.

## Generating documentation

Set up the docgen project (only required once)
```
$ julia --project=docs/ -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
```

Generate the docs with the following command (must be rerun every time the source code is changed)
```
$ julia --project=docs/ docs/make.jl
```

The output of the docgen should be under `docs/build`. The docgen is configured to generate links that will work for github pages (so that documentation can be hosted with the repo), but the links don't work super well for local files, so you may have to manually poke around the directory a bit to find the appropriate docs.
