# Usadel.jl

Julia package for solving 1D Usadel equations self-consistently on the imaginary frequency axis (Matsubara).
The self-consistent gap solution can be used to directly solve for the pairing angle on the real axis rather than using numerical analytical continuation.
The laplace operator is discretized with an ultraspherical spectral method [[1](#us)], and the Matsubara sum in the self-consistency equation is evaluated using a gaussian quadrature technique for sums due to Monien [[2](#monien-even), [3](#monien-general)], and both the diffusion equation (+boundary conditions) and self-consistency equation are solved simultaenously.

## Installation

This project requires julia to run.
Follow the recommended instructions on the [julialang.org](https://julialang.org/) website to install.

After installation of julia, it is recommended to generate the documentation.

## Generating documentation

Clone the repository and enter the directory

```
git clone git@github.com:qnngroup/Usadel.jl.git
cd Usadel.jl
```

Set up the docgen project (required only once for initial setup, or whenever requirements/dependencies of `Usadel.jl` change)
```
julia --project=docs/ -e "using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()"
```

Generate the docs with the following command (must be rerun every time the source code is changed)
```
julia --project=docs/ docs/make.jl
```
This may take a while on the first run through, since `make.jl` uses [`Literate.jl`](https://fredrikekre.github.io/Literate.jl/v2/) to generate the example documentation from the examples, which may require precompilation.
After the first run, building the documentation should take less than a minute.

Once built, you can open the documentation located at `/path/to/repo/Usadel.jl/docs/build/index.html` with a web browser.

## Scratchwork examples

Beyond the examples provided in [examples/](examples/), check out [scratchwork.ipynb](scratchwork/scratchwork.ipynb) for how to use the solver.

In order to run a notebook, you will need a project with the `IJulia` package installed.
The [scratchwork/](scratchwork/) project directory already has this configured, so you can do the following in a julia REPL (press `]` and `backspace` to go between the `Pkg` REPL and julia REPL):

```
] activate scratchwork/
> using IJulia
> jupyterlab()
```

# References
<a name="us"></a>
[1] Olver, Townsend, "A Fast and Well-Conditioned Spectral Method", SIAM REVIEW vol. 55 (3), 2013, p 462-489, [10.1137/120865458](https://doi.org/10.1137/120865458)

<a name="monien-even"></a>
[2] Monien, “Gaussian quadrature for sums: a rapidly convergent summation scheme”, Mathematics of Computation vol. 79 (270), 2010, p 857–869, [10.1090/S0025-5718-09-02289-3](https://doi.org/10.1090/S0025-5718-09-02289-3)

<a name="monien-general"></a>
[3] Monien, "Gaussian summation", Explicit Methods in Number Theory, Oberwolfach Rep. vol. 12 (3), 2016, p 1809-1866, [10.14760/OWR-2015-32](https://doi.org/10.14760/OWR-2015-32)

# Licensing
Usadel.jl is licensed under GPLv3, and uses the following libraries:
- Monien quadrature implementation is a derivative work of [Pari/GP](https://pari.math.u-bordeaux.fr), which is licensed under GPLv2.
- [FastGaussQuadrature.jl](https://juliaapproximation.github.io/FastGaussQuadrature.jl/stable/), licensed under MIT
- [FFTW.jl](https://juliamath.github.io/FFTW.jl/stable/), julia bindings licensed under MIT, [FFTW](https://www.fftw.org/) library licensed under GPLv2
- [Polynomials.jl](https://juliamath.github.io/Polynomials.jl/stable/), licensed under MIT
- [ProgressMeter.jl](https://github.com/timholy/ProgressMeter.jl), licensed under MIT
- [SparseIR.jl](https://spm-lab.github.io/SparseIR.jl/stable/), licensed under MIT
- [Trapz.jl](https://github.com/francescoalemanno/Trapz.jl), licensed under MIT

Review the file "LICENSE" for the text of the GPLv3 license.
