# Why we wrote Lux?

Julia already has established neural network frameworks such as
[Flux.jl](@extref Flux :doc:`index`) and [KNet](https://denizyuret.github.io/Knet.jl/latest/).
However, **coupled models and parameters** and **internal mutations** make them less
compiler- and autodiff-friendly. `Lux.jl` is built around pure functions and explicit
parameter/state separation to make models both compiler- and AD-friendly.

## Performance and Deployment with Reactant

Lux.jl takes a **Reactant-first approach** via [Reactant.jl](@extref Reactant :doc:`index`):

- **XLA Compilation** -- Lux models compile to optimized XLA code across CPU, NVIDIA/AMD
  GPUs, and TPUs from the same model code simply by switching the Reactant backend.
- **Production Deployment** -- Compiled models can be exported and deployed via the
  TensorFlow ecosystem.
- **Large Model Support** -- XLA compilation eliminates Julia dispatch overhead and enables
  scaling to large models.

## Design Principles

- **Layers must be immutable** -- store only architectural metadata, never parameters or
  mutable state.
- **Layers are pure functions** -- returning `(output, updated_state)`.
- **Explicit determinism** -- stochastic layers (e.g., [`Lux.Dropout`](@ref)) carry and
  update `rng`s in the state.
- **Easily extensible** & **extensively tested** across supported AD and hardware backends.

## Why use Lux over Flux?

- **Reactant-first XLA Compilation & Export** -- Out-of-the-box XLA compilation and
  production export via [Reactant.jl](@extref Reactant :doc:`index`) (see also
  [Flux's Reactant guide](@extref Flux Compiling-Flux-with-Reactant) for comparison).

- **Neural Networks for SciML** -- SciML solvers (e.g., [DiffEqFlux.jl](@extref DiffEqFlux :doc:`index`),
  [NeuralPDE.jl](@extref NeuralPDE :doc:`index`)) expect monolithic parameter vectors.
  Flux relies on [`Optimisers.destructure`](@extref), which has
  [edge cases and limitations](@extref Optimisers Obtaining-a-flat-parameter-vector). Lux
  explicitly separates parameters and states to avoid those pitfalls and includes
  distributed training support.

- **Sensible Display & Truly Immutable Models** -- PyTorch-style pretty-printing by default,
  pure-function layers with no hidden internal mutations, and explicit PRNG state handling.

- **Easy Parameter Manipulation** -- Separating parameters from layer definitions makes
  wrappers like [`WeightNorm`](@ref) and `SpectralNorm` straightforward without mutating
  structures in ways AD systems dislike.

- **Wider AD Support** -- First-class support across most
  [AD systems in Julia](@ref autodiff-lux) ([Enzyme.jl](@extref Enzyme :doc:`index`),
  [Zygote.jl](@extref Zygote :doc:`index`), [ForwardDiff.jl](@extref ForwardDiff :doc:`index`),
  etc.), whereas Flux primarily targets Zygote (see [AD in Flux](@extref Flux Automatic-Differentiation-in-Flux)).

- **Optimized for All Model Sizes** -- Use [Reactant.jl](@extref Reactant :doc:`index`) for
  large workloads or [`ToSimpleChainsAdaptor`](@ref) with
  [SimpleChains.jl](@extref SimpleChains :doc:`index`) for minimal-overhead CPU networks.
