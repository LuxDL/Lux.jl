---
url: /previews/PR1865/introduction/overview.md
---

# Why we wrote Lux? {#Why-we-wrote-Lux?}

Julia already has established neural network frameworks such as [Flux.jl](https://fluxml.ai/Flux.jl/stable/) and [KNet](https://denizyuret.github.io/Knet.jl/latest/). However, **coupled models and parameters** and **internal mutations** make them less compiler- and autodiff-friendly. `Lux.jl` is built around pure functions and explicit parameter/state separation to make models both compiler- and AD-friendly.

## Performance and Deployment with Reactant {#Performance-and-Deployment-with-Reactant}

Lux.jl takes a **Reactant-first approach** via [Reactant.jl](https://enzymead.github.io/Reactant.jl/stable/index):

* **XLA Compilation** – Lux models compile to optimized XLA code across CPU, NVIDIA/AMD GPUs, and TPUs from the same model code simply by switching the Reactant backend.

* **Production Deployment** – Compiled models can be exported and deployed via the TensorFlow ecosystem.

* **Large Model Support** – XLA compilation eliminates Julia dispatch overhead and enables scaling to large models.

## Design Principles {#Design-Principles}

* **Layers must be immutable** – store only architectural metadata, never parameters or mutable state.

* **Layers are pure functions** – returning `(output, updated_state)`.

* **Explicit determinism** – stochastic layers (e.g., [`Lux.Dropout`](/api/Lux/layers#Lux.Dropout)) carry and update `rng`s in the state.

* **Easily extensible** & **extensively tested** across supported AD and hardware backends.

## Why use Lux over Flux? {#Why-use-Lux-over-Flux?}

* **Reactant-first XLA Compilation & Export** – Out-of-the-box XLA compilation and production export via [Reactant.jl](https://enzymead.github.io/Reactant.jl/stable/index) (see also [Flux's Reactant guide](https://fluxml.ai/Flux.jl/stable/guide/reactant/#Compiling-Flux-with-Reactant) for comparison).

* **Neural Networks for SciML** – SciML solvers (e.g., [DiffEqFlux.jl](https://docs.sciml.ai/DiffEqFlux/stable/), [NeuralPDE.jl](https://docs.sciml.ai/NeuralPDE/stable/)) expect monolithic parameter vectors. Flux relies on [`Optimisers.destructure`](https://fluxml.ai/Optimisers.jl/stable/api/#Optimisers.destructure), which has [edge cases and limitations](https://fluxml.ai/Optimisers.jl/stable/#Obtaining-a-flat-parameter-vector). Lux explicitly separates parameters and states to avoid those pitfalls and includes distributed training support.

* **Sensible Display & Truly Immutable Models** – PyTorch-style pretty-printing by default, pure-function layers with no hidden internal mutations, and explicit PRNG state handling.

* **Easy Parameter Manipulation** – Separating parameters from layer definitions makes wrappers like [`WeightNorm`](/api/Lux/layers#Lux.WeightNorm) and `SpectralNorm` straightforward without mutating structures in ways AD systems dislike.

* **Wider AD Support** – First-class support across most [AD systems in Julia](/manual/autodiff#autodiff-lux) ([Enzyme.jl](https://enzymead.github.io/Enzyme.jl/stable/), [Zygote.jl](https://fluxml.ai/Zygote.jl/stable/), [ForwardDiff.jl](https://juliadiff.org/ForwardDiff.jl/stable/), etc.), whereas Flux primarily targets Zygote (see [AD in Flux](https://fluxml.ai/Flux.jl/stable/reference/training/gradients/#Automatic-Differentiation-in-Flux)).

* **Optimized for All Model Sizes** – Use [Reactant.jl](https://enzymead.github.io/Reactant.jl/stable/index) for large workloads or [`ToSimpleChainsAdaptor`](/api/Lux/interop#Lux.ToSimpleChainsAdaptor) with [SimpleChains.jl](https://pumasai.github.io/SimpleChains.jl/stable/) for minimal-overhead CPU networks.
