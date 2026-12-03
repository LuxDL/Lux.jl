```@raw html
---
# https://vitepress.dev/reference/default-theme-home-page
layout: home

hero:
  name: LuxDL Docs
  text: Elegant & Performant Deep Learning in JuliaLang
  tagline: Model with the elegance of Julia, and the performance of XLA.
  actions:
    - theme: brand
      text: Tutorials
      link: /tutorials/
    - theme: alt
      text: API Reference 📚
      link: /api/Lux/layers
    - theme: alt
      text: View on GitHub
      link: https://github.com/LuxDL/Lux.jl
  image:
    src: /lux-logo.svg
    alt: Lux.jl

features:
  - icon: 🚀
    title: Fast & Extendable
    details: Lux.jl is written in Julia itself, making it extremely extendable. CUDA and AMDGPU are supported first-class, with experimental support for Metal and Intel GPUs.
    link: /introduction

  - icon: 🐎
    title: Powered by the XLA Compiler
    details: Lux.jl seamlessly integrates with Reactant.jl, to compile models to run on CPU, GPU, TPU, and more.
    link: /manual/compiling_lux_models

  - icon: 🧑‍🔬
    title: SciML ❤️ Lux
    details: Lux is the default choice for all SciML packages, including DiffEqFlux.jl, NeuralPDE.jl, and more.
    link: https://sciml.ai/

  - icon: 🏭
    title: Production-Ready
    details: Seamlessly deploy models to servers and edge devices by leveraging the rich tensorflow ecosystem.
    link: /api/Lux/serialization
---
```

## How to Install Lux.jl?

Install Lux.jl from the Julia General registry:

```julia
using Pkg
Pkg.add("Lux")
```

To track the latest development version on GitHub, run `Pkg.add(url="https://github.com/LuxDL/Lux.jl")`.

## Want Reactant (XLA) Support?

Install [Reactant.jl](@extref Reactant :doc:`index`):

```julia
using Pkg
Pkg.add("Reactant")
```

Select a backend via [`Reactant.set_default_backend`](@extref Reactant :doc:`introduction/configuration`) (optional—Reactant selects the best available backend automatically) and obtain a device with [`reactant_device`](@ref):

:::code-group

```julia [CPU Backend]
using Reactant, Lux
Reactant.set_default_backend("cpu")

const dev = reactant_device()
```

```julia [GPU Backend (CUDA / ROCm)]
using Reactant, Lux
Reactant.set_default_backend("gpu")

const dev = reactant_device()
```

```julia [TPU Backend]
using Reactant, Lux
Reactant.set_default_backend("tpu")

const dev = reactant_device()
```

```julia [Tenstorrent Backend (Experimental)]
using Reactant, Lux
Reactant.set_default_backend("tt")

const dev = reactant_device()
```

:::

## Want Native GPU Support?

!!! tip "Prefer using Reactant"

    In almost all cases, we recommend using [Reactant.jl](@extref Reactant :doc:`index`)
    via [`reactant_device`](@ref) for GPU execution.

!!! warning "AMD GPU Support"

    For AMD GPUs, we **strongly recommend using Reactant** instead of `AMDGPU.jl` directly.
    Native `AMDGPU.jl` support is experimental and has known limitations including deadlocks
    in certain situations.

For native Julia GPU execution without Reactant, install the trigger package for your hardware
(`LuxCUDA`—or `CUDA` + `cuDNN`, see the [CUDA.jl installation guide](@extref CUDA :doc:`installation/overview`)—for NVIDIA,
`AMDGPU` for AMD ROCm, `Metal` for Apple Silicon, or `oneAPI` for Intel) and call [`gpu_device`](@ref):

```julia
using Lux, LuxCUDA  # or AMDGPU, Metal, oneAPI

const dev = gpu_device()
```

See [GPU Management](@ref) for manual device selection and backend preferences.
