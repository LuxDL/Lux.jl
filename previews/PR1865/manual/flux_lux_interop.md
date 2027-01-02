---
url: /previews/PR1865/manual/flux_lux_interop.md
---

# Supporting Both Flux and Lux {#flux-lux-interop}

A common question for package maintainers is: "How can I support both Flux and Lux in my package?" This guide provides a comprehensive approach to maintaining compatibility with both frameworks while minimizing code duplication and dependency overhead.

## The Core Strategy {#The-Core-Strategy}

The recommended approach is to:

1. **Define your core layers using LuxCore**: Use `LuxCore.jl` as your primary interface since it's a lighter dependency than full `Lux.jl`

2. **Construct a StatefulLuxLayer**: Wrap the layer in a [`StatefulLuxLayer`](/api/Building_Blocks/LuxCore#LuxCore.StatefulLuxLayerImpl.StatefulLuxLayer) to provide a Flux-style interface

This strategy allows users to choose their preferred framework while keeping your package's core functionality framework-agnostic.

## Implementation Pattern {#Implementation-Pattern}

### 1. Core Layer Definition {#1.-Core-Layer-Definition}

First, define your layer using the LuxCore interface:

### 2. Wrap the layer in a StatefulLuxLayer {#2.-Wrap-the-layer-in-a-StatefulLuxLayer}

[`StatefulLuxLayer`](/api/Building_Blocks/LuxCore#LuxCore.StatefulLuxLayerImpl.StatefulLuxLayer) is a convenience wrapper over Lux layers which stores the parameters and states (and handles updating the state internally). This layer is also compatible with `Flux.jl`.

## Usage Examples {#Usage-Examples}

### Using the Lux Interface {#Using-the-Lux-Interface}

```ansi
(Float32[0.8389038 0.9993076 … 0.53918076 0.99998707; 0.9966145 -0.11863235 … 0.9981629 0.058118183], NamedTuple())
```

### Using the Flux Interface {#Using-the-Flux-Interface}

Wrap the layer in [`StatefulLuxLayer`](/api/Building_Blocks/LuxCore#LuxCore.StatefulLuxLayerImpl.StatefulLuxLayer) to expose a standard Flux-compatible callable:

```ansi
((model = (), ps = (weight = [32mLeaf(Adam(eta=0.01, beta=(0.9, 0.999), epsilon=1.0e-8), [39m(Float32[-0.00738183, 0.00584962, -0.00600417, …], Float32[5.44906f-6, 3.42176f-6, 3.60496f-6, …], (0.81, 0.998001))[32m)[39m, bias = [32mLeaf(Adam(eta=0.01, beta=(0.9, 0.999), epsilon=1.0e-8), [39m(Float32[-0.0187933, -0.00834907], Float32[3.53183f-5, 6.9706f-6], (0.81, 0.998001))[32m)[39m), st = (), st_any = ()), StatefulLuxLayer{Val{true}, Main.MyCustomLuxLayer{typeof(tanh)}, @NamedTuple{weight::Matrix{Float32}, bias::Vector{Float32}}, @NamedTuple{}}(Main.MyCustomLuxLayer{typeof(tanh)}(4, 2, tanh), (weight = Float32[0.6957868 -0.40701553 -0.73492825 0.10898119; 1.4767253 0.08893849 -0.58276945 -0.5118015], bias = Float32[0.009999999, 0.009999999]), NamedTuple(), nothing, Val{true}()))
```

From here, `flux_model` can be trained with standard Flux and Optimisers workflows; see [Flux's training guide](https://fluxml.ai/Flux.jl/stable/guide/training/training/), [Flux gradients](https://fluxml.ai/Flux.jl/stable/reference/training/gradients/), and [Optimisers optimisation rules](https://fluxml.ai/Optimisers.jl/stable/api/#Optimisation-Rules).

## Best Practices {#Best-Practices}

1. **Use LuxCore for core definitions**: Depend on `LuxCore.jl` rather than full `Lux.jl` to minimize dependencies.

2. **Lazy loading**: Use package extensions to avoid loading `Flux.jl` unless needed.

## Common Gotchas {#Common-Gotchas}

1. **Mutable state in layer structs**: Remember that Lux layers should not contain mutable state. Put mutable objects in the state, not the layer.

2. **Parameter sharing**: Be careful with parameter sharing when converting between interfaces.

3. **Extension loading**: Users need to load `Flux.jl` explicitly to access the Flux interface, even if your package supports it.
