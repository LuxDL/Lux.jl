---
url: /previews/PR1846/manual/migrate_from_flux.md
---

# Migrating from Flux to Lux {#migrate-from-flux}

Core layers such as [`Dense`](/api/Lux/layers#Lux.Dense) and [`Conv`](/api/Lux/layers#Lux.Conv) intentionally mirror the [Flux](https://fluxml.ai/Flux.jl/stable/guide/models/quickstart/) API. The main difference is that Lux separates parameters (`ps`) and states (`st`) from the layer struct:

:::code-group

```julia{1,7,9,11} [Lux]
using Lux, Random, NNlib, Zygote

model = Chain(Dense(2 => 4), BatchNorm(4, relu), Dense(4 => 2))
rng = Random.default_rng()
x = randn(rng, Float32, 2, 4)

ps, st = Lux.setup(rng, model)

model(x, ps, st)

gradient(ps -> sum(first(model(x, ps, st))), ps)
```

```julia [Flux]
using Flux, Random, NNlib, Zygote

model = Chain(Dense(2 => 4), BatchNorm(4, relu), Dense(4 => 2))
rng = Random.default_rng()
x = randn(rng, Float32, 2, 4)



model(x)

gradient(model -> sum(model(x)), model)
```

:::

See [Building a Flux model](https://fluxml.ai/Flux.jl/stable/guide/models/overview/#2.-Build-a-Model-to-Make-Predictions) and [Automatic Differentiation in Flux](https://fluxml.ai/Flux.jl/stable/reference/training/gradients/#Automatic-Differentiation-in-Flux) for details on the Flux side (including [`Zygote.gradient`](https://fluxml.ai/Zygote.jl/stable/#Zygote.gradient-Tuple%7BAny%2C%20Vararg%7BAny%7D%7D)).

## Implementing Custom Layers {#Implementing-Custom-Layers}

Flux stores weights and non-trainable state inside a single struct and uses [`Functors.@functor`](https://fluxml.ai/Functors.jl/stable/api/#Functors.%40functor) and [`Optimisers.trainable`](https://fluxml.ai/Optimisers.jl/stable/api/#Optimisers.trainable) to separate them and enable device movement (see [Flux's functors reference](https://fluxml.ai/Flux.jl/stable/reference/models/functors/), [Functors usage](https://fluxml.ai/Functors.jl/stable/#Basic-Usage-and-Implementation), and [Optimisers non-trainable parameters](https://fluxml.ai/Optimisers.jl/stable/#Non-trainable-Parameters)).

Lux instead keeps layers immutable and requires defining [`LuxCore.initialparameters`](/api/Building_Blocks/LuxCore#LuxCore.initialparameters) (`Lux.initialparameters`) and [`LuxCore.initialstates`](/api/Building_Blocks/LuxCore#LuxCore.initialstates) (`Lux.initialstates`). Device utilities such as [`gpu_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.gpu_device) and [`cpu_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.cpu_device) are applied to `(ps, st)` rather than the layer struct.

Below is a concrete example implementing a layer that computes $A \times B \times x$ where $A$ is non-trainable and $B$ is trainable:

:::code-group

```julia [Lux]
using Lux, Random, NNlib, Zygote

struct LuxLinear <: Lux.AbstractLuxLayer
    init_A
    init_B
end

function LuxLinear(A::AbstractArray, B::AbstractArray)
    # Storing Arrays or any mutable structure inside a Lux Layer is not recommended;
    # wrap them in closures for lazy initialization instead.
    return LuxLinear(() -> copy(A), () -> copy(B))
end

# `B` is a parameter
Lux.initialparameters(::AbstractRNG, layer::LuxLinear) = (B=layer.init_B(),)

# `A` is a state
Lux.initialstates(::AbstractRNG, layer::LuxLinear) = (A=layer.init_A(),)

(l::LuxLinear)(x, ps, st) = st.A * ps.B * x, st
```

```julia [Flux]
using Flux, Random, NNlib, Zygote, Optimisers

struct FluxLinear
    A
    B
end







# `A` is not trainable
Optimisers.trainable(f::FluxLinear) = (B=f.B,)

# Needed so that both `A` and `B` can be transferred between devices
Flux.@functor FluxLinear

(l::FluxLinear)(x) = l.A * l.B * x
```

:::

Now let us run and differentiate the model:

:::code-group

```julia{2,5,7,9} [Lux]
rng = Random.default_rng()
model = LuxLinear(randn(rng, 2, 4), randn(rng, 4, 2))
x = randn(rng, 2, 1)

ps, st = Lux.setup(rng, model)

model(x, ps, st)

gradient(ps -> sum(first(model(x, ps, st))), ps)
```

```julia [Flux]
rng = Random.default_rng()
model = FluxLinear(randn(rng, 2, 4), randn(rng, 4, 2))
x = randn(rng, 2, 1)



model(x)

gradient(model -> sum(model(x)), model)
```

:::

Key rules when porting custom layers:

* Never store mutable objects like `Array`s inside a Lux layer struct.

* Allocate parameters and states inside [`LuxCore.initialparameters`](/api/Building_Blocks/LuxCore#LuxCore.initialparameters) and [`LuxCore.initialstates`](/api/Building_Blocks/LuxCore#LuxCore.initialstates).

## Certain Important Implementation Details {#Certain-Important-Implementation-Details}

### Training/Inference Mode {#Training/Inference-Mode}

Unlike Flux layers such as [`Flux.BatchNorm`](https://fluxml.ai/Flux.jl/stable/reference/models/layers/#Flux.BatchNorm), which default to an `:auto` mode (see [Flux layers](https://fluxml.ai/Flux.jl/stable/reference/models/layers/)), Lux does not implement `:auto` mode so that layer behavior remains explicit. Lux layers default to training mode and must be switched explicitly using [`LuxCore.testmode`](/api/Building_Blocks/LuxCore#LuxCore.testmode) (`Lux.testmode`).

## Can we still use Flux Layers? {#Can-we-still-use-Flux-Layers?}

If `Flux` is loaded, [`FromFluxAdaptor`](/api/Lux/interop#Lux.FromFluxAdaptor) converts Flux models to Lux layers. When no native Lux counterpart exists, it falls back to [`Optimisers.destructure`](https://fluxml.ai/Optimisers.jl/stable/api/#Optimisers.destructure) (see [Flux destructure](https://fluxml.ai/Flux.jl/stable/reference/destructure/)).
