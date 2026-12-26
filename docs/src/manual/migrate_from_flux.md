# [Migrating from Flux to Lux](@id migrate-from-flux)

Core layers such as [`Dense`](@ref) and [`Conv`](@ref) intentionally mirror the
[Flux](@extref Flux :doc:`guide/models/quickstart`) API. The main difference is that Lux
separates parameters (`ps`) and states (`st`) from the layer struct:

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

See [Building a Flux model](@extref Flux 2.-Build-a-Model-to-Make-Predictions) and
[Automatic Differentiation in Flux](@extref Flux Automatic-Differentiation-in-Flux) for
details on the Flux side (including [`Zygote.gradient`](@extref)).

## Implementing Custom Layers

Flux stores weights and non-trainable state inside a single struct and uses
[`Functors.@functor`](@extref) and [`Optimisers.trainable`](@extref) to separate them and
enable device movement (see [Flux's functors reference](@extref Flux :doc:`reference/models/functors`),
[Functors usage](@extref Functors Basic-Usage-and-Implementation), and
[Optimisers non-trainable parameters](@extref Optimisers Non-trainable-Parameters)).

Lux instead keeps layers immutable and requires defining [`LuxCore.initialparameters`](@ref)
(`Lux.initialparameters`) and [`LuxCore.initialstates`](@ref) (`Lux.initialstates`). Device
utilities such as [`gpu_device`](@ref) and [`cpu_device`](@ref) are applied to `(ps, st)`
rather than the layer struct.

Below is a concrete example implementing a layer that computes ``A \times B \times x``
where ``A`` is non-trainable and ``B`` is trainable:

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
* Allocate parameters and states inside [`LuxCore.initialparameters`](@ref) and
  [`LuxCore.initialstates`](@ref).

## Certain Important Implementation Details

### Training/Inference Mode

Unlike Flux layers such as [`Flux.BatchNorm`](@extref), which default to an `:auto` mode
(see [Flux layers](@extref Flux :doc:`reference/models/layers`)), Lux does not implement
`:auto` mode so that layer behavior remains explicit. Lux layers default to training mode
and must be switched explicitly using [`LuxCore.testmode`](@ref) (`Lux.testmode`).

## Can we still use Flux Layers?

If `Flux` is loaded, [`FromFluxAdaptor`](@ref) converts Flux models to Lux layers. When no
native Lux counterpart exists, it falls back to [`Optimisers.destructure`](@extref) (see
[Flux destructure](@extref Flux :doc:`reference/destructure`)).
