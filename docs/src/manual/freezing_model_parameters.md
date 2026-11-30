# [Freezing Model Parameters](@id freezing-model-parameters)

!!! warning

    API for freezing parameters should be considered experimental at this point.

This guide shows how to freeze parameters in Lux models using [`Lux.Experimental.freeze`](@ref)
and [`Lux.Experimental.layer_map`](@ref) (for optimizer-level freezing via `Optimisers.freeze`,
see [Optimisers.jl frozen parameters](@extref Optimisers Frozen-Parameters)).

## Freezing Layers of a Particular Kind

To freeze all layers of a given type (e.g., [`Dense`](@ref)), pass a callback to
[`Lux.Experimental.layer_map`](@ref):

```@example freezing_model_parameters
using Lux, Random, Functors

rng = Xoshiro(0)

model = Chain(Dense(3, 4), Chain(Dense(4, 4), Dropout(0.5f0), BatchNorm(4)), Dense(4, 1))

ps, st = Lux.setup(rng, model)

x = randn(rng, Float32, 3, 2)

model(x, ps, st)

function freeze_dense(d::Lux.Dense, ps, st, path)
    return Lux.Experimental.freeze(d, ps, st, (:weight, :bias))
end
freeze_dense(l, ps, st, path) = (l, ps, st)

model_frozen, ps_frozen, st_frozen = Lux.Experimental.layer_map(freeze_dense, model, ps, st)

model_frozen(x, ps_frozen, st_frozen)
```

## Freezing by Layer Name

The 4th argument passed to the `layer_map` callback is a [`Functors.KeyPath`](@extref)
representing the layer path (see [Functors `KeyPath`](@extref Functors KeyPath)). For
example, the 1st layer inside the inner `Chain` has path `KeyPath(:layer_2, :layer_1)`:

:::code-group

```julia [Freezing by Layer Name]

function freeze_by_name(d, ps, st, name::KeyPath)
    name == KeyPath(:layer_2, :layer_1) &&
        return Lux.Experimental.freeze(d, ps, st, (:weight, :bias))
    return d, ps, st
end

```

```julia [Freezing by Layer Type]

function freeze_dense(d::Dense, ps, st, _)
    return Lux.Experimental.freeze(d, ps, st, (:weight, :bias))
end
freeze_dense(l, ps, st, _) = (l, ps, st)

```

:::

## Freezing Part of the Parameters

Instead of freezing all the parameters, we can simply specify `(:weight,)` to freeze only
the `weight` parameter while training the `bias` parameter.

::: code-group

```julia [Freezing Some Parameters of a Layer]

function freeze_by_name(d, ps, st, name::KeyPath)
    name == KeyPath(:layer_2, :layer_1) &&
        return Lux.Experimental.freeze(d, ps, st, (:weight,))
    return d, ps, st
end

```

```julia [Freezing All Parameters of a Layer]

function freeze_by_name(d, ps, st, name::KeyPath)
    name == KeyPath(:layer_2, :layer_1) &&
        return Lux.Experimental.freeze(d, ps, st, (:weight, :bias))
    return d, ps, st
end

```

:::

## Freezing Part of a Chain

```@example freezing_model_parameters
using Lux, Random

rng = Random.default_rng()
Random.seed!(rng, 0)

model = Chain(Dense(3, 4), Dense(4, 4), Dropout(0.5f0), BatchNorm(4), Dense(4, 1))

model_frozen = Chain(model[1:2], Lux.Experimental.freeze(model[3:4]), model[5])
ps, st = Lux.setup(rng, model_frozen)

x = randn(rng, Float32, 3, 2)

model_frozen(x, ps, st)
```
