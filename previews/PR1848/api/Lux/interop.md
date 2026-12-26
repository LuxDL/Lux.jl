---
url: /previews/PR1848/api/Lux/interop.md
---

# Interoperability between Lux and other packages {#Interoperability-between-Lux-and-other-packages}

## Switching from older frameworks {#Switching-from-older-frameworks}

### Flux Models to Lux Models {#flux-to-lux-migrate-api}

[`Flux.jl`](https://fluxml.ai/Flux.jl/stable/) has been around in the Julia ecosystem for a long time and has a large userbase, hence we provide a way to convert `Flux` models to `Lux` models.

::: tip Tip

Accessing these functions require manually loading `Flux`, i.e., `using Flux` must be present somewhere in the code for these to be used.

:::

Adapt a [Flux](https://fluxml.ai/Flux.jl/stable/) model `L` to Lux model. See [`FromFluxAdaptor`](/api/Lux/interop#Lux.FromFluxAdaptor) for more details.

source

Convert a [Flux](https://fluxml.ai/Flux.jl/stable/) Model to Lux Model.

::: warning `active` field

This always ignores the `active` field of some of the Flux layers. This is almost never going to be supported.

:::

**Keyword Arguments**

* `preserve_ps_st`: Set to `true` to preserve the states and parameters of the layer. This attempts the best possible way to preserve the original model. But it might fail. If you need to override possible failures, set `force_preserve` to `true`.

* `force_preserve`: Some of the transformations with state and parameters preservation haven't been implemented yet, in these cases, if `force_transform` is `false` a warning will be printed and a core Lux layer will be returned. Else, it will create a [`FluxLayer`](/api/Lux/interop#Lux.FluxLayer).

**Example**

source

Serves as a compatibility layer between [Flux](https://fluxml.ai/Flux.jl/stable/) and Lux. This uses [`Optimisers.destructure`](https://fluxml.ai/Optimisers.jl/stable/api/#Optimisers.destructure) API internally.

::: warning Warning

Lux was written to overcome the limitations of `destructure` + `Flux`. It is recommended to rewrite your layer in Lux instead of using this layer.

:::

::: warning Warning

Introducing this Layer in your model will lead to type instabilities, given the way [`Optimisers.destructure`](https://fluxml.ai/Optimisers.jl/stable/api/#Optimisers.destructure) works.

:::

**Arguments**

* `layer`: Flux layer

**Parameters**

* `p`: Flattened parameters of the `layer`

source

## Using a different backend for Lux {#Using-a-different-backend-for-Lux}

### Lux Models to Simple Chains {#Lux-Models-to-Simple-Chains}

[`SimpleChains.jl`](https://pumasai.github.io/SimpleChains.jl/stable/) provides a way to train Small Neural Networks really fast on CPUs. See [this blog post](https://julialang.org/blog/2022/04/simple-chains/) for more details. This section describes how to convert `Lux` models to `SimpleChains` models while preserving the [layer interface](/manual/interface#lux-interface).

::: tip Tip

Accessing these functions require manually loading `SimpleChains`, i.e., `using SimpleChains` must be present somewhere in the code for these to be used.

:::

Adapt a Simple Chains model to Lux model. See [`ToSimpleChainsAdaptor`](/api/Lux/interop#Lux.ToSimpleChainsAdaptor) for more details.

source

Adaptor for converting a Lux Model to [SimpleChains](https://pumasai.github.io/SimpleChains.jl/stable/). The returned model is still a Lux model, and satisfies the `AbstractLuxLayer` interfacem but all internal calculations are performed using SimpleChains.

::: warning Warning

There is no way to preserve trained parameters and states when converting to [`SimpleChains.jl`](https://pumasai.github.io/SimpleChains.jl/stable/).

:::

::: tip Note

The parameters of the converted model are initialized by calling `LuxCore.initialparameters` on the original Lux model and flattening the result into the `SimpleChains.jl` parameter layout, so initialization functions such as `init_weight` and `init_bias` are preserved. `Conv` kernels are flipped when `cross_correlation = false`, since `SimpleChains.jl` performs cross-correlation, and a `Conv` without bias gets a zero-initialized bias, since `SimpleChains.Conv` always has one.

:::

**Arguments**

* `input_dims`: Tuple of input dimensions excluding the batch dimension. These must be of `static` type as [`SimpleChains`](https://pumasai.github.io/SimpleChains.jl/stable/) expects.

* `convert_to_array`: [SimpleChains.jl](https://pumasai.github.io/SimpleChains.jl/stable/) by default outputs `StrideArraysCore.StrideArray`, but this might not compose well with other packages. If `convert_to_array` is set to `true`, the output will be converted to a regular `Array`.

**Example**

source

Wraps a [`SimpleChains`](https://pumasai.github.io/SimpleChains.jl/stable/) layer into a `Lux` layer. All operations are performed using `SimpleChains` but the layer satisfies the `AbstractLuxLayer` interface.

`ToArray` is a boolean flag that determines whether the output should be converted to a regular `Array` or not. Default is `false`.

**Arguments**

* `layer`: SimpleChains layer

* `lux_layer`: Potentially equivalent Lux layer that is used for printing and, if it is not `nothing`, for initializing the parameters

source
