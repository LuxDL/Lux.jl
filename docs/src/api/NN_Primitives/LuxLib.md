```@meta
CollapsedDocStrings = true
CurrentModule = LuxLib
```

# [LuxLib](@id LuxLib-API)

Backend for Lux.jl

## Apply Activation

```@docs
fast_activation
fast_activation!!
```

## Attention

```@docs
scaled_dot_product_attention
```

## Batched Operations

```@docs
batched_matmul
```

## Bias Activation

```@docs
bias_activation
bias_activation!!
```

## Convolutional Layers

```@docs
fused_conv_bias_activation
```

## Dropout

```@docs
alpha_dropout
dropout
```

## Fully Connected Layers

```@docs
fused_dense_bias_activation
```

## Normalization

```@docs
batchnorm
groupnorm
instancenorm
layernorm
```

## Helper Functions

```@docs
LuxLib.internal_operation_mode
```

## Relationship with NNlib.jl

Lux doesn't re-export all of `NNlib`; directly loading `NNlib` is the recommended approach
for accessing general primitives and activation functions. See the
[NNlib.jl Reference](@extref NNlib :doc:`reference`),
[NNlib Activation Functions](@extref NNlib Activation-Functions), and
[Flux Activation Functions](@extref Flux :doc:`reference/models/activation`).

When working with Lux, prefer `LuxLib` over the following `NNlib` functions:

!!! tip

    Use `LuxLib.API.bias_activation!!` or `LuxLib.API.bias_activation` instead of
    `NNlib.bias_act!`.

!!! tip

    Use `LuxLib.API.dropout` instead of `NNlib.dropout`.

!!! tip

    `NNlib.within_gradient` currently doesn't work for Enzyme. Prefer to use
    `LuxLib.Utils.within_autodiff` if needed. Though pay heed that this function is
    not part of the public API.
