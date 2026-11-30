# Performance Pitfalls & How to Catch Them

For general Julia and deep learning performance tips, see:

1. [Official Julia Performance Tips](https://docs.julialang.org/en/v1/manual/performance-tips/).
2. [Recommendations for selecting AD packages](@ref autodiff-recommendations).
3. [Flux's performance guide](@extref Flux :doc:`guide/performance`) (general `Float32` and profiling advice).

!!! tip "Using Reactant?"

    If you are using Lux with [Reactant.jl](@extref Reactant :doc:`index`), general Julia
    performance concerns like type instabilities, scalar indexing, and `LuxLib` primitive
    fusion are handled automatically by the XLA compiler.

## Spurious Type-Promotion

Lux follows Julia's type-promotion semantics, so passing `Float64` inputs (such as
`rand(2, 4)`) to `Float32` parameters promotes activations to `Float64` and degrades
CPU/GPU performance (see [Flux's performance guide](@extref Flux :doc:`guide/performance`)).
To diagnose or prevent unintended promotion in Lux models:

1. Use [`Lux.Experimental.@debug_mode`](@ref debug-lux-layers) to locate which layer
   causes type promotion.
2. Use [`match_eltype`](@ref) and the
   [`eltype_mismatch_handling`](@ref automatic-eltypes-preference) preference to
   auto-correct precision mismatches globally.

## Scalar Indexing on GPU Arrays

When running native GPU code outside Reactant, disallow scalar indexing with
`GPUArraysCore.allowscalar(false)` (disabled by default outside the REPL); see
[CUDA.jl](@extref CUDA :doc:`index`) and [Flux's GPU guide](@extref Flux :doc:`guide/gpu`).

## Data Loading and Device Transfer

When iterating over an [`MLUtils.DataLoader`](@extref)
([MLUtils DataLoader guide](@extref MLUtils :doc:`guide/dataloader`)), wrap the loader
with your Lux device (`gdev = gpu_device()` or `reactant_device()`) instead of moving
batches inside the loop:

```julia
dataloader = DataLoader(dataset; parallel=true, batchsize=12)
gdev = gpu_device()

for (X, y) in gdev(dataloader)
    # `X` and `y` are transferred on worker processes and freed after each iteration
end
```

`gdev(dataloader)` returns a [`DeviceIterator`](@ref), which transfers batches in worker
processes and eagerly frees device memory across iterations in a backend-agnostic way
(see also [Flux's MLDataDevices reference](@extref Flux :doc:`reference/data/mldatadevices`)).

## Type Instabilities

!!! tip "Using Reactant?"

    If you are using Lux with Reactant, type instabilities won't affect performance at all.
    You can safely ignore this section.

`Lux.jl` integrates with [DispatchDoctor.jl](@extref DispatchDoctor :doc:`index`) via the
`instability_check` preference to catch type instabilities; see
[`Lux.set_dispatch_doctor_preferences!`](@ref).

## Faster Primitives

!!! tip "Using Reactant?"

    If you are using Lux with Reactant, we will automatically use optimized versions of the
    functions at the compiler level. You can safely ignore this section.

Prefer deep learning primitives and fused variants from `LuxLib.jl` over
[NNlib.jl](@extref NNlib :doc:`reference`):

1. Replace `NNlib.batched_mul` with [`LuxLib.batched_matmul`](@ref).
2. Replace `NNlib.conv` with bias and activation with
   [`LuxLib.fused_conv_bias_activation`](@ref).
3. Replace `σ.(w * x .+ b)` with [`LuxLib.fused_dense_bias_activation`](@ref).
4. Replace uses of `σ.(x)` with [`LuxLib.fast_activation`](@ref) or
   [`LuxLib.fast_activation!!`](@ref) (the latter is often faster).
5. Replace uses of `σ.(x .+ b)` with [`LuxLib.bias_activation`](@ref) or
   [`LuxLib.bias_activation!!`](@ref) (the latter is often faster).

## Optional Dependencies for Performance

!!! tip "Using Reactant?"

    These dependencies are not needed for Reactant. You can safely ignore this section.

For faster CPU performance without Reactant, load `LoopVectorization.jl` and
`Octavian.jl` so Lux automatically dispatches to optimized implementations. See
[#980](https://github.com/LuxDL/Lux.jl/issues/980) and
[disabling loop vectorization](@ref disable_loop_vectorization) if you encounter issues.
