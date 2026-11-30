---
url: /previews/PR1882/manual/dispatch_custom_input.md
---

# Dispatching on Custom Input Types {#Dispatching-on-Custom-Input-Types}

## Which function should participate in dispatch? {#Which-function-should-participate-in-dispatch?}

* Defining a dispatch on `(::Layer)(x::MyInputType, ps, st::NamedTuple)` is inconvenient, since it requires the user to define a new method for every layer type.

* `(::AbstractLuxLayer)(x::MyInputType, ps, st::NamedTuple)` doesn't work.

* Instead, we need to define the dispatch on `Lux.apply(::AbstractLuxLayer, x::MyInputType, ps, st::NamedTuple)`.

## Concrete Example {#Concrete-Example}

Consider [Neural ODEs](https://implicit-layers-tutorial.org/neural_odes/). In these models, often time we want to every iteration of the neural network to take the current time as input. Here, we won't go through implementing an entire Neural ODE model. Instead we will define a time dependent version of [`Chain`](/api/Lux/layers#Lux.Chain).

### Time-Dependent Chain Implementation {#Time-Dependent-Chain-Implementation}

```ansi
Chain(
    layer_1 = Dense(3 => 4),                      [90m# 16 parameters[39m
    layer_2 = TDChain(
        d(1-2) = Dense(5 => 4),                   [90m# 48 (24 x 2) parameters[39m
    ),
    layer_3 = Dense(4 => 1),                      [90m# 5 parameters[39m
) [90m        # Total: [39m69 parameters,
[90m          #        plus [39m0 states.
```

### Running the TDChain {#Running-the-TDChain}

```ansi
MethodError: no method matching apply(::@NamedTuple{d1::Dense{typeof(identity), Int64, Int64, Nothing, Nothing, Static.True}, d2::Dense{typeof(identity), Int64, Int64, Nothing, Nothing, Static.True}}, ::Matrix{Float32}, ::@NamedTuple{d1::@NamedTuple{weight::Matrix{Float32}, bias::Vector{Float32}}, d2::@NamedTuple{weight::Matrix{Float32}, bias::Vector{Float32}}}, ::@NamedTuple{d1::@NamedTuple{}, d2::@NamedTuple{}})
The function `apply` exists, but no method is defined for this combination of argument types.

[0mClosest candidates are:
[0m  apply([91m::AbstractLuxLayer[39m, ::Any, ::Any, ::Any)
[0m[90m   @[39m [35mLuxCore[39m [90m~/work/Lux.jl/Lux.jl/lib/LuxCore/src/[39m[90m[4mLuxCore.jl:154[24m[39m
[0m  apply([91m::StatefulLuxLayer[39m, ::Any, ::Any)
[0m[90m   @[39m [35mLuxCore[39m [90m~/work/Lux.jl/Lux.jl/lib/LuxCore/src/[39m[90m[4mstateful.jl:163[24m[39m
[0m  apply([91m::StatefulLuxLayer[39m, ::Any)
[0m[90m   @[39m [35mLuxCore[39m [90m~/work/Lux.jl/Lux.jl/lib/LuxCore/src/[39m[90m[4mstateful.jl:163[24m[39m
```

### Writing the Correct Dispatch Rules {#Writing-the-Correct-Dispatch-Rules}

* Create a Custom Layer storing the time.

* Define the dispatch on `Lux.apply(::AbstractLuxLayer, x::ArrayAndTime, ps, st::NamedTuple)`.

* Run the model.

  ```ansi
  Main.ArrayAndTime{Matrix{Float32}, Float32}(Float32[4.887438 5.5271416], 10.0f0)
  ```

### Using the Same Input for Non-TD Models {#Using-the-Same-Input-for-Non-TD-Models}

Writing proper dispatch means we can simply replace the `TDChain` with a `Chain` (of course with dimension corrections) and the pipeline still works.

```ansi
Main.ArrayAndTime{Matrix{Float32}, Float32}(Float32[0.40721768 1.2363781], 10.0f0)
```
