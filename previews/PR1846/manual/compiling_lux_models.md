---
url: /previews/PR1846/manual/compiling_lux_models.md
---

# Compiling Lux Models using `Reactant.jl` {#reactant-compilation}

Quoting the [Reactant.jl](https://enzymead.github.io/Reactant.jl/stable/index) Readme:

> Reactant takes Julia function and compile it into MLIR and run fancy optimizations on top of it, including using EnzymeMLIR for automatic differentiation, and create relevant executables for CPU/GPU/TPU via XLA. It presently operates as a tracing system. Compiled functions will assume the same control flow pattern as was original taken by objects used at compile time, and control flow (e.g. if, for) as well as any type instabilities will be removed. The benefits of this approach is immediately making all such code available for advanced optimization with little developer effort.

::: tip Running on alternate accelerators

`Reactant.set_default_backend("gpu")` sets the default backend to [CUDA](https://cuda.juliagpu.org/stable/) and `Reactant.set_default_backend("tpu")` sets the default backend to TPU.

:::

::: tip Using the `TrainState` API

If you are using the [`Training.TrainState`](/api/Lux/utilities#Lux.Training.TrainState) API, skip to the [bottom of this page](/manual/compiling_lux_models#compile_lux_model_trainstate) to see how to train the model without any of this boilerplate.

:::

We start by defining a simple MLP model:

```ansi
((layer_1 = (weight = Float32[0.9670442 -0.36027783; 0.078672916 0.92788666; … ; -0.65058047 -0.47006413; -0.48801818 -0.6615898], bias = Float32[-0.28780195, -0.23392133, 0.084573634, -0.59277534, -0.6795253, 0.47792822, -0.64850235, -0.55131584, -0.33091125, 0.47174177  …  0.07477753, -0.10521463, -0.45745936, 0.19031122, 0.41613227, 0.47329637, -0.68522483, -0.2834571, 0.0235815, 0.61977077]), layer_2 = (weight = Float32[-0.057887085 -0.14646342 … 0.1019723 0.14663221; 0.10022328 -0.09659223 … 0.25911948 -0.008825431; … ; -0.014519578 -0.01100632 … -0.30112675 -0.17886546; 0.21983564 -0.026677115 … -0.030971587 -0.28283697], bias = Float32[0.095548995, 0.10995198, 0.12209795, -0.14433007, 0.11754602, -0.152131, -0.10584956, 0.09469124, 0.09255884, 0.10044085  …  0.07444663, 0.11096934, 0.13462374, 0.15048876, 0.061646424, 0.004753132, 0.08162795, -0.15708117, 0.029835312, 0.005353872]), layer_3 = (weight = Float32[0.005372945 -0.18356045 … 0.052086722 0.07186686; 0.0067291846 0.020219602 … 0.0688707 -0.1961357], bias = Float32[-0.03542879, -0.041368797])), (layer_1 = NamedTuple(), layer_2 = NamedTuple(), layer_3 = NamedTuple()))
```

We then create a random input and output data:

We will use [`reactant_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.reactant_device) similar to [`gpu_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.gpu_device) to move the arrays to `Reactant`.

First let's run the model as we would normally:

```ansi
(Float32[0.0158698 0.010564301 … -0.41376624 0.018748913; 0.07865399 0.06953074 … -0.2340262 0.21624331], (layer_1 = NamedTuple(), layer_2 = NamedTuple(), layer_3 = NamedTuple()))
```

To run it using `XLA` we need to compile the model. We can do this using the [`Reactant.@compile`](https://enzymead.github.io/Reactant.jl/stable/api/api#Reactant.Compiler.%40compile) macro. Note that the inputs need to be moved to the device using [`reactant_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.reactant_device) first.

```ansi
Reactant compiled function Chain{@NamedTuple{layer_1::Dense{typeof(NNlib.gelu_tanh), Int64, Int64, Nothing, Nothing, Static.True}, layer_2::Dense{typeof(NNlib.gelu_tanh), Int64, Int64, Nothing, Nothing, Static.True}, layer_3::Dense{typeof(identity), Int64, Int64, Nothing, Nothing, Static.True}}, Nothing}((layer_1 = Dense(2 => 32, gelu_tanh), layer_2 = Dense(32 => 32, gelu_tanh), layer_3 = Dense(32 => 2)), nothing) (with tag ##Chain{@NamedTuple{layer_1::Dense{typeof(NNlib.gelu_tanh), Int64, Int64, Nothing, Nothing, Static.True}, layer_2::Dense{typeof(NNlib.gelu_tanh), Int64, Int64, Nothing, Nothing, Static.True}, layer_3::Dense{typeof(identity), Int64, Int64, Nothing, Nothing, Static.True}}, Nothing}((layer_1 = Dense(2 => 32, gelu_tanh), layer_2 = Dense(32 => 32, gelu_tanh), layer_3 = Dense(32 => 2)), nothing)_reactant#1540)
```

Now we can test the difference between the results:

```ansi
2×32 Matrix{Float32}:
 1.49012f-8  0.0  -1.49012f-8  0.0         …  0.0  0.0         -4.47035f-8
 0.0         0.0   0.0         1.19209f-7     0.0  4.47035f-8   0.0
```

The difference is very small as we would expect. Now, let's try to differentiate the output of the model. We need to use [`Enzyme.jl`](https://enzymead.github.io/Enzyme.jl/stable/) to do this.

We will use [`Zygote.jl`](https://fluxml.ai/Zygote.jl/stable/) to compute the gradient of the loss function for the vanilla model.

```ansi
(layer_1 = (weight = Float32[0.26016673 -0.09287719; -0.028029906 -0.013659926; … ; -0.073841624 -0.060032383; 0.042984407 0.051605422], bias = Float32[0.12923913, -0.0094058225, -0.026362807, -0.014524889, 0.013915392, 0.093436174, 0.08193636, 0.007762786, 0.0010442142, 0.018755753  …  0.06704105, -0.043209508, 0.10486872, 0.014353446, 0.02422882, -0.06582928, 0.010303016, 0.098782696, 0.067849405, -0.082684055]), layer_2 = (weight = Float32[-0.004457889 0.00021804233 … -0.0033274863 -0.008014374; 0.13051206 -0.0046890336 … 0.038353663 0.0933025; … ; -0.041253403 0.00088798517 … 0.0007470122 -0.020347351; 0.06339174 -0.002119769 … 0.0121456925 0.06877028], bias = Float32[-0.006240551, 0.13950492, -0.22439212, -0.11326962, -0.023160838, 0.14702772, 0.03519612, 0.13981938, -0.23715456, 0.32662553  …  -0.014224287, 0.009401775, 0.18295962, 0.13164552, 0.16955197, -0.110567965, -0.0074348953, 0.11886866, -0.026588853, 0.03181577]), layer_3 = (weight = Float32[-0.6772371 -0.19355826 … 0.092198014 -0.33821833; -0.29864177 -0.09485074 … 0.022576148 -0.17590505], bias = Float32[-1.1515996, -0.556467]))
```

Now we will compile the gradient function using [`Reactant.@compile`](https://enzymead.github.io/Reactant.jl/stable/api/api#Reactant.Compiler.%40compile).

```ansi
(layer_1 = (weight = Reactant.ConcretePJRTArray{Float32, 2, 1}(Float32[0.26016676 -0.09287717; -0.028029911 -0.013659924; … ; -0.07384164 -0.060032375; 0.042984392 0.05160541]), bias = Reactant.ConcretePJRTArray{Float32, 1, 1}(Float32[0.12923914, -0.009405823, -0.026362803, -0.014524889, 0.01391538, 0.093436226, 0.08193635, 0.007762787, 0.0010442168, 0.018755727  …  0.06704106, -0.043209508, 0.10486874, 0.01435344, 0.024228813, -0.06582926, 0.010303016, 0.098782696, 0.067849405, -0.08268405])), layer_2 = (weight = Reactant.ConcretePJRTArray{Float32, 2, 1}(Float32[-0.0044578887 0.00021804239 … -0.0033274866 -0.008014375; 0.13051206 -0.0046890336 … 0.03835366 0.093302496; … ; -0.041253407 0.0008879858 … 0.0007470099 -0.020347359; 0.06339174 -0.0021197703 … 0.0121456925 0.06877028]), bias = Reactant.ConcretePJRTArray{Float32, 1, 1}(Float32[-0.006240551, 0.13950492, -0.22439212, -0.11326965, -0.02316084, 0.14702772, 0.035196126, 0.1398194, -0.23715453, 0.32662556  …  -0.014224287, 0.00940178, 0.18295962, 0.13164552, 0.16955197, -0.110567965, -0.0074349036, 0.11886866, -0.026588857, 0.03181577])), layer_3 = (weight = Reactant.ConcretePJRTArray{Float32, 2, 1}(Float32[-0.6772371 -0.1935583 … 0.092198 -0.33821836; -0.29864174 -0.09485076 … 0.022576138 -0.17590503]), bias = Reactant.ConcretePJRTArray{Float32, 1, 1}(Float32[-1.1515996, -0.556467])))
```

Now we check the difference:

```ansi
(layer_1 = (weight = Float32[-2.9802322f-8 -1.4901161f-8; 5.5879354f-9 -1.8626451f-9; … ; 1.4901161f-8 -7.450581f-9; 1.4901161f-8 1.1175871f-8], bias = Float32[-1.4901161f-8, 9.313226f-10, -3.7252903f-9, 0.0, 1.1175871f-8, -5.2154064f-8, 7.450581f-9, -9.313226f-10, -2.561137f-9, 2.6077032f-8  …  -1.4901161f-8, 0.0, -2.2351742f-8, 5.5879354f-9, 7.450581f-9, -1.4901161f-8, 0.0, 0.0, 0.0, -7.450581f-9]), layer_2 = (weight = Float32[-4.656613f-10 -5.820766f-11 … 2.3283064f-10 9.313226f-10; 0.0 0.0 … 3.7252903f-9 7.450581f-9; … ; 3.7252903f-9 -6.4028427f-10 … 2.3283064f-9 7.450581f-9; 0.0 1.1641532f-9 … 0.0 0.0], bias = Float32[0.0, 0.0, 0.0, 2.9802322f-8, 1.8626451f-9, 0.0, -3.7252903f-9, -1.4901161f-8, -2.9802322f-8, -2.9802322f-8  …  0.0, -4.656613f-9, 0.0, 0.0, 0.0, 0.0, 8.381903f-9, 0.0, 3.7252903f-9, 0.0]), layer_3 = (weight = Float32[0.0 4.4703484f-8 … 1.4901161f-8 2.9802322f-8; -2.9802322f-8 2.2351742f-8 … 9.313226f-9 -1.4901161f-8], bias = Float32[0.0, 0.0]))
```

## Using the `TrainState` API {#compile_lux_model_trainstate}

Now that we saw the low-level API let's see how to train the model without any of this boilerplate. Simply follow the following steps:

1. Create a device using `reactant_device`. Remember to load `Reactant.jl` before doing this.

2. Similar to other device functions move the model, parameters, states and data to the device. Note that you might want to use [`DeviceIterator`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.DeviceIterator) to move the data loader to the device with an iterator.

3. Construct a `TrainState` using [`Training.TrainState`](/api/Lux/utilities#Lux.Training.TrainState).

4. And most importantly use [`AutoEnzyme`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoEnzyme) / [`AutoReactant`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoReactant) while calling [`Training.single_train_step!`](/api/Lux/utilities#Lux.Training.single_train_step!) or [`Training.single_train_step`](/api/Lux/utilities#Lux.Training.single_train_step).

```ansi
Iter: [   1/1000]	Loss: 13.22820187
Iter: [ 100/1000]	Loss: 2.58897138
Iter: [ 200/1000]	Loss: 1.14364541
Iter: [ 300/1000]	Loss: 0.37711841
Iter: [ 400/1000]	Loss: 0.13413586
Iter: [ 500/1000]	Loss: 0.05696228
Iter: [ 600/1000]	Loss: 0.03033170
Iter: [ 700/1000]	Loss: 0.01917117
Iter: [ 800/1000]	Loss: 0.01335680
Iter: [ 900/1000]	Loss: 0.01001790
Iter: [1000/1000]	Loss: 0.00796739
```
