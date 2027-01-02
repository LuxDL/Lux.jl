---
url: /previews/PR1924/tutorials/intermediate/5_ConvolutionalVAE.md
---

# Convolutional VAE for MNIST {#Convolutional-VAE-Tutorial}

Convolutional variational autoencoder (CVAE) implementation in MLX using MNIST. This is based on the [CVAE implementation in MLX](https://github.com/ml-explore/mlx-examples/blob/main/cvae/).

```
false
```

## Model Definition {#Model-Definition}

First we will define the encoder.It maps the input to a normal distribution in latent space and sample a latent vector from that distribution.

Similarly we define the decoder.

## Loading MNIST {#Loading-MNIST}

## Helper Functions {#Helper-Functions}

Generate an Image Grid from a list of images

```
reconstruct_images (generic function with 1 method)
```

## Training the Model {#Training-the-Model}

```
Total Trainable Parameters: 0.0725 M
Epoch 1, Iter 39, Loss: 7138.4965820, Throughput: 32.524796 im/s
Epoch 1, Train Loss: 11042.0478516, Time: 153.6879s, Throughput: 32.481407 im/s
Epoch 2, Iter 39, Loss: 6139.0385742, Throughput: 2345.261866 im/s
Epoch 2, Train Loss: 6448.0532227, Time: 2.1287s, Throughput: 2345.072480 im/s
Epoch 3, Iter 39, Loss: 5215.2060547, Throughput: 2355.281300 im/s
Epoch 3, Train Loss: 5622.4555664, Time: 2.1196s, Throughput: 2355.111219 im/s
Epoch 4, Iter 39, Loss: 4883.3398438, Throughput: 2403.059225 im/s
Epoch 4, Train Loss: 5121.4877930, Time: 2.0775s, Throughput: 2402.877762 im/s
Epoch 5, Iter 39, Loss: 4588.6552734, Throughput: 2363.901630 im/s
Epoch 5, Train Loss: 4824.2426758, Time: 2.1119s, Throughput: 2363.729235 im/s
Epoch 6, Iter 39, Loss: 4652.7714844, Throughput: 2413.379115 im/s
Epoch 6, Train Loss: 4641.6733398, Time: 2.0686s, Throughput: 2413.196091 im/s
Epoch 7, Iter 39, Loss: 4354.8676758, Throughput: 2381.099011 im/s
Epoch 7, Train Loss: 4490.9609375, Time: 2.0967s, Throughput: 2380.921662 im/s
Epoch 8, Iter 39, Loss: 4264.5673828, Throughput: 2377.940198 im/s
Epoch 8, Train Loss: 4403.5322266, Time: 2.0995s, Throughput: 2377.760079 im/s
Epoch 9, Iter 39, Loss: 4296.3989258, Throughput: 2369.979781 im/s
Epoch 9, Train Loss: 4325.2133789, Time: 2.1065s, Throughput: 2369.809985 im/s
Epoch 10, Iter 39, Loss: 4120.0195312, Throughput: 2358.193166 im/s
Epoch 10, Train Loss: 4262.7797852, Time: 2.1170s, Throughput: 2358.019212 im/s
Epoch 11, Iter 39, Loss: 4258.2260742, Throughput: 2384.225231 im/s
Epoch 11, Train Loss: 4214.3696289, Time: 2.0939s, Throughput: 2384.046330 im/s
Epoch 12, Iter 39, Loss: 4142.8554688, Throughput: 2372.838846 im/s
Epoch 12, Train Loss: 4176.8413086, Time: 2.1040s, Throughput: 2372.658423 im/s
Epoch 13, Iter 39, Loss: 4251.9619141, Throughput: 2408.707342 im/s
Epoch 13, Train Loss: 4141.0849609, Time: 2.0726s, Throughput: 2408.528349 im/s
Epoch 14, Iter 39, Loss: 4048.8862305, Throughput: 2366.357922 im/s
Epoch 14, Train Loss: 4111.5991211, Time: 2.1097s, Throughput: 2366.173937 im/s
Epoch 15, Iter 39, Loss: 4009.3256836, Throughput: 2373.977675 im/s
Epoch 15, Train Loss: 4088.1433105, Time: 2.1030s, Throughput: 2373.784430 im/s
Epoch 16, Iter 39, Loss: 4411.7285156, Throughput: 2380.380301 im/s
Epoch 16, Train Loss: 4062.8493652, Time: 2.0973s, Throughput: 2380.190883 im/s
Epoch 17, Iter 39, Loss: 4215.8671875, Throughput: 2353.717855 im/s
Epoch 17, Train Loss: 4049.2236328, Time: 2.1211s, Throughput: 2353.525778 im/s
Epoch 18, Iter 39, Loss: 3965.4663086, Throughput: 2347.506095 im/s
Epoch 18, Train Loss: 4038.9548340, Time: 2.1267s, Throughput: 2347.333978 im/s
Epoch 19, Iter 39, Loss: 4010.4299316, Throughput: 2393.268931 im/s
Epoch 19, Train Loss: 4007.7426758, Time: 2.0860s, Throughput: 2393.094414 im/s
Epoch 20, Iter 39, Loss: 4011.4223633, Throughput: 2361.173481 im/s
Epoch 20, Train Loss: 3978.0681152, Time: 2.1144s, Throughput: 2360.981516 im/s
Epoch 21, Iter 39, Loss: 3892.8867188, Throughput: 2387.945607 im/s
Epoch 21, Train Loss: 3975.3000488, Time: 2.0907s, Throughput: 2387.761518 im/s
Epoch 22, Iter 39, Loss: 4074.5913086, Throughput: 2344.260646 im/s
Epoch 22, Train Loss: 3966.2299805, Time: 2.1296s, Throughput: 2344.105538 im/s
Epoch 23, Iter 39, Loss: 4013.9902344, Throughput: 2371.368030 im/s
Epoch 23, Train Loss: 3954.4636230, Time: 2.1053s, Throughput: 2371.201258 im/s
Epoch 24, Iter 39, Loss: 4032.6762695, Throughput: 2338.106471 im/s
Epoch 24, Train Loss: 3948.2075195, Time: 2.1352s, Throughput: 2337.933380 im/s
Epoch 25, Iter 39, Loss: 3745.2324219, Throughput: 2343.956747 im/s
Epoch 25, Train Loss: 3932.6069336, Time: 2.1299s, Throughput: 2343.791709 im/s
Epoch 26, Iter 39, Loss: 3870.0727539, Throughput: 2353.312836 im/s
Epoch 26, Train Loss: 3913.5493164, Time: 2.1214s, Throughput: 2353.146478 im/s
Epoch 27, Iter 39, Loss: 3947.0908203, Throughput: 2338.385612 im/s
Epoch 27, Train Loss: 3904.7092285, Time: 2.1350s, Throughput: 2338.226841 im/s
Epoch 28, Iter 39, Loss: 3961.8403320, Throughput: 2362.645270 im/s
Epoch 28, Train Loss: 3895.3361816, Time: 2.1130s, Throughput: 2362.471991 im/s
Epoch 29, Iter 39, Loss: 3886.9150391, Throughput: 2291.888866 im/s
Epoch 29, Train Loss: 3885.9323730, Time: 2.1783s, Throughput: 2291.722550 im/s
Epoch 30, Iter 39, Loss: 3906.2067871, Throughput: 2352.997595 im/s
Epoch 30, Train Loss: 3881.8825684, Time: 2.1217s, Throughput: 2352.821235 im/s
Epoch 31, Iter 39, Loss: 3926.9196777, Throughput: 2379.213964 im/s
Epoch 31, Train Loss: 3877.3051758, Time: 2.0983s, Throughput: 2379.041761 im/s
Epoch 32, Iter 39, Loss: 3901.2949219, Throughput: 2385.830569 im/s
Epoch 32, Train Loss: 3869.8449707, Time: 2.0925s, Throughput: 2385.650611 im/s
Epoch 33, Iter 39, Loss: 3619.1171875, Throughput: 2363.161790 im/s
Epoch 33, Train Loss: 3860.4736328, Time: 2.1126s, Throughput: 2362.960435 im/s
Epoch 34, Iter 39, Loss: 3887.5815430, Throughput: 2343.666306 im/s
Epoch 34, Train Loss: 3848.8566895, Time: 2.1301s, Throughput: 2343.512325 im/s
Epoch 35, Iter 39, Loss: 3792.7106934, Throughput: 2367.627338 im/s
Epoch 35, Train Loss: 3844.4418945, Time: 2.1086s, Throughput: 2367.462162 im/s
Epoch 36, Iter 39, Loss: 3912.4194336, Throughput: 2408.725907 im/s
Epoch 36, Train Loss: 3839.3417969, Time: 2.0726s, Throughput: 2408.541094 im/s
Epoch 37, Iter 39, Loss: 3742.6796875, Throughput: 2325.228400 im/s
Epoch 37, Train Loss: 3831.9479980, Time: 2.1470s, Throughput: 2325.069086 im/s
Epoch 38, Iter 39, Loss: 3646.7412109, Throughput: 2381.146670 im/s
Epoch 38, Train Loss: 3827.9414062, Time: 2.0966s, Throughput: 2380.960379 im/s
Epoch 39, Iter 39, Loss: 3869.8242188, Throughput: 2328.225851 im/s
Epoch 39, Train Loss: 3811.9379883, Time: 2.1443s, Throughput: 2328.052148 im/s
Epoch 40, Iter 39, Loss: 3819.4038086, Throughput: 2364.408821 im/s
Epoch 40, Train Loss: 3817.1157227, Time: 2.1115s, Throughput: 2364.201647 im/s
Epoch 41, Iter 39, Loss: 3820.4614258, Throughput: 2342.774442 im/s
Epoch 41, Train Loss: 3809.9848633, Time: 2.1310s, Throughput: 2342.612715 im/s
Epoch 42, Iter 39, Loss: 3870.3969727, Throughput: 2325.870780 im/s
Epoch 42, Train Loss: 3800.9150391, Time: 2.1465s, Throughput: 2325.692004 im/s
Epoch 43, Iter 39, Loss: 3842.6733398, Throughput: 2398.512453 im/s
Epoch 43, Train Loss: 3803.4431152, Time: 2.0814s, Throughput: 2398.342940 im/s
Epoch 44, Iter 39, Loss: 3903.7387695, Throughput: 2364.178156 im/s
Epoch 44, Train Loss: 3800.3725586, Time: 2.1117s, Throughput: 2364.008923 im/s
Epoch 45, Iter 39, Loss: 3704.9201660, Throughput: 2381.868011 im/s
Epoch 45, Train Loss: 3794.2507324, Time: 2.0960s, Throughput: 2381.691630 im/s
Epoch 46, Iter 39, Loss: 3860.7722168, Throughput: 2355.289248 im/s
Epoch 46, Train Loss: 3788.6823730, Time: 2.1196s, Throughput: 2355.129233 im/s
Epoch 47, Iter 39, Loss: 3902.3503418, Throughput: 2361.808970 im/s
Epoch 47, Train Loss: 3775.7912598, Time: 2.1138s, Throughput: 2361.624627 im/s
Epoch 48, Iter 39, Loss: 3775.3754883, Throughput: 2392.405348 im/s
Epoch 48, Train Loss: 3773.1743164, Time: 2.0868s, Throughput: 2392.204719 im/s
Epoch 49, Iter 39, Loss: 3897.2714844, Throughput: 2350.934483 im/s
Epoch 49, Train Loss: 3782.9069824, Time: 2.1236s, Throughput: 2350.755000 im/s
Epoch 50, Iter 39, Loss: 3874.0324707, Throughput: 2399.658464 im/s
Epoch 50, Train Loss: 3784.5593262, Time: 2.0804s, Throughput: 2399.481090 im/s

```

***

## Appendix {#Appendix}

```
Julia Version 1.13.5
Commit f7631d18750 (2026-12-10 07:42 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × AMD EPYC 9V74 80-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver4)
  GC: Built with stock GC
Threads: 4 default, 1 interactive, 4 GC (on 4 virtual cores)
Environment:
  JULIA_DEBUG = Literate
  LD_LIBRARY_PATH = 
  JULIA_NUM_THREADS = 4
  JULIA_CPU_HARD_MEMORY_LIMIT = 100%
  JULIA_PKG_PRECOMPILE_AUTO = 0

```

***

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*
