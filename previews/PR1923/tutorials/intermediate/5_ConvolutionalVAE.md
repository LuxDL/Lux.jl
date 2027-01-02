---
url: /previews/PR1923/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7223.1708984, Throughput: 32.544108 im/s
Epoch 1, Train Loss: 11033.7988281, Time: 153.5916s, Throughput: 32.501767 im/s
Epoch 2, Iter 39, Loss: 6286.3476562, Throughput: 2356.597738 im/s
Epoch 2, Train Loss: 6490.5834961, Time: 2.1185s, Throughput: 2356.424285 im/s
Epoch 3, Iter 39, Loss: 5464.0703125, Throughput: 2325.549933 im/s
Epoch 3, Train Loss: 5655.4140625, Time: 2.1467s, Throughput: 2325.380762 im/s
Epoch 4, Iter 39, Loss: 4947.2021484, Throughput: 2318.163230 im/s
Epoch 4, Train Loss: 5166.4956055, Time: 2.1536s, Throughput: 2317.996415 im/s
Epoch 5, Iter 39, Loss: 4778.8510742, Throughput: 2342.447866 im/s
Epoch 5, Train Loss: 4869.9135742, Time: 2.1313s, Throughput: 2342.285137 im/s
Epoch 6, Iter 39, Loss: 4622.0795898, Throughput: 2381.354386 im/s
Epoch 6, Train Loss: 4662.1899414, Time: 2.0964s, Throughput: 2381.184040 im/s
Epoch 7, Iter 39, Loss: 4447.5898438, Throughput: 2364.197376 im/s
Epoch 7, Train Loss: 4530.1953125, Time: 2.1117s, Throughput: 2364.027073 im/s
Epoch 8, Iter 39, Loss: 4356.4707031, Throughput: 2396.496331 im/s
Epoch 8, Train Loss: 4426.4340820, Time: 2.0832s, Throughput: 2396.320246 im/s
Epoch 9, Iter 39, Loss: 4460.5976562, Throughput: 2371.941574 im/s
Epoch 9, Train Loss: 4357.1269531, Time: 2.1047s, Throughput: 2371.780631 im/s
Epoch 10, Iter 39, Loss: 4236.6406250, Throughput: 2329.788266 im/s
Epoch 10, Train Loss: 4282.9531250, Time: 2.1428s, Throughput: 2329.617700 im/s
Epoch 11, Iter 39, Loss: 4330.7060547, Throughput: 2366.879545 im/s
Epoch 11, Train Loss: 4243.6708984, Time: 2.1093s, Throughput: 2366.706715 im/s
Epoch 12, Iter 39, Loss: 4241.4262695, Throughput: 2339.328238 im/s
Epoch 12, Train Loss: 4191.6030273, Time: 2.1341s, Throughput: 2339.160453 im/s
Epoch 13, Iter 39, Loss: 4136.3754883, Throughput: 2397.038187 im/s
Epoch 13, Train Loss: 4153.3759766, Time: 2.0827s, Throughput: 2396.866687 im/s
Epoch 14, Iter 39, Loss: 4115.6245117, Throughput: 2334.714588 im/s
Epoch 14, Train Loss: 4142.8432617, Time: 2.1383s, Throughput: 2334.546423 im/s
Epoch 15, Iter 39, Loss: 4013.6447754, Throughput: 2396.390457 im/s
Epoch 15, Train Loss: 4093.2612305, Time: 2.0833s, Throughput: 2396.219050 im/s
Epoch 16, Iter 39, Loss: 4074.5737305, Throughput: 2362.950568 im/s
Epoch 16, Train Loss: 4080.5251465, Time: 2.1128s, Throughput: 2362.780444 im/s
Epoch 17, Iter 39, Loss: 4162.2221680, Throughput: 2346.485339 im/s
Epoch 17, Train Loss: 4057.0256348, Time: 2.1276s, Throughput: 2346.315738 im/s
Epoch 18, Iter 39, Loss: 4032.6982422, Throughput: 2366.379317 im/s
Epoch 18, Train Loss: 4032.6669922, Time: 2.1098s, Throughput: 2366.114576 im/s
Epoch 19, Iter 39, Loss: 3994.0424805, Throughput: 2365.353309 im/s
Epoch 19, Train Loss: 4024.5607910, Time: 2.1106s, Throughput: 2365.176160 im/s
Epoch 20, Iter 39, Loss: 4131.3769531, Throughput: 2376.485441 im/s
Epoch 20, Train Loss: 4004.0749512, Time: 2.1007s, Throughput: 2376.316869 im/s
Epoch 21, Iter 39, Loss: 4116.2744141, Throughput: 2341.623707 im/s
Epoch 21, Train Loss: 3991.1137695, Time: 2.1320s, Throughput: 2341.462139 im/s
Epoch 22, Iter 39, Loss: 4061.0659180, Throughput: 2367.344384 im/s
Epoch 22, Train Loss: 3981.3012695, Time: 2.1088s, Throughput: 2367.172557 im/s
Epoch 23, Iter 39, Loss: 3896.1350098, Throughput: 2346.242909 im/s
Epoch 23, Train Loss: 3955.0024414, Time: 2.1278s, Throughput: 2346.081754 im/s
Epoch 24, Iter 39, Loss: 3901.7199707, Throughput: 2408.099542 im/s
Epoch 24, Train Loss: 3935.2592773, Time: 2.0731s, Throughput: 2407.930055 im/s
Epoch 25, Iter 39, Loss: 4005.0451660, Throughput: 2339.889524 im/s
Epoch 25, Train Loss: 3937.5192871, Time: 2.1336s, Throughput: 2339.691069 im/s
Epoch 26, Iter 39, Loss: 3821.9772949, Throughput: 2368.438293 im/s
Epoch 26, Train Loss: 3928.2705078, Time: 2.1079s, Throughput: 2368.282111 im/s
Epoch 27, Iter 39, Loss: 3938.8847656, Throughput: 2394.922085 im/s
Epoch 27, Train Loss: 3910.8854980, Time: 2.0846s, Throughput: 2394.728155 im/s
Epoch 28, Iter 39, Loss: 3852.3186035, Throughput: 2338.821822 im/s
Epoch 28, Train Loss: 3897.6750488, Time: 2.1346s, Throughput: 2338.641049 im/s
Epoch 29, Iter 39, Loss: 3793.8510742, Throughput: 2378.709320 im/s
Epoch 29, Train Loss: 3882.3142090, Time: 2.0988s, Throughput: 2378.540433 im/s
Epoch 30, Iter 39, Loss: 4125.5249023, Throughput: 2324.658639 im/s
Epoch 30, Train Loss: 3877.9492188, Time: 2.1476s, Throughput: 2324.476952 im/s
Epoch 31, Iter 39, Loss: 3736.3879395, Throughput: 2377.180210 im/s
Epoch 31, Train Loss: 3875.1289062, Time: 2.1001s, Throughput: 2377.013698 im/s
Epoch 32, Iter 39, Loss: 4020.5917969, Throughput: 2359.346689 im/s
Epoch 32, Train Loss: 3880.3349609, Time: 2.1160s, Throughput: 2359.180540 im/s
Epoch 33, Iter 39, Loss: 3969.0834961, Throughput: 2392.700066 im/s
Epoch 33, Train Loss: 3870.2861328, Time: 2.0865s, Throughput: 2392.513057 im/s
Epoch 34, Iter 39, Loss: 4040.6491699, Throughput: 2358.088525 im/s
Epoch 34, Train Loss: 3858.4799805, Time: 2.1171s, Throughput: 2357.907948 im/s
Epoch 35, Iter 39, Loss: 3871.2492676, Throughput: 2379.503007 im/s
Epoch 35, Train Loss: 3845.7817383, Time: 2.0981s, Throughput: 2379.321569 im/s
Epoch 36, Iter 39, Loss: 3940.8598633, Throughput: 2371.579685 im/s
Epoch 36, Train Loss: 3846.2951660, Time: 2.1051s, Throughput: 2371.406168 im/s
Epoch 37, Iter 39, Loss: 3942.4760742, Throughput: 2357.556965 im/s
Epoch 37, Train Loss: 3846.7729492, Time: 2.1176s, Throughput: 2357.365588 im/s
Epoch 38, Iter 39, Loss: 3739.0954590, Throughput: 2318.053643 im/s
Epoch 38, Train Loss: 3825.8273926, Time: 2.1537s, Throughput: 2317.885561 im/s
Epoch 39, Iter 39, Loss: 3919.5944824, Throughput: 2343.776229 im/s
Epoch 39, Train Loss: 3818.4956055, Time: 2.1301s, Throughput: 2343.604658 im/s
Epoch 40, Iter 39, Loss: 3889.5976562, Throughput: 2369.544744 im/s
Epoch 40, Train Loss: 3819.1906738, Time: 2.1069s, Throughput: 2369.373670 im/s
Epoch 41, Iter 39, Loss: 3617.3107910, Throughput: 2378.836339 im/s
Epoch 41, Train Loss: 3809.7661133, Time: 2.0987s, Throughput: 2378.658246 im/s
Epoch 42, Iter 39, Loss: 3787.0239258, Throughput: 2348.205088 im/s
Epoch 42, Train Loss: 3809.1494141, Time: 2.1260s, Throughput: 2348.046034 im/s
Epoch 43, Iter 39, Loss: 3695.3618164, Throughput: 2368.552964 im/s
Epoch 43, Train Loss: 3799.2980957, Time: 2.1086s, Throughput: 2367.405948 im/s
Epoch 44, Iter 39, Loss: 3842.7163086, Throughput: 2389.676231 im/s
Epoch 44, Train Loss: 3789.3945312, Time: 2.0891s, Throughput: 2389.527599 im/s
Epoch 45, Iter 39, Loss: 3761.0239258, Throughput: 2346.742549 im/s
Epoch 45, Train Loss: 3797.6562500, Time: 2.1274s, Throughput: 2346.581326 im/s
Epoch 46, Iter 39, Loss: 3821.3352051, Throughput: 2330.579209 im/s
Epoch 46, Train Loss: 3800.3745117, Time: 2.1421s, Throughput: 2330.395299 im/s
Epoch 47, Iter 39, Loss: 3880.0126953, Throughput: 2386.484298 im/s
Epoch 47, Train Loss: 3778.1474609, Time: 2.0920s, Throughput: 2386.281125 im/s
Epoch 48, Iter 39, Loss: 3754.0751953, Throughput: 2303.997380 im/s
Epoch 48, Train Loss: 3766.4719238, Time: 2.1668s, Throughput: 2303.811304 im/s
Epoch 49, Iter 39, Loss: 3774.8601074, Throughput: 2329.092679 im/s
Epoch 49, Train Loss: 3770.5742188, Time: 2.1435s, Throughput: 2328.915480 im/s
Epoch 50, Iter 39, Loss: 3671.2097168, Throughput: 2356.719224 im/s
Epoch 50, Train Loss: 3779.2780762, Time: 2.1183s, Throughput: 2356.556627 im/s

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
