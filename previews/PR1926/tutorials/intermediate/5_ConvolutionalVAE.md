---
url: /previews/PR1926/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7306.7827148, Throughput: 31.416086 im/s
Epoch 1, Train Loss: 11036.8886719, Time: 159.1050s, Throughput: 31.375510 im/s
Epoch 2, Iter 39, Loss: 6005.6250000, Throughput: 2318.235610 im/s
Epoch 2, Train Loss: 6483.9931641, Time: 2.1535s, Throughput: 2318.068528 im/s
Epoch 3, Iter 39, Loss: 5351.8627930, Throughput: 2357.559354 im/s
Epoch 3, Train Loss: 5669.8906250, Time: 2.1176s, Throughput: 2357.396907 im/s
Epoch 4, Iter 39, Loss: 4734.2231445, Throughput: 2356.665641 im/s
Epoch 4, Train Loss: 5169.3984375, Time: 2.1184s, Throughput: 2356.508887 im/s
Epoch 5, Iter 39, Loss: 4820.4033203, Throughput: 2333.436521 im/s
Epoch 5, Train Loss: 4858.2304688, Time: 2.1395s, Throughput: 2333.272960 im/s
Epoch 6, Iter 39, Loss: 4369.6342773, Throughput: 2358.638923 im/s
Epoch 6, Train Loss: 4657.7983398, Time: 2.1166s, Throughput: 2358.462778 im/s
Epoch 7, Iter 39, Loss: 4658.2500000, Throughput: 2388.376257 im/s
Epoch 7, Train Loss: 4521.9545898, Time: 2.0903s, Throughput: 2388.223156 im/s
Epoch 8, Iter 39, Loss: 4480.1660156, Throughput: 2350.067677 im/s
Epoch 8, Train Loss: 4428.2578125, Time: 2.1243s, Throughput: 2349.905205 im/s
Epoch 9, Iter 39, Loss: 4471.7070312, Throughput: 2363.674266 im/s
Epoch 9, Train Loss: 4343.7104492, Time: 2.1121s, Throughput: 2363.507774 im/s
Epoch 10, Iter 39, Loss: 4121.2348633, Throughput: 2341.587568 im/s
Epoch 10, Train Loss: 4283.3051758, Time: 2.1320s, Throughput: 2341.431504 im/s
Epoch 11, Iter 39, Loss: 4119.3925781, Throughput: 2367.154626 im/s
Epoch 11, Train Loss: 4236.8212891, Time: 2.1090s, Throughput: 2366.995135 im/s
Epoch 12, Iter 39, Loss: 3994.5610352, Throughput: 2327.406234 im/s
Epoch 12, Train Loss: 4193.9042969, Time: 2.1450s, Throughput: 2327.241448 im/s
Epoch 13, Iter 39, Loss: 4210.0756836, Throughput: 2338.692509 im/s
Epoch 13, Train Loss: 4167.5458984, Time: 2.1347s, Throughput: 2338.536830 im/s
Epoch 14, Iter 39, Loss: 4154.2021484, Throughput: 2363.629439 im/s
Epoch 14, Train Loss: 4128.1005859, Time: 2.1121s, Throughput: 2363.479494 im/s
Epoch 15, Iter 39, Loss: 4069.2915039, Throughput: 2294.787342 im/s
Epoch 15, Train Loss: 4094.8386230, Time: 2.1755s, Throughput: 2294.610043 im/s
Epoch 16, Iter 39, Loss: 4231.7416992, Throughput: 2379.753983 im/s
Epoch 16, Train Loss: 4077.3605957, Time: 2.0979s, Throughput: 2379.568991 im/s
Epoch 17, Iter 39, Loss: 4095.9494629, Throughput: 2334.673976 im/s
Epoch 17, Train Loss: 4048.5886230, Time: 2.1384s, Throughput: 2334.504776 im/s
Epoch 18, Iter 39, Loss: 4066.5888672, Throughput: 2317.726226 im/s
Epoch 18, Train Loss: 4043.8212891, Time: 2.1540s, Throughput: 2317.533821 im/s
Epoch 19, Iter 39, Loss: 4177.1132812, Throughput: 2344.888377 im/s
Epoch 19, Train Loss: 4021.7712402, Time: 2.1290s, Throughput: 2344.715330 im/s
Epoch 20, Iter 39, Loss: 4045.2470703, Throughput: 2367.174698 im/s
Epoch 20, Train Loss: 3999.0048828, Time: 2.1090s, Throughput: 2367.002895 im/s
Epoch 21, Iter 39, Loss: 3993.5949707, Throughput: 2331.849473 im/s
Epoch 21, Train Loss: 3988.8132324, Time: 2.1409s, Throughput: 2331.694964 im/s
Epoch 22, Iter 39, Loss: 4047.8525391, Throughput: 2322.125078 im/s
Epoch 22, Train Loss: 3972.3688965, Time: 2.1499s, Throughput: 2321.964130 im/s
Epoch 23, Iter 39, Loss: 3841.8618164, Throughput: 2395.839573 im/s
Epoch 23, Train Loss: 3961.1906738, Time: 2.0838s, Throughput: 2395.666873 im/s
Epoch 24, Iter 39, Loss: 3806.6071777, Throughput: 2343.104255 im/s
Epoch 24, Train Loss: 3944.3330078, Time: 2.1307s, Throughput: 2342.931472 im/s
Epoch 25, Iter 39, Loss: 4039.0815430, Throughput: 2360.729161 im/s
Epoch 25, Train Loss: 3934.9291992, Time: 2.1147s, Throughput: 2360.567341 im/s
Epoch 26, Iter 39, Loss: 3839.7355957, Throughput: 2361.685095 im/s
Epoch 26, Train Loss: 3928.6098633, Time: 2.1139s, Throughput: 2361.536462 im/s
Epoch 27, Iter 39, Loss: 3931.6289062, Throughput: 2314.262200 im/s
Epoch 27, Train Loss: 3918.9519043, Time: 2.1572s, Throughput: 2314.090574 im/s
Epoch 28, Iter 39, Loss: 3915.9799805, Throughput: 2349.153277 im/s
Epoch 28, Train Loss: 3899.4912109, Time: 2.1252s, Throughput: 2348.980654 im/s
Epoch 29, Iter 39, Loss: 3884.8059082, Throughput: 2338.780022 im/s
Epoch 29, Train Loss: 3910.7456055, Time: 2.1346s, Throughput: 2338.623287 im/s
Epoch 30, Iter 39, Loss: 3923.6340332, Throughput: 2381.301032 im/s
Epoch 30, Train Loss: 3894.0864258, Time: 2.0965s, Throughput: 2381.121486 im/s
Epoch 31, Iter 39, Loss: 4079.9101562, Throughput: 2349.656531 im/s
Epoch 31, Train Loss: 3891.1875000, Time: 2.1247s, Throughput: 2349.503871 im/s
Epoch 32, Iter 39, Loss: 3868.0222168, Throughput: 2364.447003 im/s
Epoch 32, Train Loss: 3877.3205566, Time: 2.1114s, Throughput: 2364.291347 im/s
Epoch 33, Iter 39, Loss: 3936.6796875, Throughput: 2359.487070 im/s
Epoch 33, Train Loss: 3867.9367676, Time: 2.1159s, Throughput: 2359.316648 im/s
Epoch 34, Iter 39, Loss: 3745.6818848, Throughput: 2302.014961 im/s
Epoch 34, Train Loss: 3849.2287598, Time: 2.1687s, Throughput: 2301.851727 im/s
Epoch 35, Iter 39, Loss: 3834.5556641, Throughput: 2395.465697 im/s
Epoch 35, Train Loss: 3865.2126465, Time: 2.0841s, Throughput: 2395.300450 im/s
Epoch 36, Iter 39, Loss: 3749.1164551, Throughput: 2351.350829 im/s
Epoch 36, Train Loss: 3853.2255859, Time: 2.1232s, Throughput: 2351.126929 im/s
Epoch 37, Iter 39, Loss: 3839.9365234, Throughput: 2372.039655 im/s
Epoch 37, Train Loss: 3831.0917969, Time: 2.1047s, Throughput: 2371.885147 im/s
Epoch 38, Iter 39, Loss: 3921.7998047, Throughput: 2344.747364 im/s
Epoch 38, Train Loss: 3829.2780762, Time: 2.1292s, Throughput: 2344.576701 im/s
Epoch 39, Iter 39, Loss: 3750.3244629, Throughput: 2358.964182 im/s
Epoch 39, Train Loss: 3827.2988281, Time: 2.1163s, Throughput: 2358.803667 im/s
Epoch 40, Iter 39, Loss: 3693.8579102, Throughput: 2363.377851 im/s
Epoch 40, Train Loss: 3822.8417969, Time: 2.1124s, Throughput: 2363.226871 im/s
Epoch 41, Iter 39, Loss: 3812.9038086, Throughput: 2329.181548 im/s
Epoch 41, Train Loss: 3818.2182617, Time: 2.1434s, Throughput: 2329.005630 im/s
Epoch 42, Iter 39, Loss: 3786.8608398, Throughput: 2357.461406 im/s
Epoch 42, Train Loss: 3810.3901367, Time: 2.1177s, Throughput: 2357.294460 im/s
Epoch 43, Iter 39, Loss: 3862.0368652, Throughput: 2345.634161 im/s
Epoch 43, Train Loss: 3809.2863770, Time: 2.1283s, Throughput: 2345.480973 im/s
Epoch 44, Iter 39, Loss: 3811.4592285, Throughput: 2331.091665 im/s
Epoch 44, Train Loss: 3792.4743652, Time: 2.1418s, Throughput: 2330.695433 im/s
Epoch 45, Iter 39, Loss: 3950.4394531, Throughput: 2387.735378 im/s
Epoch 45, Train Loss: 3791.5500488, Time: 2.0908s, Throughput: 2387.580180 im/s
Epoch 46, Iter 39, Loss: 3802.2326660, Throughput: 2312.709548 im/s
Epoch 46, Train Loss: 3788.3862305, Time: 2.1587s, Throughput: 2312.547859 im/s
Epoch 47, Iter 39, Loss: 3716.7722168, Throughput: 2369.013636 im/s
Epoch 47, Train Loss: 3788.4631348, Time: 2.1074s, Throughput: 2368.841567 im/s
Epoch 48, Iter 39, Loss: 3810.2409668, Throughput: 2310.870232 im/s
Epoch 48, Train Loss: 3785.7595215, Time: 2.1604s, Throughput: 2310.698089 im/s
Epoch 49, Iter 39, Loss: 3838.5126953, Throughput: 2385.801208 im/s
Epoch 49, Train Loss: 3774.7058105, Time: 2.0926s, Throughput: 2385.603859 im/s
Epoch 50, Iter 39, Loss: 3854.3879395, Throughput: 2353.295115 im/s
Epoch 50, Train Loss: 3776.7426758, Time: 2.1214s, Throughput: 2353.123206 im/s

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
