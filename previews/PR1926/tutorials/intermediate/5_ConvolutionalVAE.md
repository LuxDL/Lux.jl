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
Epoch 1, Iter 39, Loss: 7150.7797852, Throughput: 38.946646 im/s
Epoch 1, Train Loss: 11081.9091797, Time: 128.3446s, Throughput: 38.895286 im/s
Epoch 2, Iter 39, Loss: 5995.3227539, Throughput: 3010.199381 im/s
Epoch 2, Train Loss: 6460.8471680, Time: 1.6585s, Throughput: 3009.876570 im/s
Epoch 3, Iter 39, Loss: 5354.1533203, Throughput: 3161.779160 im/s
Epoch 3, Train Loss: 5636.8310547, Time: 1.5790s, Throughput: 3161.436387 im/s
Epoch 4, Iter 39, Loss: 4990.1357422, Throughput: 2797.115240 im/s
Epoch 4, Train Loss: 5148.8061523, Time: 1.7849s, Throughput: 2796.872377 im/s
Epoch 5, Iter 39, Loss: 4680.0981445, Throughput: 3263.263841 im/s
Epoch 5, Train Loss: 4855.8696289, Time: 1.5299s, Throughput: 3262.896678 im/s
Epoch 6, Iter 39, Loss: 4524.3300781, Throughput: 3174.278383 im/s
Epoch 6, Train Loss: 4650.5102539, Time: 1.5728s, Throughput: 3173.908839 im/s
Epoch 7, Iter 39, Loss: 4546.3208008, Throughput: 3167.794046 im/s
Epoch 7, Train Loss: 4517.5546875, Time: 1.5760s, Throughput: 3167.432239 im/s
Epoch 8, Iter 39, Loss: 4349.6791992, Throughput: 3075.377809 im/s
Epoch 8, Train Loss: 4410.5869141, Time: 1.6234s, Throughput: 3075.076546 im/s
Epoch 9, Iter 39, Loss: 4237.7495117, Throughput: 3156.213781 im/s
Epoch 9, Train Loss: 4349.8154297, Time: 1.5818s, Throughput: 3155.876495 im/s
Epoch 10, Iter 39, Loss: 4276.9975586, Throughput: 3201.383298 im/s
Epoch 10, Train Loss: 4289.4384766, Time: 1.5595s, Throughput: 3201.040694 im/s
Epoch 11, Iter 39, Loss: 4228.1762695, Throughput: 3101.740235 im/s
Epoch 11, Train Loss: 4227.7993164, Time: 1.6096s, Throughput: 3101.404843 im/s
Epoch 12, Iter 39, Loss: 4160.1240234, Throughput: 3090.755642 im/s
Epoch 12, Train Loss: 4206.5166016, Time: 1.6153s, Throughput: 3090.424446 im/s
Epoch 13, Iter 39, Loss: 4119.7578125, Throughput: 3173.918943 im/s
Epoch 13, Train Loss: 4163.7187500, Time: 1.5730s, Throughput: 3173.575938 im/s
Epoch 14, Iter 39, Loss: 4065.5981445, Throughput: 3101.167815 im/s
Epoch 14, Train Loss: 4103.7578125, Time: 1.6099s, Throughput: 3100.722797 im/s
Epoch 15, Iter 39, Loss: 4243.5541992, Throughput: 3152.126495 im/s
Epoch 15, Train Loss: 4101.9775391, Time: 1.5839s, Throughput: 3151.765886 im/s
Epoch 16, Iter 39, Loss: 4085.2602539, Throughput: 3104.452679 im/s
Epoch 16, Train Loss: 4071.6767578, Time: 1.6082s, Throughput: 3104.124523 im/s
Epoch 17, Iter 39, Loss: 3953.7380371, Throughput: 3162.977060 im/s
Epoch 17, Train Loss: 4063.1262207, Time: 1.5784s, Throughput: 3162.638327 im/s
Epoch 18, Iter 39, Loss: 3955.7812500, Throughput: 3138.647652 im/s
Epoch 18, Train Loss: 4021.0217285, Time: 1.5907s, Throughput: 3138.337630 im/s
Epoch 19, Iter 39, Loss: 4043.3605957, Throughput: 2972.532855 im/s
Epoch 19, Train Loss: 4017.5437012, Time: 1.6796s, Throughput: 2972.198242 im/s
Epoch 20, Iter 39, Loss: 4079.2705078, Throughput: 3149.266193 im/s
Epoch 20, Train Loss: 4002.5092773, Time: 1.5853s, Throughput: 3148.930390 im/s
Epoch 21, Iter 39, Loss: 3937.3305664, Throughput: 3143.331304 im/s
Epoch 21, Train Loss: 3982.3369141, Time: 1.5883s, Throughput: 3142.996766 im/s
Epoch 22, Iter 39, Loss: 3872.3281250, Throughput: 3041.676700 im/s
Epoch 22, Train Loss: 3959.0556641, Time: 1.6414s, Throughput: 3041.332083 im/s
Epoch 23, Iter 39, Loss: 4048.7568359, Throughput: 3205.992568 im/s
Epoch 23, Train Loss: 3966.7194824, Time: 1.5573s, Throughput: 3205.644560 im/s
Epoch 24, Iter 39, Loss: 3769.9006348, Throughput: 3217.083848 im/s
Epoch 24, Train Loss: 3945.5993652, Time: 1.5519s, Throughput: 3216.735404 im/s
Epoch 25, Iter 39, Loss: 4058.1340332, Throughput: 3221.755327 im/s
Epoch 25, Train Loss: 3933.8474121, Time: 1.5496s, Throughput: 3221.407853 im/s
Epoch 26, Iter 39, Loss: 3875.4633789, Throughput: 3193.567702 im/s
Epoch 26, Train Loss: 3931.9816895, Time: 1.5633s, Throughput: 3193.212159 im/s
Epoch 27, Iter 39, Loss: 4057.3115234, Throughput: 3249.390691 im/s
Epoch 27, Train Loss: 3906.4348145, Time: 1.5364s, Throughput: 3249.056893 im/s
Epoch 28, Iter 39, Loss: 3967.0878906, Throughput: 3185.410190 im/s
Epoch 28, Train Loss: 3907.2812500, Time: 1.5673s, Throughput: 3185.025937 im/s
Epoch 29, Iter 39, Loss: 3894.2197266, Throughput: 3135.593851 im/s
Epoch 29, Train Loss: 3889.7419434, Time: 1.5922s, Throughput: 3135.264713 im/s
Epoch 30, Iter 39, Loss: 3780.4482422, Throughput: 3182.565140 im/s
Epoch 30, Train Loss: 3883.7651367, Time: 1.5687s, Throughput: 3182.189795 im/s
Epoch 31, Iter 39, Loss: 3851.1328125, Throughput: 3182.692854 im/s
Epoch 31, Train Loss: 3878.6218262, Time: 1.5687s, Throughput: 3182.350369 im/s
Epoch 32, Iter 39, Loss: 3782.5468750, Throughput: 3100.301778 im/s
Epoch 32, Train Loss: 3868.5139160, Time: 1.6104s, Throughput: 3099.939619 im/s
Epoch 33, Iter 39, Loss: 3906.4001465, Throughput: 3109.267448 im/s
Epoch 33, Train Loss: 3856.1606445, Time: 1.6057s, Throughput: 3108.922579 im/s
Epoch 34, Iter 39, Loss: 3775.7866211, Throughput: 3298.846830 im/s
Epoch 34, Train Loss: 3860.9099121, Time: 1.5134s, Throughput: 3298.491364 im/s
Epoch 35, Iter 39, Loss: 4084.6716309, Throughput: 3157.363663 im/s
Epoch 35, Train Loss: 3842.2043457, Time: 1.5812s, Throughput: 3157.011851 im/s
Epoch 36, Iter 39, Loss: 3975.8681641, Throughput: 3120.276836 im/s
Epoch 36, Train Loss: 3836.7248535, Time: 1.6000s, Throughput: 3119.923942 im/s
Epoch 37, Iter 39, Loss: 3722.8107910, Throughput: 3159.667374 im/s
Epoch 37, Train Loss: 3840.1911621, Time: 1.5801s, Throughput: 3159.317432 im/s
Epoch 38, Iter 39, Loss: 3937.9140625, Throughput: 3064.724154 im/s
Epoch 38, Train Loss: 3844.4694824, Time: 1.6290s, Throughput: 3064.404344 im/s
Epoch 39, Iter 39, Loss: 3782.3945312, Throughput: 3196.446618 im/s
Epoch 39, Train Loss: 3831.0131836, Time: 1.5619s, Throughput: 3196.103118 im/s
Epoch 40, Iter 39, Loss: 3863.2443848, Throughput: 3111.515355 im/s
Epoch 40, Train Loss: 3815.7473145, Time: 1.6045s, Throughput: 3111.187555 im/s
Epoch 41, Iter 39, Loss: 3808.0693359, Throughput: 3160.613655 im/s
Epoch 41, Train Loss: 3798.5004883, Time: 1.5796s, Throughput: 3160.275428 im/s
Epoch 42, Iter 39, Loss: 3735.1228027, Throughput: 3090.520239 im/s
Epoch 42, Train Loss: 3793.7729492, Time: 1.6154s, Throughput: 3090.214178 im/s
Epoch 43, Iter 39, Loss: 3791.0029297, Throughput: 3205.282888 im/s
Epoch 43, Train Loss: 3797.9492188, Time: 1.5576s, Throughput: 3204.935034 im/s
Epoch 44, Iter 39, Loss: 3738.1499023, Throughput: 3151.940961 im/s
Epoch 44, Train Loss: 3800.8806152, Time: 1.5840s, Throughput: 3151.600792 im/s
Epoch 45, Iter 39, Loss: 3841.7250977, Throughput: 3176.467578 im/s
Epoch 45, Train Loss: 3802.4494629, Time: 1.5717s, Throughput: 3176.136549 im/s
Epoch 46, Iter 39, Loss: 3761.6074219, Throughput: 3040.095197 im/s
Epoch 46, Train Loss: 3786.5856934, Time: 1.6422s, Throughput: 3039.782271 im/s
Epoch 47, Iter 39, Loss: 3636.6582031, Throughput: 3062.467622 im/s
Epoch 47, Train Loss: 3781.7531738, Time: 1.6303s, Throughput: 3061.923038 im/s
Epoch 48, Iter 39, Loss: 3672.2175293, Throughput: 3074.736058 im/s
Epoch 48, Train Loss: 3770.1130371, Time: 1.6238s, Throughput: 3074.349602 im/s
Epoch 49, Iter 39, Loss: 3735.0246582, Throughput: 3149.979715 im/s
Epoch 49, Train Loss: 3762.2817383, Time: 1.5849s, Throughput: 3149.635706 im/s
Epoch 50, Iter 39, Loss: 3781.1020508, Throughput: 3225.287349 im/s
Epoch 50, Train Loss: 3784.1262207, Time: 1.5479s, Throughput: 3224.922722 im/s

```

***

## Appendix {#Appendix}

```
Julia Version 1.13.6
Commit e9123f2d814 (2026-12-28 16:20 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × AMD EPYC 9V45 96-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver5)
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
