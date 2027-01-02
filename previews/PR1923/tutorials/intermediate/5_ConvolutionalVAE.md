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
Epoch 1, Iter 39, Loss: 7216.4223633, Throughput: 37.205450 im/s
Epoch 1, Train Loss: 11070.1542969, Time: 134.3575s, Throughput: 37.154595 im/s
Epoch 2, Iter 39, Loss: 5941.2216797, Throughput: 3230.150128 im/s
Epoch 2, Train Loss: 6497.9423828, Time: 1.5456s, Throughput: 3229.765967 im/s
Epoch 3, Iter 39, Loss: 5580.6191406, Throughput: 3188.020522 im/s
Epoch 3, Train Loss: 5656.6049805, Time: 1.5660s, Throughput: 3187.660389 im/s
Epoch 4, Iter 39, Loss: 5164.7919922, Throughput: 3190.414413 im/s
Epoch 4, Train Loss: 5138.7221680, Time: 1.5649s, Throughput: 3190.063946 im/s
Epoch 5, Iter 39, Loss: 4615.4814453, Throughput: 3108.240915 im/s
Epoch 5, Train Loss: 4838.4458008, Time: 1.6062s, Throughput: 3107.890738 im/s
Epoch 6, Iter 39, Loss: 4759.9746094, Throughput: 3227.082378 im/s
Epoch 6, Train Loss: 4650.1240234, Time: 1.5471s, Throughput: 3226.702924 im/s
Epoch 7, Iter 39, Loss: 4418.6000977, Throughput: 3205.832053 im/s
Epoch 7, Train Loss: 4505.4985352, Time: 1.5573s, Throughput: 3205.486042 im/s
Epoch 8, Iter 39, Loss: 4331.4199219, Throughput: 3110.103854 im/s
Epoch 8, Train Loss: 4403.6748047, Time: 1.6053s, Throughput: 3109.764803 im/s
Epoch 9, Iter 39, Loss: 4206.1645508, Throughput: 3183.912951 im/s
Epoch 9, Train Loss: 4325.2631836, Time: 1.5703s, Throughput: 3178.923295 im/s
Epoch 10, Iter 39, Loss: 4273.2109375, Throughput: 3134.705667 im/s
Epoch 10, Train Loss: 4263.1875000, Time: 1.5927s, Throughput: 3134.353255 im/s
Epoch 11, Iter 39, Loss: 4368.4453125, Throughput: 3076.960973 im/s
Epoch 11, Train Loss: 4209.7885742, Time: 1.6226s, Throughput: 3076.554971 im/s
Epoch 12, Iter 39, Loss: 4193.7236328, Throughput: 3143.287419 im/s
Epoch 12, Train Loss: 4172.5893555, Time: 1.5883s, Throughput: 3142.937321 im/s
Epoch 13, Iter 39, Loss: 4105.3457031, Throughput: 3201.578615 im/s
Epoch 13, Train Loss: 4142.0043945, Time: 1.5594s, Throughput: 3201.206603 im/s
Epoch 14, Iter 39, Loss: 4092.3798828, Throughput: 3165.401905 im/s
Epoch 14, Train Loss: 4123.0126953, Time: 1.5772s, Throughput: 3165.016244 im/s
Epoch 15, Iter 39, Loss: 3789.1855469, Throughput: 3217.052213 im/s
Epoch 15, Train Loss: 4102.6831055, Time: 1.5519s, Throughput: 3216.695869 im/s
Epoch 16, Iter 39, Loss: 4103.5209961, Throughput: 3085.977067 im/s
Epoch 16, Train Loss: 4059.1723633, Time: 1.6178s, Throughput: 3085.641438 im/s
Epoch 17, Iter 39, Loss: 4242.0000000, Throughput: 3155.250162 im/s
Epoch 17, Train Loss: 4040.2551270, Time: 1.5823s, Throughput: 3154.914984 im/s
Epoch 18, Iter 39, Loss: 4039.9711914, Throughput: 3150.134686 im/s
Epoch 18, Train Loss: 4017.0148926, Time: 1.5849s, Throughput: 3149.796803 im/s
Epoch 19, Iter 39, Loss: 4029.1777344, Throughput: 3151.045863 im/s
Epoch 19, Train Loss: 4009.0107422, Time: 1.5844s, Throughput: 3150.693561 im/s
Epoch 20, Iter 39, Loss: 3933.2241211, Throughput: 3167.490698 im/s
Epoch 20, Train Loss: 3988.5429688, Time: 1.5762s, Throughput: 3167.127044 im/s
Epoch 21, Iter 39, Loss: 4106.1733398, Throughput: 3105.331169 im/s
Epoch 21, Train Loss: 3974.4982910, Time: 1.6077s, Throughput: 3105.002828 im/s
Epoch 22, Iter 39, Loss: 4043.3100586, Throughput: 3180.397486 im/s
Epoch 22, Train Loss: 3971.1594238, Time: 1.5698s, Throughput: 3180.049216 im/s
Epoch 23, Iter 39, Loss: 3989.3344727, Throughput: 3162.780691 im/s
Epoch 23, Train Loss: 3950.5585938, Time: 1.5785s, Throughput: 3162.396146 im/s
Epoch 24, Iter 39, Loss: 4046.4560547, Throughput: 3082.994436 im/s
Epoch 24, Train Loss: 3939.0256348, Time: 1.6194s, Throughput: 3082.666717 im/s
Epoch 25, Iter 39, Loss: 3803.9643555, Throughput: 3116.715759 im/s
Epoch 25, Train Loss: 3939.2995605, Time: 1.6019s, Throughput: 3116.369236 im/s
Epoch 26, Iter 39, Loss: 4108.6777344, Throughput: 3156.411238 im/s
Epoch 26, Train Loss: 3918.5336914, Time: 1.5817s, Throughput: 3156.089609 im/s
Epoch 27, Iter 39, Loss: 3925.4799805, Throughput: 3158.754064 im/s
Epoch 27, Train Loss: 3906.1469727, Time: 1.5805s, Throughput: 3158.418141 im/s
Epoch 28, Iter 39, Loss: 3888.0092773, Throughput: 3137.978758 im/s
Epoch 28, Train Loss: 3888.6994629, Time: 1.5910s, Throughput: 3137.649119 im/s
Epoch 29, Iter 39, Loss: 3767.9819336, Throughput: 3206.247855 im/s
Epoch 29, Train Loss: 3889.9438477, Time: 1.5571s, Throughput: 3205.873285 im/s
Epoch 30, Iter 39, Loss: 3938.4575195, Throughput: 3025.280388 im/s
Epoch 30, Train Loss: 3873.3493652, Time: 1.6503s, Throughput: 3024.888346 im/s
Epoch 31, Iter 39, Loss: 3860.6208496, Throughput: 3161.466938 im/s
Epoch 31, Train Loss: 3866.0268555, Time: 1.5792s, Throughput: 3161.122324 im/s
Epoch 32, Iter 39, Loss: 4072.6704102, Throughput: 3197.446310 im/s
Epoch 32, Train Loss: 3876.0344238, Time: 1.5614s, Throughput: 3197.069399 im/s
Epoch 33, Iter 39, Loss: 3848.5036621, Throughput: 3145.407127 im/s
Epoch 33, Train Loss: 3860.6745605, Time: 1.5873s, Throughput: 3145.040495 im/s
Epoch 34, Iter 39, Loss: 4046.1049805, Throughput: 3179.233182 im/s
Epoch 34, Train Loss: 3853.1413574, Time: 1.5704s, Throughput: 3178.878893 im/s
Epoch 35, Iter 39, Loss: 3825.3632812, Throughput: 3177.104774 im/s
Epoch 35, Train Loss: 3845.0537109, Time: 1.5714s, Throughput: 3176.756742 im/s
Epoch 36, Iter 39, Loss: 3833.4401855, Throughput: 3160.678064 im/s
Epoch 36, Train Loss: 3840.0361328, Time: 1.5796s, Throughput: 3160.321697 im/s
Epoch 37, Iter 39, Loss: 3827.5019531, Throughput: 3113.929521 im/s
Epoch 37, Train Loss: 3837.8500977, Time: 1.6033s, Throughput: 3113.613250 im/s
Epoch 38, Iter 39, Loss: 3911.2568359, Throughput: 3224.104349 im/s
Epoch 38, Train Loss: 3825.2504883, Time: 1.5485s, Throughput: 3223.744456 im/s
Epoch 39, Iter 39, Loss: 3780.4545898, Throughput: 3017.346176 im/s
Epoch 39, Train Loss: 3827.4387207, Time: 1.6546s, Throughput: 3017.008789 im/s
Epoch 40, Iter 39, Loss: 3880.3183594, Throughput: 3165.098536 im/s
Epoch 40, Train Loss: 3848.7138672, Time: 1.5774s, Throughput: 3164.753609 im/s
Epoch 41, Iter 39, Loss: 3577.7875977, Throughput: 3105.060846 im/s
Epoch 41, Train Loss: 3821.4418945, Time: 1.6079s, Throughput: 3104.711385 im/s
Epoch 42, Iter 39, Loss: 3672.5588379, Throughput: 3162.782602 im/s
Epoch 42, Train Loss: 3809.2683105, Time: 1.5785s, Throughput: 3162.427671 im/s
Epoch 43, Iter 39, Loss: 3614.4108887, Throughput: 3099.310058 im/s
Epoch 43, Train Loss: 3800.8801270, Time: 1.6108s, Throughput: 3098.994456 im/s
Epoch 44, Iter 39, Loss: 3862.8208008, Throughput: 3180.926558 im/s
Epoch 44, Train Loss: 3798.9675293, Time: 1.5695s, Throughput: 3180.575757 im/s
Epoch 45, Iter 39, Loss: 3797.4755859, Throughput: 3115.220277 im/s
Epoch 45, Train Loss: 3789.7224121, Time: 1.6026s, Throughput: 3114.870379 im/s
Epoch 46, Iter 39, Loss: 3923.6254883, Throughput: 3147.283200 im/s
Epoch 46, Train Loss: 3785.5104980, Time: 1.5863s, Throughput: 3146.939780 im/s
Epoch 47, Iter 39, Loss: 3642.8984375, Throughput: 3134.804225 im/s
Epoch 47, Train Loss: 3782.3557129, Time: 1.5926s, Throughput: 3134.473376 im/s
Epoch 48, Iter 39, Loss: 3891.9140625, Throughput: 3144.998923 im/s
Epoch 48, Train Loss: 3780.5761719, Time: 1.5875s, Throughput: 3144.614440 im/s
Epoch 49, Iter 39, Loss: 3811.5991211, Throughput: 3126.775214 im/s
Epoch 49, Train Loss: 3771.9724121, Time: 1.5967s, Throughput: 3126.404976 im/s
Epoch 50, Iter 39, Loss: 3721.7207031, Throughput: 3096.641853 im/s
Epoch 50, Train Loss: 3771.9423828, Time: 1.6122s, Throughput: 3096.301611 im/s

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
