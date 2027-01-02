---
url: /previews/PR1845/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7103.7465820, Throughput: 31.570223 im/s
Epoch 1, Train Loss: 11093.1953125, Time: 158.3305s, Throughput: 31.528978 im/s
Epoch 2, Iter 39, Loss: 5937.6225586, Throughput: 2350.278185 im/s
Epoch 2, Train Loss: 6486.4633789, Time: 2.1242s, Throughput: 2350.076645 im/s
Epoch 3, Iter 39, Loss: 5399.3349609, Throughput: 2370.073407 im/s
Epoch 3, Train Loss: 5670.2246094, Time: 2.1064s, Throughput: 2369.890990 im/s
Epoch 4, Iter 39, Loss: 4900.6083984, Throughput: 2341.124149 im/s
Epoch 4, Train Loss: 5166.6762695, Time: 2.1325s, Throughput: 2340.954013 im/s
Epoch 5, Iter 39, Loss: 4670.3090820, Throughput: 2370.883622 im/s
Epoch 5, Train Loss: 4869.1489258, Time: 2.1057s, Throughput: 2370.690076 im/s
Epoch 6, Iter 39, Loss: 4600.1621094, Throughput: 2350.572642 im/s
Epoch 6, Train Loss: 4670.5332031, Time: 2.1239s, Throughput: 2350.374482 im/s
Epoch 7, Iter 39, Loss: 4447.3149414, Throughput: 2353.212860 im/s
Epoch 7, Train Loss: 4541.7553711, Time: 2.1216s, Throughput: 2352.993100 im/s
Epoch 8, Iter 39, Loss: 4496.2236328, Throughput: 2307.428942 im/s
Epoch 8, Train Loss: 4433.6816406, Time: 2.1636s, Throughput: 2307.250702 im/s
Epoch 9, Iter 39, Loss: 4311.3837891, Throughput: 2309.679276 im/s
Epoch 9, Train Loss: 4356.7661133, Time: 2.1615s, Throughput: 2309.472157 im/s
Epoch 10, Iter 39, Loss: 4249.3505859, Throughput: 2351.854761 im/s
Epoch 10, Train Loss: 4297.6508789, Time: 2.1227s, Throughput: 2351.676459 im/s
Epoch 11, Iter 39, Loss: 4178.8662109, Throughput: 2319.348052 im/s
Epoch 11, Train Loss: 4233.7436523, Time: 2.1525s, Throughput: 2319.161544 im/s
Epoch 12, Iter 39, Loss: 4206.5605469, Throughput: 2354.322864 im/s
Epoch 12, Train Loss: 4190.6621094, Time: 2.1205s, Throughput: 2354.131747 im/s
Epoch 13, Iter 39, Loss: 4093.5065918, Throughput: 2348.570942 im/s
Epoch 13, Train Loss: 4143.5151367, Time: 2.1257s, Throughput: 2348.382864 im/s
Epoch 14, Iter 39, Loss: 4044.7583008, Throughput: 2359.495047 im/s
Epoch 14, Train Loss: 4128.8085938, Time: 2.1159s, Throughput: 2359.314255 im/s
Epoch 15, Iter 39, Loss: 4101.0175781, Throughput: 2300.006137 im/s
Epoch 15, Train Loss: 4099.5205078, Time: 2.1706s, Throughput: 2299.836620 im/s
Epoch 16, Iter 39, Loss: 4074.9868164, Throughput: 2364.177088 im/s
Epoch 16, Train Loss: 4080.8557129, Time: 2.1117s, Throughput: 2363.976628 im/s
Epoch 17, Iter 39, Loss: 4211.7495117, Throughput: 2308.914419 im/s
Epoch 17, Train Loss: 4053.5229492, Time: 2.1622s, Throughput: 2308.737222 im/s
Epoch 18, Iter 39, Loss: 4146.2763672, Throughput: 2363.768462 im/s
Epoch 18, Train Loss: 4034.7475586, Time: 2.1121s, Throughput: 2363.567004 im/s
Epoch 19, Iter 39, Loss: 4041.0129395, Throughput: 2343.955697 im/s
Epoch 19, Train Loss: 4014.6970215, Time: 2.1299s, Throughput: 2343.782001 im/s
Epoch 20, Iter 39, Loss: 4038.3552246, Throughput: 2329.921003 im/s
Epoch 20, Train Loss: 3996.3845215, Time: 2.1427s, Throughput: 2329.736160 im/s
Epoch 21, Iter 39, Loss: 3981.7980957, Throughput: 2355.071484 im/s
Epoch 21, Train Loss: 3983.4245605, Time: 2.1199s, Throughput: 2354.867003 im/s
Epoch 22, Iter 39, Loss: 3997.5268555, Throughput: 2330.525771 im/s
Epoch 22, Train Loss: 3976.8107910, Time: 2.1422s, Throughput: 2330.337461 im/s
Epoch 23, Iter 39, Loss: 3913.7998047, Throughput: 2348.019439 im/s
Epoch 23, Train Loss: 3944.2360840, Time: 2.1263s, Throughput: 2347.784326 im/s
Epoch 24, Iter 39, Loss: 3758.3020020, Throughput: 2334.893712 im/s
Epoch 24, Train Loss: 3938.5900879, Time: 2.1382s, Throughput: 2334.713546 im/s
Epoch 25, Iter 39, Loss: 3958.7131348, Throughput: 2337.791375 im/s
Epoch 25, Train Loss: 3945.1379395, Time: 2.1355s, Throughput: 2337.600845 im/s
Epoch 26, Iter 39, Loss: 3960.4050293, Throughput: 2318.986109 im/s
Epoch 26, Train Loss: 3922.4338379, Time: 2.1528s, Throughput: 2318.794266 im/s
Epoch 27, Iter 39, Loss: 3675.8054199, Throughput: 2343.686243 im/s
Epoch 27, Train Loss: 3894.8574219, Time: 2.1301s, Throughput: 2343.501308 im/s
Epoch 28, Iter 39, Loss: 3898.7319336, Throughput: 2289.912444 im/s
Epoch 28, Train Loss: 3907.3854980, Time: 2.1802s, Throughput: 2289.746665 im/s
Epoch 29, Iter 39, Loss: 4022.4570312, Throughput: 2369.528654 im/s
Epoch 29, Train Loss: 3899.0195312, Time: 2.1069s, Throughput: 2369.344176 im/s
Epoch 30, Iter 39, Loss: 3764.3100586, Throughput: 2356.082758 im/s
Epoch 30, Train Loss: 3887.4013672, Time: 2.1189s, Throughput: 2355.893740 im/s
Epoch 31, Iter 39, Loss: 3847.7915039, Throughput: 2369.547962 im/s
Epoch 31, Train Loss: 3878.1875000, Time: 2.1069s, Throughput: 2369.350075 im/s
Epoch 32, Iter 39, Loss: 3719.9404297, Throughput: 2346.572648 im/s
Epoch 32, Train Loss: 3859.6794434, Time: 2.1275s, Throughput: 2346.392779 im/s
Epoch 33, Iter 39, Loss: 3886.6093750, Throughput: 2375.125142 im/s
Epoch 33, Train Loss: 3856.6730957, Time: 2.1019s, Throughput: 2374.943294 im/s
Epoch 34, Iter 39, Loss: 3984.5314941, Throughput: 2337.207876 im/s
Epoch 34, Train Loss: 3844.1811523, Time: 2.1360s, Throughput: 2337.026048 im/s
Epoch 35, Iter 39, Loss: 3831.7260742, Throughput: 2319.717819 im/s
Epoch 35, Train Loss: 3840.5244141, Time: 2.1521s, Throughput: 2319.544356 im/s
Epoch 36, Iter 39, Loss: 3823.1386719, Throughput: 2356.249531 im/s
Epoch 36, Train Loss: 3835.4594727, Time: 2.1188s, Throughput: 2356.077190 im/s
Epoch 37, Iter 39, Loss: 3972.6784668, Throughput: 2346.434588 im/s
Epoch 37, Train Loss: 3839.8449707, Time: 2.1277s, Throughput: 2346.228449 im/s
Epoch 38, Iter 39, Loss: 3682.5434570, Throughput: 2384.473402 im/s
Epoch 38, Train Loss: 3835.0043945, Time: 2.0937s, Throughput: 2384.270572 im/s
Epoch 39, Iter 39, Loss: 3732.2314453, Throughput: 2324.077548 im/s
Epoch 39, Train Loss: 3815.6000977, Time: 2.1481s, Throughput: 2323.903433 im/s
Epoch 40, Iter 39, Loss: 3661.9868164, Throughput: 2362.745783 im/s
Epoch 40, Train Loss: 3809.8994141, Time: 2.1130s, Throughput: 2362.560227 im/s
Epoch 41, Iter 39, Loss: 3885.9941406, Throughput: 2329.142424 im/s
Epoch 41, Train Loss: 3816.2495117, Time: 2.1434s, Throughput: 2328.961072 im/s
Epoch 42, Iter 39, Loss: 3684.7719727, Throughput: 2365.845350 im/s
Epoch 42, Train Loss: 3803.2231445, Time: 2.1102s, Throughput: 2365.662515 im/s
Epoch 43, Iter 39, Loss: 3829.6447754, Throughput: 2319.360898 im/s
Epoch 43, Train Loss: 3793.8676758, Time: 2.1525s, Throughput: 2319.189544 im/s
Epoch 44, Iter 39, Loss: 3765.6982422, Throughput: 2370.886039 im/s
Epoch 44, Train Loss: 3784.7207031, Time: 2.1057s, Throughput: 2370.674239 im/s
Epoch 45, Iter 39, Loss: 3765.8591309, Throughput: 2346.659699 im/s
Epoch 45, Train Loss: 3792.5361328, Time: 2.1274s, Throughput: 2346.477713 im/s
Epoch 46, Iter 39, Loss: 3871.2380371, Throughput: 2348.744294 im/s
Epoch 46, Train Loss: 3771.5776367, Time: 2.1256s, Throughput: 2348.563039 im/s
Epoch 47, Iter 39, Loss: 3726.8803711, Throughput: 2384.176363 im/s
Epoch 47, Train Loss: 3776.3088379, Time: 2.1134s, Throughput: 2362.113253 im/s
Epoch 48, Iter 39, Loss: 3875.7587891, Throughput: 2370.638272 im/s
Epoch 48, Train Loss: 3765.6367188, Time: 2.1060s, Throughput: 2370.426516 im/s
Epoch 49, Iter 39, Loss: 3752.7402344, Throughput: 2364.459285 im/s
Epoch 49, Train Loss: 3774.4687500, Time: 2.1114s, Throughput: 2364.261980 im/s
Epoch 50, Iter 39, Loss: 3932.6328125, Throughput: 2334.139128 im/s
Epoch 50, Train Loss: 3754.8461914, Time: 2.1388s, Throughput: 2333.966624 im/s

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
