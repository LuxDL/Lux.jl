---
url: /previews/PR1848/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 6905.1762695, Throughput: 29.501255 im/s
Epoch 1, Train Loss: 11068.7607422, Time: 169.4120s, Throughput: 29.466630 im/s
Epoch 2, Iter 39, Loss: 5997.3212891, Throughput: 2363.549128 im/s
Epoch 2, Train Loss: 6475.5712891, Time: 2.1122s, Throughput: 2363.386921 im/s
Epoch 3, Iter 39, Loss: 5365.2124023, Throughput: 2320.140406 im/s
Epoch 3, Train Loss: 5694.0800781, Time: 2.1517s, Throughput: 2319.979733 im/s
Epoch 4, Iter 39, Loss: 5046.6445312, Throughput: 2307.735143 im/s
Epoch 4, Train Loss: 5178.9101562, Time: 2.1633s, Throughput: 2307.581524 im/s
Epoch 5, Iter 39, Loss: 4635.1972656, Throughput: 2386.273238 im/s
Epoch 5, Train Loss: 4872.9169922, Time: 2.0921s, Throughput: 2386.116871 im/s
Epoch 6, Iter 39, Loss: 4527.3271484, Throughput: 2362.024784 im/s
Epoch 6, Train Loss: 4659.3950195, Time: 2.1136s, Throughput: 2361.847068 im/s
Epoch 7, Iter 39, Loss: 4630.4487305, Throughput: 2347.211353 im/s
Epoch 7, Train Loss: 4534.5917969, Time: 2.1269s, Throughput: 2347.032438 im/s
Epoch 8, Iter 39, Loss: 4474.2338867, Throughput: 2377.439334 im/s
Epoch 8, Train Loss: 4441.5947266, Time: 2.0999s, Throughput: 2377.263879 im/s
Epoch 9, Iter 39, Loss: 4320.6586914, Throughput: 2355.812629 im/s
Epoch 9, Train Loss: 4350.6142578, Time: 2.1192s, Throughput: 2355.655723 im/s
Epoch 10, Iter 39, Loss: 4310.2172852, Throughput: 2381.175103 im/s
Epoch 10, Train Loss: 4291.6059570, Time: 2.0966s, Throughput: 2381.004782 im/s
Epoch 11, Iter 39, Loss: 4097.5517578, Throughput: 2337.275449 im/s
Epoch 11, Train Loss: 4233.6391602, Time: 2.1360s, Throughput: 2337.123350 im/s
Epoch 12, Iter 39, Loss: 4231.2294922, Throughput: 2389.353354 im/s
Epoch 12, Train Loss: 4208.5034180, Time: 2.0894s, Throughput: 2389.173956 im/s
Epoch 13, Iter 39, Loss: 4047.0144043, Throughput: 2328.354008 im/s
Epoch 13, Train Loss: 4175.7172852, Time: 2.1442s, Throughput: 2328.171485 im/s
Epoch 14, Iter 39, Loss: 4095.1474609, Throughput: 2339.869651 im/s
Epoch 14, Train Loss: 4137.3427734, Time: 2.1336s, Throughput: 2339.690023 im/s
Epoch 15, Iter 39, Loss: 4160.5576172, Throughput: 2350.620142 im/s
Epoch 15, Train Loss: 4098.3496094, Time: 2.1239s, Throughput: 2350.447304 im/s
Epoch 16, Iter 39, Loss: 3994.3706055, Throughput: 2355.478168 im/s
Epoch 16, Train Loss: 4083.2419434, Time: 2.1195s, Throughput: 2355.300376 im/s
Epoch 17, Iter 39, Loss: 3973.0161133, Throughput: 2338.765915 im/s
Epoch 17, Train Loss: 4061.2387695, Time: 2.1346s, Throughput: 2338.585151 im/s
Epoch 18, Iter 39, Loss: 4026.8671875, Throughput: 2351.301980 im/s
Epoch 18, Train Loss: 4032.2106934, Time: 2.1232s, Throughput: 2351.125873 im/s
Epoch 19, Iter 39, Loss: 4145.7900391, Throughput: 2356.207372 im/s
Epoch 19, Train Loss: 4015.4470215, Time: 2.1188s, Throughput: 2356.011707 im/s
Epoch 20, Iter 39, Loss: 4014.1269531, Throughput: 2379.794555 im/s
Epoch 20, Train Loss: 3998.7099609, Time: 2.0978s, Throughput: 2379.636872 im/s
Epoch 21, Iter 39, Loss: 4181.5830078, Throughput: 2297.643235 im/s
Epoch 21, Train Loss: 3975.4270020, Time: 2.1728s, Throughput: 2297.476335 im/s
Epoch 22, Iter 39, Loss: 3890.7519531, Throughput: 2361.676038 im/s
Epoch 22, Train Loss: 3976.3137207, Time: 2.1139s, Throughput: 2361.513023 im/s
Epoch 23, Iter 39, Loss: 3910.7177734, Throughput: 2334.278868 im/s
Epoch 23, Train Loss: 3961.5451660, Time: 2.1387s, Throughput: 2334.113888 im/s
Epoch 24, Iter 39, Loss: 4071.1457520, Throughput: 2360.916559 im/s
Epoch 24, Train Loss: 3963.7844238, Time: 2.1146s, Throughput: 2360.733419 im/s
Epoch 25, Iter 39, Loss: 3840.4709473, Throughput: 2305.019813 im/s
Epoch 25, Train Loss: 3930.5100098, Time: 2.1659s, Throughput: 2304.826215 im/s
Epoch 26, Iter 39, Loss: 3815.1960449, Throughput: 2339.799574 im/s
Epoch 26, Train Loss: 3943.0183105, Time: 2.1337s, Throughput: 2339.632768 im/s
Epoch 27, Iter 39, Loss: 4038.2573242, Throughput: 2353.721295 im/s
Epoch 27, Train Loss: 3909.4826660, Time: 2.1210s, Throughput: 2353.561492 im/s
Epoch 28, Iter 39, Loss: 3972.2700195, Throughput: 2355.590263 im/s
Epoch 28, Train Loss: 3890.5131836, Time: 2.1194s, Throughput: 2355.405829 im/s
Epoch 29, Iter 39, Loss: 3926.6403809, Throughput: 2333.628454 im/s
Epoch 29, Train Loss: 3894.0754395, Time: 2.1393s, Throughput: 2333.448483 im/s
Epoch 30, Iter 39, Loss: 4136.1533203, Throughput: 2323.158254 im/s
Epoch 30, Train Loss: 3879.9694824, Time: 2.1489s, Throughput: 2322.999482 im/s
Epoch 31, Iter 39, Loss: 3927.5144043, Throughput: 2314.799748 im/s
Epoch 31, Train Loss: 3873.3574219, Time: 2.1567s, Throughput: 2314.624717 im/s
Epoch 32, Iter 39, Loss: 3661.8322754, Throughput: 2361.929928 im/s
Epoch 32, Train Loss: 3881.2739258, Time: 2.1137s, Throughput: 2361.757820 im/s
Epoch 33, Iter 39, Loss: 4044.7165527, Throughput: 2351.138281 im/s
Epoch 33, Train Loss: 3879.9655762, Time: 2.1234s, Throughput: 2350.973286 im/s
Epoch 34, Iter 39, Loss: 3820.6430664, Throughput: 2363.584880 im/s
Epoch 34, Train Loss: 3858.2075195, Time: 2.1122s, Throughput: 2363.417066 im/s
Epoch 35, Iter 39, Loss: 3995.3918457, Throughput: 2322.879386 im/s
Epoch 35, Train Loss: 3856.2204590, Time: 2.1492s, Throughput: 2322.714984 im/s
Epoch 36, Iter 39, Loss: 3698.6745605, Throughput: 2368.393285 im/s
Epoch 36, Train Loss: 3827.3500977, Time: 2.1079s, Throughput: 2368.223716 im/s
Epoch 37, Iter 39, Loss: 3888.3896484, Throughput: 2334.766656 im/s
Epoch 37, Train Loss: 3838.3020020, Time: 2.1383s, Throughput: 2334.612801 im/s
Epoch 38, Iter 39, Loss: 3999.5842285, Throughput: 2336.724022 im/s
Epoch 38, Train Loss: 3826.0080566, Time: 2.1365s, Throughput: 2336.560000 im/s
Epoch 39, Iter 39, Loss: 3579.1313477, Throughput: 2326.760678 im/s
Epoch 39, Train Loss: 3826.3613281, Time: 2.1456s, Throughput: 2326.602188 im/s
Epoch 40, Iter 39, Loss: 3942.4677734, Throughput: 2348.529056 im/s
Epoch 40, Train Loss: 3815.9279785, Time: 2.1257s, Throughput: 2348.355472 im/s
Epoch 41, Iter 39, Loss: 3816.4995117, Throughput: 2346.915895 im/s
Epoch 41, Train Loss: 3823.8798828, Time: 2.1272s, Throughput: 2346.747021 im/s
Epoch 42, Iter 39, Loss: 3890.8205566, Throughput: 2362.166817 im/s
Epoch 42, Train Loss: 3810.2187500, Time: 2.1135s, Throughput: 2361.992277 im/s
Epoch 43, Iter 39, Loss: 3828.0151367, Throughput: 2328.199703 im/s
Epoch 43, Train Loss: 3804.6538086, Time: 2.1443s, Throughput: 2328.043347 im/s
Epoch 44, Iter 39, Loss: 3827.4709473, Throughput: 2359.600876 im/s
Epoch 44, Train Loss: 3797.3850098, Time: 2.1158s, Throughput: 2359.426981 im/s
Epoch 45, Iter 39, Loss: 3873.5769043, Throughput: 2345.428163 im/s
Epoch 45, Train Loss: 3805.8305664, Time: 2.1286s, Throughput: 2345.251884 im/s
Epoch 46, Iter 39, Loss: 3595.4809570, Throughput: 2337.563264 im/s
Epoch 46, Train Loss: 3790.6313477, Time: 2.1357s, Throughput: 2337.394689 im/s
Epoch 47, Iter 39, Loss: 3826.3332520, Throughput: 2315.860738 im/s
Epoch 47, Train Loss: 3777.8674316, Time: 2.1557s, Throughput: 2315.697327 im/s
Epoch 48, Iter 39, Loss: 3762.7763672, Throughput: 2337.759270 im/s
Epoch 48, Train Loss: 3785.0393066, Time: 2.1356s, Throughput: 2337.549172 im/s
Epoch 49, Iter 39, Loss: 3702.0292969, Throughput: 2293.051245 im/s
Epoch 49, Train Loss: 3763.2500000, Time: 2.1772s, Throughput: 2292.898570 im/s
Epoch 50, Iter 39, Loss: 3710.6066895, Throughput: 2357.763241 im/s
Epoch 50, Train Loss: 3758.7375488, Time: 2.1174s, Throughput: 2357.561743 im/s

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
