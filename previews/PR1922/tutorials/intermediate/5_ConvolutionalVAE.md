---
url: /previews/PR1922/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7121.6845703, Throughput: 24.008867 im/s
Epoch 1, Train Loss: 11037.2031250, Time: 208.1838s, Throughput: 23.978806 im/s
Epoch 2, Iter 39, Loss: 5807.8613281, Throughput: 2349.707158 im/s
Epoch 2, Train Loss: 6478.7578125, Time: 2.1247s, Throughput: 2349.491743 im/s
Epoch 3, Iter 39, Loss: 5320.7905273, Throughput: 2285.501946 im/s
Epoch 3, Train Loss: 5659.7084961, Time: 2.1844s, Throughput: 2285.303131 im/s
Epoch 4, Iter 39, Loss: 5012.8168945, Throughput: 2328.502637 im/s
Epoch 4, Train Loss: 5154.8662109, Time: 2.1440s, Throughput: 2328.305074 im/s
Epoch 5, Iter 39, Loss: 4737.0810547, Throughput: 2310.802137 im/s
Epoch 5, Train Loss: 4844.8417969, Time: 2.1605s, Throughput: 2310.592521 im/s
Epoch 6, Iter 39, Loss: 4684.4287109, Throughput: 2352.849260 im/s
Epoch 6, Train Loss: 4641.4780273, Time: 2.1219s, Throughput: 2352.626396 im/s
Epoch 7, Iter 39, Loss: 4434.3486328, Throughput: 2321.703827 im/s
Epoch 7, Train Loss: 4501.4008789, Time: 2.1503s, Throughput: 2321.504069 im/s
Epoch 8, Iter 39, Loss: 4328.6206055, Throughput: 2309.987094 im/s
Epoch 8, Train Loss: 4405.5034180, Time: 2.1612s, Throughput: 2309.781958 im/s
Epoch 9, Iter 39, Loss: 4245.2651367, Throughput: 2326.722928 im/s
Epoch 9, Train Loss: 4335.9204102, Time: 2.1457s, Throughput: 2326.518945 im/s
Epoch 10, Iter 39, Loss: 4202.8486328, Throughput: 2268.456600 im/s
Epoch 10, Train Loss: 4279.1997070, Time: 2.2008s, Throughput: 2268.252630 im/s
Epoch 11, Iter 39, Loss: 4263.4111328, Throughput: 2333.487752 im/s
Epoch 11, Train Loss: 4216.9682617, Time: 2.1395s, Throughput: 2333.293502 im/s
Epoch 12, Iter 39, Loss: 4089.4355469, Throughput: 2304.878480 im/s
Epoch 12, Train Loss: 4189.3666992, Time: 2.1660s, Throughput: 2304.673997 im/s
Epoch 13, Iter 39, Loss: 4025.7761230, Throughput: 2331.343174 im/s
Epoch 13, Train Loss: 4145.7729492, Time: 2.1415s, Throughput: 2331.119953 im/s
Epoch 14, Iter 39, Loss: 4138.8627930, Throughput: 2333.616489 im/s
Epoch 14, Train Loss: 4116.5122070, Time: 2.1393s, Throughput: 2333.423518 im/s
Epoch 15, Iter 39, Loss: 4096.8862305, Throughput: 2318.140645 im/s
Epoch 15, Train Loss: 4090.1049805, Time: 2.1536s, Throughput: 2317.943553 im/s
Epoch 16, Iter 39, Loss: 4065.9982910, Throughput: 2308.533071 im/s
Epoch 16, Train Loss: 4060.3530273, Time: 2.1626s, Throughput: 2308.322849 im/s
Epoch 17, Iter 39, Loss: 4006.9479980, Throughput: 2287.489752 im/s
Epoch 17, Train Loss: 4044.1210938, Time: 2.1825s, Throughput: 2287.299836 im/s
Epoch 18, Iter 39, Loss: 4063.3002930, Throughput: 2329.633770 im/s
Epoch 18, Train Loss: 4024.3188477, Time: 2.1430s, Throughput: 2329.407767 im/s
Epoch 19, Iter 39, Loss: 3715.0761719, Throughput: 2319.936548 im/s
Epoch 19, Train Loss: 4000.3364258, Time: 2.1520s, Throughput: 2319.737094 im/s
Epoch 20, Iter 39, Loss: 3764.7700195, Throughput: 2325.673405 im/s
Epoch 20, Train Loss: 3985.4870605, Time: 2.1467s, Throughput: 2325.465473 im/s
Epoch 21, Iter 39, Loss: 3944.4633789, Throughput: 2340.489537 im/s
Epoch 21, Train Loss: 3986.2707520, Time: 2.1331s, Throughput: 2340.261423 im/s
Epoch 22, Iter 39, Loss: 3839.2692871, Throughput: 2260.334133 im/s
Epoch 22, Train Loss: 3955.4755859, Time: 2.2087s, Throughput: 2260.119423 im/s
Epoch 23, Iter 39, Loss: 3985.9006348, Throughput: 2323.798202 im/s
Epoch 23, Train Loss: 3936.4074707, Time: 2.1484s, Throughput: 2323.599373 im/s
Epoch 24, Iter 39, Loss: 3985.9702148, Throughput: 2278.532449 im/s
Epoch 24, Train Loss: 3918.2617188, Time: 2.1911s, Throughput: 2278.328646 im/s
Epoch 25, Iter 39, Loss: 3918.2695312, Throughput: 2271.160817 im/s
Epoch 25, Train Loss: 3930.4763184, Time: 2.1982s, Throughput: 2270.970893 im/s
Epoch 26, Iter 39, Loss: 4002.1469727, Throughput: 2260.458098 im/s
Epoch 26, Train Loss: 3921.5205078, Time: 2.2086s, Throughput: 2260.266788 im/s
Epoch 27, Iter 39, Loss: 3911.6635742, Throughput: 2328.082175 im/s
Epoch 27, Train Loss: 3895.8981934, Time: 2.1445s, Throughput: 2327.854402 im/s
Epoch 28, Iter 39, Loss: 3895.4382324, Throughput: 2322.169375 im/s
Epoch 28, Train Loss: 3886.0285645, Time: 2.1499s, Throughput: 2321.966190 im/s
Epoch 29, Iter 39, Loss: 4018.5537109, Throughput: 2196.794359 im/s
Epoch 29, Train Loss: 3889.0541992, Time: 2.2726s, Throughput: 2196.605837 im/s
Epoch 30, Iter 39, Loss: 4026.0146484, Throughput: 2329.541497 im/s
Epoch 30, Train Loss: 3873.5830078, Time: 2.1431s, Throughput: 2329.362156 im/s
Epoch 31, Iter 39, Loss: 3783.3735352, Throughput: 2294.311589 im/s
Epoch 31, Train Loss: 3866.1645508, Time: 2.1760s, Throughput: 2294.107217 im/s
Epoch 32, Iter 39, Loss: 3829.0429688, Throughput: 2292.722818 im/s
Epoch 32, Train Loss: 3858.5957031, Time: 2.1775s, Throughput: 2292.518477 im/s
Epoch 33, Iter 39, Loss: 3978.1462402, Throughput: 2283.494680 im/s
Epoch 33, Train Loss: 3863.6701660, Time: 2.1863s, Throughput: 2283.288745 im/s
Epoch 34, Iter 39, Loss: 3939.5385742, Throughput: 2312.971160 im/s
Epoch 34, Train Loss: 3844.6535645, Time: 2.1584s, Throughput: 2312.784653 im/s
Epoch 35, Iter 39, Loss: 3959.9726562, Throughput: 2314.797701 im/s
Epoch 35, Train Loss: 3848.6130371, Time: 2.1567s, Throughput: 2314.597083 im/s
Epoch 36, Iter 39, Loss: 3785.2653809, Throughput: 2308.658306 im/s
Epoch 36, Train Loss: 3816.7294922, Time: 2.1625s, Throughput: 2308.428719 im/s
Epoch 37, Iter 39, Loss: 3723.3967285, Throughput: 2328.615546 im/s
Epoch 37, Train Loss: 3839.1679688, Time: 2.1440s, Throughput: 2328.399579 im/s
Epoch 38, Iter 39, Loss: 3782.7954102, Throughput: 2296.260862 im/s
Epoch 38, Train Loss: 3825.4514160, Time: 2.1742s, Throughput: 2296.054883 im/s
Epoch 39, Iter 39, Loss: 3957.6228027, Throughput: 2317.338884 im/s
Epoch 39, Train Loss: 3818.5117188, Time: 2.1544s, Throughput: 2317.129107 im/s
Epoch 40, Iter 39, Loss: 3858.9836426, Throughput: 2294.465458 im/s
Epoch 40, Train Loss: 3821.5007324, Time: 2.1759s, Throughput: 2294.264075 im/s
Epoch 41, Iter 39, Loss: 3690.3889160, Throughput: 2338.265226 im/s
Epoch 41, Train Loss: 3799.9467773, Time: 2.1351s, Throughput: 2338.067047 im/s
Epoch 42, Iter 39, Loss: 3720.5090332, Throughput: 2307.473443 im/s
Epoch 42, Train Loss: 3783.4035645, Time: 2.1636s, Throughput: 2307.280449 im/s
Epoch 43, Iter 39, Loss: 3822.9768066, Throughput: 2281.882800 im/s
Epoch 43, Train Loss: 3780.9375000, Time: 2.1879s, Throughput: 2281.637870 im/s
Epoch 44, Iter 39, Loss: 3955.2475586, Throughput: 2333.564212 im/s
Epoch 44, Train Loss: 3781.2099609, Time: 2.1394s, Throughput: 2333.347067 im/s
Epoch 45, Iter 39, Loss: 3778.4111328, Throughput: 2280.407055 im/s
Epoch 45, Train Loss: 3775.6013184, Time: 2.1893s, Throughput: 2280.205897 im/s
Epoch 46, Iter 39, Loss: 3728.5527344, Throughput: 2331.491147 im/s
Epoch 46, Train Loss: 3771.0651855, Time: 2.1413s, Throughput: 2331.316957 im/s
Epoch 47, Iter 39, Loss: 3698.8842773, Throughput: 2303.251229 im/s
Epoch 47, Train Loss: 3767.3330078, Time: 2.1676s, Throughput: 2303.057927 im/s
Epoch 48, Iter 39, Loss: 3691.6437988, Throughput: 2316.855017 im/s
Epoch 48, Train Loss: 3766.7150879, Time: 2.1548s, Throughput: 2316.643277 im/s
Epoch 49, Iter 39, Loss: 3681.0029297, Throughput: 2308.534344 im/s
Epoch 49, Train Loss: 3766.0788574, Time: 2.1626s, Throughput: 2308.331502 im/s
Epoch 50, Iter 39, Loss: 3749.0241699, Throughput: 2278.630148 im/s
Epoch 50, Train Loss: 3764.5573730, Time: 2.1910s, Throughput: 2278.417898 im/s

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
  CPU: 4 × INTEL(R) XEON(R) PLATINUM 8573C
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, emeraldrapids)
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
