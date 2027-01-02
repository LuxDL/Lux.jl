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
Epoch 1, Iter 39, Loss: 7027.6406250, Throughput: 32.647418 im/s
Epoch 1, Train Loss: 11050.5068359, Time: 153.1153s, Throughput: 32.602890 im/s
Epoch 2, Iter 39, Loss: 6146.1611328, Throughput: 2309.386569 im/s
Epoch 2, Train Loss: 6459.7934570, Time: 2.1618s, Throughput: 2309.184595 im/s
Epoch 3, Iter 39, Loss: 5342.5981445, Throughput: 2399.307865 im/s
Epoch 3, Train Loss: 5627.5971680, Time: 2.0808s, Throughput: 2399.119821 im/s
Epoch 4, Iter 39, Loss: 5194.4218750, Throughput: 2390.770133 im/s
Epoch 4, Train Loss: 5145.3540039, Time: 2.0882s, Throughput: 2390.566503 im/s
Epoch 5, Iter 39, Loss: 4739.9843750, Throughput: 2326.942721 im/s
Epoch 5, Train Loss: 4851.6420898, Time: 2.1455s, Throughput: 2326.760678 im/s
Epoch 6, Iter 39, Loss: 4554.8950195, Throughput: 2386.340415 im/s
Epoch 6, Train Loss: 4650.6953125, Time: 2.0921s, Throughput: 2386.147871 im/s
Epoch 7, Iter 39, Loss: 4433.0947266, Throughput: 2352.933341 im/s
Epoch 7, Train Loss: 4511.3251953, Time: 2.1218s, Throughput: 2352.746151 im/s
Epoch 8, Iter 39, Loss: 4492.7436523, Throughput: 2401.459271 im/s
Epoch 8, Train Loss: 4409.8007812, Time: 2.0789s, Throughput: 2401.260700 im/s
Epoch 9, Iter 39, Loss: 4260.8173828, Throughput: 2363.634242 im/s
Epoch 9, Train Loss: 4331.2749023, Time: 2.1122s, Throughput: 2363.447213 im/s
Epoch 10, Iter 39, Loss: 4201.2075195, Throughput: 2388.998945 im/s
Epoch 10, Train Loss: 4285.0136719, Time: 2.0897s, Throughput: 2388.811423 im/s
Epoch 11, Iter 39, Loss: 4325.1342773, Throughput: 2335.357793 im/s
Epoch 11, Train Loss: 4230.2407227, Time: 2.1378s, Throughput: 2335.155679 im/s
Epoch 12, Iter 39, Loss: 4415.0083008, Throughput: 2375.319414 im/s
Epoch 12, Train Loss: 4194.8701172, Time: 2.1018s, Throughput: 2375.117059 im/s
Epoch 13, Iter 39, Loss: 3853.4284668, Throughput: 2338.017703 im/s
Epoch 13, Train Loss: 4151.6269531, Time: 2.1353s, Throughput: 2337.828180 im/s
Epoch 14, Iter 39, Loss: 4227.8808594, Throughput: 2375.104666 im/s
Epoch 14, Train Loss: 4125.3125000, Time: 2.1020s, Throughput: 2374.919319 im/s
Epoch 15, Iter 39, Loss: 4231.6303711, Throughput: 2333.677612 im/s
Epoch 15, Train Loss: 4092.4936523, Time: 2.1393s, Throughput: 2333.505176 im/s
Epoch 16, Iter 39, Loss: 4183.1669922, Throughput: 2332.280909 im/s
Epoch 16, Train Loss: 4075.0725098, Time: 2.1406s, Throughput: 2332.073873 im/s
Epoch 17, Iter 39, Loss: 4145.2314453, Throughput: 2368.258539 im/s
Epoch 17, Train Loss: 4043.7604980, Time: 2.1081s, Throughput: 2368.060867 im/s
Epoch 18, Iter 39, Loss: 3916.4768066, Throughput: 2363.129517 im/s
Epoch 18, Train Loss: 4026.0324707, Time: 2.1126s, Throughput: 2362.938034 im/s
Epoch 19, Iter 39, Loss: 4096.5498047, Throughput: 2371.394888 im/s
Epoch 19, Train Loss: 4022.3176270, Time: 2.1053s, Throughput: 2371.204480 im/s
Epoch 20, Iter 39, Loss: 4034.3010254, Throughput: 2365.535829 im/s
Epoch 20, Train Loss: 4009.9738770, Time: 2.1105s, Throughput: 2365.353309 im/s
Epoch 21, Iter 39, Loss: 4104.1044922, Throughput: 2371.157219 im/s
Epoch 21, Train Loss: 3984.4206543, Time: 2.1055s, Throughput: 2370.949129 im/s
Epoch 22, Iter 39, Loss: 3844.1899414, Throughput: 2368.492144 im/s
Epoch 22, Train Loss: 3973.3918457, Time: 2.1078s, Throughput: 2368.314525 im/s
Epoch 23, Iter 39, Loss: 3969.8916016, Throughput: 2406.511680 im/s
Epoch 23, Train Loss: 3951.6955566, Time: 2.0745s, Throughput: 2406.328312 im/s
Epoch 24, Iter 39, Loss: 3856.1254883, Throughput: 2348.128982 im/s
Epoch 24, Train Loss: 3954.6894531, Time: 2.1261s, Throughput: 2347.949927 im/s
Epoch 25, Iter 39, Loss: 3871.2695312, Throughput: 2369.688487 im/s
Epoch 25, Train Loss: 3945.0925293, Time: 2.1068s, Throughput: 2369.508543 im/s
Epoch 26, Iter 39, Loss: 3998.2695312, Throughput: 2379.650395 im/s
Epoch 26, Train Loss: 3928.0729980, Time: 2.0980s, Throughput: 2379.454332 im/s
Epoch 27, Iter 39, Loss: 3832.8383789, Throughput: 2359.107973 im/s
Epoch 27, Train Loss: 3904.0412598, Time: 2.1162s, Throughput: 2358.915281 im/s
Epoch 28, Iter 39, Loss: 3870.6918945, Throughput: 2321.112376 im/s
Epoch 28, Train Loss: 3892.9274902, Time: 2.1509s, Throughput: 2320.933302 im/s
Epoch 29, Iter 39, Loss: 4012.3432617, Throughput: 2317.012950 im/s
Epoch 29, Train Loss: 3908.6691895, Time: 2.1547s, Throughput: 2316.813999 im/s
Epoch 30, Iter 39, Loss: 3950.8901367, Throughput: 2384.816148 im/s
Epoch 30, Train Loss: 3889.4519043, Time: 2.0934s, Throughput: 2384.633900 im/s
Epoch 31, Iter 39, Loss: 3924.5854492, Throughput: 2355.410069 im/s
Epoch 31, Train Loss: 3886.9582520, Time: 2.1196s, Throughput: 2355.212417 im/s
Epoch 32, Iter 39, Loss: 3869.0366211, Throughput: 2363.625170 im/s
Epoch 32, Train Loss: 3874.9863281, Time: 2.1122s, Throughput: 2363.446145 im/s
Epoch 33, Iter 39, Loss: 4020.8884277, Throughput: 2328.387668 im/s
Epoch 33, Train Loss: 3851.4826660, Time: 2.1441s, Throughput: 2328.206175 im/s
Epoch 34, Iter 39, Loss: 3860.9123535, Throughput: 2371.506623 im/s
Epoch 34, Train Loss: 3859.0083008, Time: 2.1051s, Throughput: 2371.329625 im/s
Epoch 35, Iter 39, Loss: 4035.1948242, Throughput: 2327.972942 im/s
Epoch 35, Train Loss: 3863.1970215, Time: 2.1445s, Throughput: 2327.790479 im/s
Epoch 36, Iter 39, Loss: 3824.1728516, Throughput: 2385.234530 im/s
Epoch 36, Train Loss: 3849.0541992, Time: 2.0930s, Throughput: 2385.066888 im/s
Epoch 37, Iter 39, Loss: 3791.0087891, Throughput: 2369.921301 im/s
Epoch 37, Train Loss: 3829.2224121, Time: 2.1066s, Throughput: 2369.741322 im/s
Epoch 38, Iter 39, Loss: 3770.3417969, Throughput: 2345.239800 im/s
Epoch 38, Train Loss: 3826.0485840, Time: 2.1287s, Throughput: 2345.055671 im/s
Epoch 39, Iter 39, Loss: 3784.0488281, Throughput: 2353.358331 im/s
Epoch 39, Train Loss: 3836.0485840, Time: 2.1214s, Throughput: 2353.184032 im/s
Epoch 40, Iter 39, Loss: 4006.9384766, Throughput: 2355.833834 im/s
Epoch 40, Train Loss: 3839.7592773, Time: 2.1192s, Throughput: 2355.634786 im/s
Epoch 41, Iter 39, Loss: 3975.5942383, Throughput: 2388.840040 im/s
Epoch 41, Train Loss: 3808.2104492, Time: 2.0899s, Throughput: 2388.631016 im/s
Epoch 42, Iter 39, Loss: 3816.4572754, Throughput: 2355.832509 im/s
Epoch 42, Train Loss: 3812.2856445, Time: 2.1192s, Throughput: 2355.652542 im/s
Epoch 43, Iter 39, Loss: 3736.0898438, Throughput: 2386.439690 im/s
Epoch 43, Train Loss: 3803.4882812, Time: 2.0920s, Throughput: 2386.265080 im/s
Epoch 44, Iter 39, Loss: 3757.5737305, Throughput: 2276.404489 im/s
Epoch 44, Train Loss: 3800.9399414, Time: 2.1931s, Throughput: 2276.210223 im/s
Epoch 45, Iter 39, Loss: 3630.5256348, Throughput: 2355.891620 im/s
Epoch 45, Train Loss: 3783.9086914, Time: 2.1191s, Throughput: 2355.710319 im/s
Epoch 46, Iter 39, Loss: 3721.9428711, Throughput: 2369.941688 im/s
Epoch 46, Train Loss: 3783.8730469, Time: 2.1066s, Throughput: 2369.736763 im/s
Epoch 47, Iter 39, Loss: 3628.4418945, Throughput: 2331.656534 im/s
Epoch 47, Train Loss: 3773.4782715, Time: 2.1411s, Throughput: 2331.472454 im/s
Epoch 48, Iter 39, Loss: 3931.5607910, Throughput: 2386.969388 im/s
Epoch 48, Train Loss: 3775.4606934, Time: 2.0915s, Throughput: 2386.768309 im/s
Epoch 49, Iter 39, Loss: 4063.3635254, Throughput: 2344.963223 im/s
Epoch 49, Train Loss: 3782.2893066, Time: 2.1290s, Throughput: 2344.783863 im/s
Epoch 50, Iter 39, Loss: 3836.9541016, Throughput: 2369.455718 im/s
Epoch 50, Train Loss: 3765.2287598, Time: 2.1070s, Throughput: 2369.272324 im/s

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
