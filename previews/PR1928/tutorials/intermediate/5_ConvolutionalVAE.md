---
url: /previews/PR1928/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7118.2226562, Throughput: 33.245528 im/s
Epoch 1, Train Loss: 11084.1191406, Time: 150.3576s, Throughput: 33.200846 im/s
Epoch 2, Iter 39, Loss: 6094.0693359, Throughput: 2345.499890 im/s
Epoch 2, Train Loss: 6477.9926758, Time: 2.1285s, Throughput: 2345.345668 im/s
Epoch 3, Iter 39, Loss: 5391.9497070, Throughput: 2359.241946 im/s
Epoch 3, Train Loss: 5669.4389648, Time: 2.1161s, Throughput: 2359.070230 im/s
Epoch 4, Iter 39, Loss: 4835.9980469, Throughput: 2431.885838 im/s
Epoch 4, Train Loss: 5167.6572266, Time: 2.0529s, Throughput: 2431.716375 im/s
Epoch 5, Iter 39, Loss: 4897.1518555, Throughput: 2336.752448 im/s
Epoch 5, Train Loss: 4863.6645508, Time: 2.1365s, Throughput: 2336.581903 im/s
Epoch 6, Iter 39, Loss: 4553.5371094, Throughput: 2401.447978 im/s
Epoch 6, Train Loss: 4661.9169922, Time: 2.0789s, Throughput: 2401.288515 im/s
Epoch 7, Iter 39, Loss: 4371.9960938, Throughput: 2344.090054 im/s
Epoch 7, Train Loss: 4515.3847656, Time: 2.1298s, Throughput: 2343.923685 im/s
Epoch 8, Iter 39, Loss: 4311.8486328, Throughput: 2419.577692 im/s
Epoch 8, Train Loss: 4418.6279297, Time: 2.0633s, Throughput: 2419.392328 im/s
Epoch 9, Iter 39, Loss: 4139.7280273, Throughput: 2396.927876 im/s
Epoch 9, Train Loss: 4352.4052734, Time: 2.0828s, Throughput: 2396.744869 im/s
Epoch 10, Iter 39, Loss: 4252.8476562, Throughput: 2380.480163 im/s
Epoch 10, Train Loss: 4277.5444336, Time: 2.0972s, Throughput: 2380.308589 im/s
Epoch 11, Iter 39, Loss: 4174.1943359, Throughput: 2394.589300 im/s
Epoch 11, Train Loss: 4244.4252930, Time: 2.0848s, Throughput: 2394.432936 im/s
Epoch 12, Iter 39, Loss: 3947.4931641, Throughput: 2354.658056 im/s
Epoch 12, Train Loss: 4198.8779297, Time: 2.1202s, Throughput: 2354.498126 im/s
Epoch 13, Iter 39, Loss: 4245.9130859, Throughput: 2393.145016 im/s
Epoch 13, Train Loss: 4162.3115234, Time: 2.0861s, Throughput: 2392.984465 im/s
Epoch 14, Iter 39, Loss: 4194.2675781, Throughput: 2363.293022 im/s
Epoch 14, Train Loss: 4139.7553711, Time: 2.1124s, Throughput: 2363.134051 im/s
Epoch 15, Iter 39, Loss: 4124.8457031, Throughput: 2399.519037 im/s
Epoch 15, Train Loss: 4108.7407227, Time: 2.0806s, Throughput: 2399.348282 im/s
Epoch 16, Iter 39, Loss: 4073.4235840, Throughput: 2381.215724 im/s
Epoch 16, Train Loss: 4076.5905762, Time: 2.0966s, Throughput: 2381.043231 im/s
Epoch 17, Iter 39, Loss: 4117.5224609, Throughput: 2382.558068 im/s
Epoch 17, Train Loss: 4066.8854980, Time: 2.0954s, Throughput: 2382.400019 im/s
Epoch 18, Iter 39, Loss: 3786.3334961, Throughput: 2412.380884 im/s
Epoch 18, Train Loss: 4032.1699219, Time: 2.0695s, Throughput: 2412.207181 im/s
Epoch 19, Iter 39, Loss: 4044.5051270, Throughput: 2342.993084 im/s
Epoch 19, Train Loss: 4024.4895020, Time: 2.1307s, Throughput: 2342.837094 im/s
Epoch 20, Iter 39, Loss: 3935.0427246, Throughput: 2389.313546 im/s
Epoch 20, Train Loss: 4005.6770020, Time: 2.0895s, Throughput: 2389.137425 im/s
Epoch 21, Iter 39, Loss: 4085.2622070, Throughput: 2351.431634 im/s
Epoch 21, Train Loss: 4009.3913574, Time: 2.1231s, Throughput: 2351.275575 im/s
Epoch 22, Iter 39, Loss: 4087.0214844, Throughput: 2391.216823 im/s
Epoch 22, Train Loss: 3975.0798340, Time: 2.0878s, Throughput: 2391.041513 im/s
Epoch 23, Iter 39, Loss: 4035.6213379, Throughput: 2382.430651 im/s
Epoch 23, Train Loss: 3972.1132812, Time: 2.0955s, Throughput: 2382.254458 im/s
Epoch 24, Iter 39, Loss: 3918.0480957, Throughput: 2385.237790 im/s
Epoch 24, Train Loss: 3954.3117676, Time: 2.0930s, Throughput: 2385.060096 im/s
Epoch 25, Iter 39, Loss: 3812.5817871, Throughput: 2351.331817 im/s
Epoch 25, Train Loss: 3945.7736816, Time: 2.1232s, Throughput: 2351.161515 im/s
Epoch 26, Iter 39, Loss: 3946.1125488, Throughput: 2306.533441 im/s
Epoch 26, Train Loss: 3929.6948242, Time: 2.1644s, Throughput: 2306.372360 im/s
Epoch 27, Iter 39, Loss: 3956.6379395, Throughput: 2391.633901 im/s
Epoch 27, Train Loss: 3927.2282715, Time: 2.0874s, Throughput: 2391.466725 im/s
Epoch 28, Iter 39, Loss: 3974.8520508, Throughput: 2345.880145 im/s
Epoch 28, Train Loss: 3902.5024414, Time: 2.1281s, Throughput: 2345.733495 im/s
Epoch 29, Iter 39, Loss: 3869.8784180, Throughput: 2402.709837 im/s
Epoch 29, Train Loss: 3910.8774414, Time: 2.0778s, Throughput: 2402.538627 im/s
Epoch 30, Iter 39, Loss: 3760.1171875, Throughput: 2378.327533 im/s
Epoch 30, Train Loss: 3904.4631348, Time: 2.0991s, Throughput: 2378.154108 im/s
Epoch 31, Iter 39, Loss: 3843.3020020, Throughput: 2363.301825 im/s
Epoch 31, Train Loss: 3885.8388672, Time: 2.1124s, Throughput: 2363.135118 im/s
Epoch 32, Iter 39, Loss: 3948.9912109, Throughput: 2348.097908 im/s
Epoch 32, Train Loss: 3888.2824707, Time: 2.1261s, Throughput: 2347.930180 im/s
Epoch 33, Iter 39, Loss: 3963.3576660, Throughput: 2405.290587 im/s
Epoch 33, Train Loss: 3880.2104492, Time: 2.0756s, Throughput: 2405.104091 im/s
Epoch 34, Iter 39, Loss: 3925.0996094, Throughput: 2392.160169 im/s
Epoch 34, Train Loss: 3853.0375977, Time: 2.0870s, Throughput: 2391.989366 im/s
Epoch 35, Iter 39, Loss: 3984.6110840, Throughput: 2367.695878 im/s
Epoch 35, Train Loss: 3858.2919922, Time: 2.1085s, Throughput: 2367.503922 im/s
Epoch 36, Iter 39, Loss: 4058.9628906, Throughput: 2385.732703 im/s
Epoch 36, Train Loss: 3866.5441895, Time: 2.0926s, Throughput: 2385.545694 im/s
Epoch 37, Iter 39, Loss: 3846.6059570, Throughput: 2390.237928 im/s
Epoch 37, Train Loss: 3845.7307129, Time: 2.0887s, Throughput: 2390.055941 im/s
Epoch 38, Iter 39, Loss: 3846.2492676, Throughput: 2388.380616 im/s
Epoch 38, Train Loss: 3844.7873535, Time: 2.0903s, Throughput: 2388.225335 im/s
Epoch 39, Iter 39, Loss: 3829.2607422, Throughput: 2369.081184 im/s
Epoch 39, Train Loss: 3827.7404785, Time: 2.1073s, Throughput: 2368.890076 im/s
Epoch 40, Iter 39, Loss: 3868.5600586, Throughput: 2374.210257 im/s
Epoch 40, Train Loss: 3817.4838867, Time: 2.1027s, Throughput: 2374.044161 im/s
Epoch 41, Iter 39, Loss: 3750.7661133, Throughput: 2345.183586 im/s
Epoch 41, Train Loss: 3815.4526367, Time: 2.1288s, Throughput: 2345.001829 im/s
Epoch 42, Iter 39, Loss: 3803.3081055, Throughput: 2381.892939 im/s
Epoch 42, Train Loss: 3817.7844238, Time: 2.0960s, Throughput: 2381.715742 im/s
Epoch 43, Iter 39, Loss: 3652.9851074, Throughput: 2377.958292 im/s
Epoch 43, Train Loss: 3816.8520508, Time: 2.0994s, Throughput: 2377.797342 im/s
Epoch 44, Iter 39, Loss: 3746.1889648, Throughput: 2369.298062 im/s
Epoch 44, Train Loss: 3816.3581543, Time: 2.1071s, Throughput: 2369.138550 im/s
Epoch 45, Iter 39, Loss: 3841.4653320, Throughput: 2398.045731 im/s
Epoch 45, Train Loss: 3788.6237793, Time: 2.0818s, Throughput: 2397.875460 im/s
Epoch 46, Iter 39, Loss: 3605.7641602, Throughput: 2332.447448 im/s
Epoch 46, Train Loss: 3808.8051758, Time: 2.1404s, Throughput: 2332.294938 im/s
Epoch 47, Iter 39, Loss: 3643.2197266, Throughput: 2406.973402 im/s
Epoch 47, Train Loss: 3797.1882324, Time: 2.0741s, Throughput: 2406.783048 im/s
Epoch 48, Iter 39, Loss: 3772.7348633, Throughput: 2358.315612 im/s
Epoch 48, Train Loss: 3792.6611328, Time: 2.1169s, Throughput: 2358.137391 im/s
Epoch 49, Iter 39, Loss: 3653.1352539, Throughput: 2375.051591 im/s
Epoch 49, Train Loss: 3793.2980957, Time: 2.1020s, Throughput: 2374.875411 im/s
Epoch 50, Iter 39, Loss: 3778.8632812, Throughput: 2362.989769 im/s
Epoch 50, Train Loss: 3787.5300293, Time: 2.1127s, Throughput: 2362.821773 im/s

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
