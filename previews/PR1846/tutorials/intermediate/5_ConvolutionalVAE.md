---
url: /previews/PR1846/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7096.7758789, Throughput: 32.031694 im/s
Epoch 1, Train Loss: 11074.2626953, Time: 156.0421s, Throughput: 31.991367 im/s
Epoch 2, Iter 39, Loss: 6024.4008789, Throughput: 2340.508374 im/s
Epoch 2, Train Loss: 6510.0190430, Time: 2.1330s, Throughput: 2340.319493 im/s
Epoch 3, Iter 39, Loss: 5310.4326172, Throughput: 2428.361656 im/s
Epoch 3, Train Loss: 5703.1503906, Time: 2.0559s, Throughput: 2428.184518 im/s
Epoch 4, Iter 39, Loss: 5009.5405273, Throughput: 2368.074258 im/s
Epoch 4, Train Loss: 5183.2602539, Time: 2.1082s, Throughput: 2367.899112 im/s
Epoch 5, Iter 39, Loss: 4860.1171875, Throughput: 2360.785057 im/s
Epoch 5, Train Loss: 4872.4414062, Time: 2.1147s, Throughput: 2360.614181 im/s
Epoch 6, Iter 39, Loss: 4713.5800781, Throughput: 2354.474827 im/s
Epoch 6, Train Loss: 4667.7656250, Time: 2.1204s, Throughput: 2354.309363 im/s
Epoch 7, Iter 39, Loss: 4345.7929688, Throughput: 2311.535836 im/s
Epoch 7, Train Loss: 4525.2402344, Time: 2.1598s, Throughput: 2311.370993 im/s
Epoch 8, Iter 39, Loss: 4412.6503906, Throughput: 2411.009454 im/s
Epoch 8, Train Loss: 4437.6845703, Time: 2.0707s, Throughput: 2410.824290 im/s
Epoch 9, Iter 39, Loss: 4119.7099609, Throughput: 2352.571942 im/s
Epoch 9, Train Loss: 4347.5522461, Time: 2.1221s, Throughput: 2352.398024 im/s
Epoch 10, Iter 39, Loss: 4231.1918945, Throughput: 2426.653593 im/s
Epoch 10, Train Loss: 4279.4267578, Time: 2.0573s, Throughput: 2426.448303 im/s
Epoch 11, Iter 39, Loss: 4365.5166016, Throughput: 2406.228482 im/s
Epoch 11, Train Loss: 4247.6713867, Time: 2.0748s, Throughput: 2406.055664 im/s
Epoch 12, Iter 39, Loss: 4120.9882812, Throughput: 2372.553570 im/s
Epoch 12, Train Loss: 4190.2055664, Time: 2.1042s, Throughput: 2372.358406 im/s
Epoch 13, Iter 39, Loss: 4135.1938477, Throughput: 2365.328458 im/s
Epoch 13, Train Loss: 4154.2470703, Time: 2.1106s, Throughput: 2365.168145 im/s
Epoch 14, Iter 39, Loss: 3976.7480469, Throughput: 2393.726680 im/s
Epoch 14, Train Loss: 4117.8627930, Time: 2.0856s, Throughput: 2393.531575 im/s
Epoch 15, Iter 39, Loss: 4118.8242188, Throughput: 2378.647167 im/s
Epoch 15, Train Loss: 4100.7861328, Time: 2.0988s, Throughput: 2378.468021 im/s
Epoch 16, Iter 39, Loss: 4037.2287598, Throughput: 2393.631723 im/s
Epoch 16, Train Loss: 4073.7424316, Time: 2.0857s, Throughput: 2393.467550 im/s
Epoch 17, Iter 39, Loss: 4026.6035156, Throughput: 2373.399649 im/s
Epoch 17, Train Loss: 4052.9479980, Time: 2.1035s, Throughput: 2373.223714 im/s
Epoch 18, Iter 39, Loss: 4020.7236328, Throughput: 2298.180657 im/s
Epoch 18, Train Loss: 4039.2167969, Time: 2.1723s, Throughput: 2298.013679 im/s
Epoch 19, Iter 39, Loss: 3975.0556641, Throughput: 2406.401324 im/s
Epoch 19, Train Loss: 4020.7768555, Time: 2.0746s, Throughput: 2406.230694 im/s
Epoch 20, Iter 39, Loss: 4195.7226562, Throughput: 2334.381406 im/s
Epoch 20, Train Loss: 4008.3208008, Time: 2.1386s, Throughput: 2334.209907 im/s
Epoch 21, Iter 39, Loss: 4042.9130859, Throughput: 2370.818656 im/s
Epoch 21, Train Loss: 3995.8698730, Time: 2.1057s, Throughput: 2370.651961 im/s
Epoch 22, Iter 39, Loss: 3852.8146973, Throughput: 2363.570472 im/s
Epoch 22, Train Loss: 3979.6782227, Time: 2.1122s, Throughput: 2363.386921 im/s
Epoch 23, Iter 39, Loss: 3916.5200195, Throughput: 2368.380961 im/s
Epoch 23, Train Loss: 3978.5019531, Time: 2.1079s, Throughput: 2368.194519 im/s
Epoch 24, Iter 39, Loss: 3939.5595703, Throughput: 2408.635298 im/s
Epoch 24, Train Loss: 3943.3273926, Time: 2.0727s, Throughput: 2408.443573 im/s
Epoch 25, Iter 39, Loss: 3987.4716797, Throughput: 2381.650993 im/s
Epoch 25, Train Loss: 3941.3688965, Time: 2.0962s, Throughput: 2381.493065 im/s
Epoch 26, Iter 39, Loss: 3826.4560547, Throughput: 2357.739612 im/s
Epoch 26, Train Loss: 3925.5151367, Time: 2.1174s, Throughput: 2357.578202 im/s
Epoch 27, Iter 39, Loss: 4021.7910156, Throughput: 2404.624306 im/s
Epoch 27, Train Loss: 3923.4201660, Time: 2.0762s, Throughput: 2404.437913 im/s
Epoch 28, Iter 39, Loss: 3982.6166992, Throughput: 2393.567419 im/s
Epoch 28, Train Loss: 3921.3823242, Time: 2.0857s, Throughput: 2393.401066 im/s
Epoch 29, Iter 39, Loss: 3790.5629883, Throughput: 2420.154654 im/s
Epoch 29, Train Loss: 3898.4760742, Time: 2.0628s, Throughput: 2419.968083 im/s
Epoch 30, Iter 39, Loss: 3967.6328125, Throughput: 2382.580842 im/s
Epoch 30, Train Loss: 3912.5263672, Time: 2.0954s, Throughput: 2382.412759 im/s
Epoch 31, Iter 39, Loss: 3762.0986328, Throughput: 2412.285275 im/s
Epoch 31, Train Loss: 3880.6445312, Time: 2.0696s, Throughput: 2412.091856 im/s
Epoch 32, Iter 39, Loss: 3882.0034180, Throughput: 2353.795382 im/s
Epoch 32, Train Loss: 3877.8125000, Time: 2.1210s, Throughput: 2353.620225 im/s
Epoch 33, Iter 39, Loss: 3859.5307617, Throughput: 2393.090038 im/s
Epoch 33, Train Loss: 3867.7712402, Time: 2.0861s, Throughput: 2392.924845 im/s
Epoch 34, Iter 39, Loss: 3776.0378418, Throughput: 2346.921157 im/s
Epoch 34, Train Loss: 3858.9375000, Time: 2.1272s, Throughput: 2346.765696 im/s
Epoch 35, Iter 39, Loss: 3867.1164551, Throughput: 2362.087405 im/s
Epoch 35, Train Loss: 3853.4987793, Time: 2.1135s, Throughput: 2361.915274 im/s
Epoch 36, Iter 39, Loss: 3982.4057617, Throughput: 2393.034788 im/s
Epoch 36, Train Loss: 3852.4826660, Time: 2.0862s, Throughput: 2392.850188 im/s
Epoch 37, Iter 39, Loss: 3893.7150879, Throughput: 2354.165098 im/s
Epoch 37, Train Loss: 3834.9848633, Time: 2.1207s, Throughput: 2353.958657 im/s
Epoch 38, Iter 39, Loss: 3903.2675781, Throughput: 2390.260849 im/s
Epoch 38, Train Loss: 3829.3000488, Time: 2.0886s, Throughput: 2390.087862 im/s
Epoch 39, Iter 39, Loss: 3710.2802734, Throughput: 2356.399887 im/s
Epoch 39, Train Loss: 3830.0187988, Time: 2.1187s, Throughput: 2356.211879 im/s
Epoch 40, Iter 39, Loss: 3900.0549316, Throughput: 2392.185313 im/s
Epoch 40, Train Loss: 3831.7319336, Time: 2.0869s, Throughput: 2392.010955 im/s
Epoch 41, Iter 39, Loss: 3834.0615234, Throughput: 2366.131154 im/s
Epoch 41, Train Loss: 3826.3725586, Time: 2.1099s, Throughput: 2365.938383 im/s
Epoch 42, Iter 39, Loss: 3872.7888184, Throughput: 2338.624593 im/s
Epoch 42, Train Loss: 3828.8688965, Time: 2.1347s, Throughput: 2338.453775 im/s
Epoch 43, Iter 39, Loss: 3857.3720703, Throughput: 2393.342246 im/s
Epoch 43, Train Loss: 3803.3979492, Time: 2.0859s, Throughput: 2393.166625 im/s
Epoch 44, Iter 39, Loss: 3923.4838867, Throughput: 2355.228048 im/s
Epoch 44, Train Loss: 3808.3798828, Time: 2.1197s, Throughput: 2355.077842 im/s
Epoch 45, Iter 39, Loss: 3741.9484863, Throughput: 2315.374159 im/s
Epoch 45, Train Loss: 3803.3444824, Time: 2.1562s, Throughput: 2315.212097 im/s
Epoch 46, Iter 39, Loss: 3941.7160645, Throughput: 2309.154799 im/s
Epoch 46, Train Loss: 3796.5549316, Time: 2.1620s, Throughput: 2308.953885 im/s
Epoch 47, Iter 39, Loss: 3904.4174805, Throughput: 2383.425950 im/s
Epoch 47, Train Loss: 3805.4650879, Time: 2.0946s, Throughput: 2383.251780 im/s
Epoch 48, Iter 39, Loss: 3643.8977051, Throughput: 2359.610715 im/s
Epoch 48, Train Loss: 3812.1745605, Time: 2.1158s, Throughput: 2359.410231 im/s
Epoch 49, Iter 39, Loss: 3834.5844727, Throughput: 2327.609078 im/s
Epoch 49, Train Loss: 3777.8918457, Time: 2.1448s, Throughput: 2327.438573 im/s
Epoch 50, Iter 39, Loss: 3903.0063477, Throughput: 2372.010095 im/s
Epoch 50, Train Loss: 3787.0817871, Time: 2.1047s, Throughput: 2371.847800 im/s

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
