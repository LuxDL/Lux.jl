---
url: /dev/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7308.0078125, Throughput: 31.016889 im/s
Epoch 1, Train Loss: 11062.8105469, Time: 161.1320s, Throughput: 30.980814 im/s
Epoch 2, Iter 39, Loss: 6148.6137695, Throughput: 2671.565979 im/s
Epoch 2, Train Loss: 6500.5966797, Time: 1.8688s, Throughput: 2671.261270 im/s
Epoch 3, Iter 39, Loss: 5378.8398438, Throughput: 2677.618975 im/s
Epoch 3, Train Loss: 5670.5844727, Time: 1.8645s, Throughput: 2677.323154 im/s
Epoch 4, Iter 39, Loss: 4940.5659180, Throughput: 2652.414390 im/s
Epoch 4, Train Loss: 5157.4028320, Time: 1.8823s, Throughput: 2652.088839 im/s
Epoch 5, Iter 39, Loss: 4716.8046875, Throughput: 2722.097489 im/s
Epoch 5, Train Loss: 4841.0112305, Time: 1.8353s, Throughput: 2719.963414 im/s
Epoch 6, Iter 39, Loss: 4604.8291016, Throughput: 2727.307201 im/s
Epoch 6, Train Loss: 4642.1899414, Time: 1.8305s, Throughput: 2727.071691 im/s
Epoch 7, Iter 39, Loss: 4461.8999023, Throughput: 2691.910546 im/s
Epoch 7, Train Loss: 4503.5312500, Time: 1.8546s, Throughput: 2691.669344 im/s
Epoch 8, Iter 39, Loss: 4246.9921875, Throughput: 2676.534960 im/s
Epoch 8, Train Loss: 4424.8159180, Time: 1.8653s, Throughput: 2676.289664 im/s
Epoch 9, Iter 39, Loss: 4388.4067383, Throughput: 2689.430688 im/s
Epoch 9, Train Loss: 4346.4262695, Time: 1.8563s, Throughput: 2689.220670 im/s
Epoch 10, Iter 39, Loss: 4364.3925781, Throughput: 2702.405590 im/s
Epoch 10, Train Loss: 4280.7573242, Time: 1.8474s, Throughput: 2702.189007 im/s
Epoch 11, Iter 39, Loss: 4292.1879883, Throughput: 2696.722490 im/s
Epoch 11, Train Loss: 4223.8623047, Time: 1.8513s, Throughput: 2696.460284 im/s
Epoch 12, Iter 39, Loss: 4130.4902344, Throughput: 2739.949900 im/s
Epoch 12, Train Loss: 4185.5878906, Time: 1.8221s, Throughput: 2739.729050 im/s
Epoch 13, Iter 39, Loss: 4398.1748047, Throughput: 2682.160690 im/s
Epoch 13, Train Loss: 4153.5346680, Time: 1.8613s, Throughput: 2681.940126 im/s
Epoch 14, Iter 39, Loss: 4174.7973633, Throughput: 2746.699353 im/s
Epoch 14, Train Loss: 4122.8427734, Time: 1.8176s, Throughput: 2746.462283 im/s
Epoch 15, Iter 39, Loss: 3987.7504883, Throughput: 2699.606993 im/s
Epoch 15, Train Loss: 4089.3376465, Time: 1.8493s, Throughput: 2699.404084 im/s
Epoch 16, Iter 39, Loss: 3871.4313965, Throughput: 2728.059472 im/s
Epoch 16, Train Loss: 4066.6613770, Time: 1.8300s, Throughput: 2727.829873 im/s
Epoch 17, Iter 39, Loss: 3949.6447754, Throughput: 2650.045642 im/s
Epoch 17, Train Loss: 4050.8530273, Time: 1.8839s, Throughput: 2649.834688 im/s
Epoch 18, Iter 39, Loss: 4019.8798828, Throughput: 2748.586561 im/s
Epoch 18, Train Loss: 4047.8745117, Time: 1.8164s, Throughput: 2748.346280 im/s
Epoch 19, Iter 39, Loss: 4176.2988281, Throughput: 2695.096246 im/s
Epoch 19, Train Loss: 4017.3649902, Time: 1.8524s, Throughput: 2694.889505 im/s
Epoch 20, Iter 39, Loss: 3968.1750488, Throughput: 2717.978745 im/s
Epoch 20, Train Loss: 3998.9860840, Time: 1.8368s, Throughput: 2717.725794 im/s
Epoch 21, Iter 39, Loss: 3754.2822266, Throughput: 2647.191721 im/s
Epoch 21, Train Loss: 3984.3386230, Time: 1.8859s, Throughput: 2646.964490 im/s
Epoch 22, Iter 39, Loss: 3888.0532227, Throughput: 2749.522473 im/s
Epoch 22, Train Loss: 3957.4223633, Time: 1.8157s, Throughput: 2749.286359 im/s
Epoch 23, Iter 39, Loss: 3996.2377930, Throughput: 2695.624343 im/s
Epoch 23, Train Loss: 3955.9470215, Time: 1.8520s, Throughput: 2695.451180 im/s
Epoch 24, Iter 39, Loss: 4003.8540039, Throughput: 2752.531953 im/s
Epoch 24, Train Loss: 3946.3645020, Time: 1.8138s, Throughput: 2752.307262 im/s
Epoch 25, Iter 39, Loss: 3928.8615723, Throughput: 2730.774221 im/s
Epoch 25, Train Loss: 3922.4780273, Time: 1.8282s, Throughput: 2730.584760 im/s
Epoch 26, Iter 39, Loss: 4054.2836914, Throughput: 2749.973872 im/s
Epoch 26, Train Loss: 3916.7805176, Time: 1.8154s, Throughput: 2749.779933 im/s
Epoch 27, Iter 39, Loss: 4016.0949707, Throughput: 2654.829116 im/s
Epoch 27, Train Loss: 3917.6938477, Time: 1.8805s, Throughput: 2654.617400 im/s
Epoch 28, Iter 39, Loss: 3908.8298340, Throughput: 2729.205199 im/s
Epoch 28, Train Loss: 3919.9592285, Time: 1.8293s, Throughput: 2728.967938 im/s
Epoch 29, Iter 39, Loss: 3842.6503906, Throughput: 2694.146401 im/s
Epoch 29, Train Loss: 3903.7624512, Time: 1.8531s, Throughput: 2693.897866 im/s
Epoch 30, Iter 39, Loss: 3887.4389648, Throughput: 2690.919368 im/s
Epoch 30, Train Loss: 3887.4069824, Time: 1.8553s, Throughput: 2690.688717 im/s
Epoch 31, Iter 39, Loss: 3794.9604492, Throughput: 2639.592486 im/s
Epoch 31, Train Loss: 3880.2619629, Time: 1.8913s, Throughput: 2639.394172 im/s
Epoch 32, Iter 39, Loss: 3721.6474609, Throughput: 2697.188683 im/s
Epoch 32, Train Loss: 3879.4936523, Time: 1.8510s, Throughput: 2696.940976 im/s
Epoch 33, Iter 39, Loss: 3893.1047363, Throughput: 2667.238073 im/s
Epoch 33, Train Loss: 3856.4062500, Time: 1.8718s, Throughput: 2667.015540 im/s
Epoch 34, Iter 39, Loss: 3713.5266113, Throughput: 2719.659223 im/s
Epoch 34, Train Loss: 3858.2612305, Time: 1.8357s, Throughput: 2719.425032 im/s
Epoch 35, Iter 39, Loss: 3714.1164551, Throughput: 2659.033403 im/s
Epoch 35, Train Loss: 3857.6481934, Time: 1.8775s, Throughput: 2658.846338 im/s
Epoch 36, Iter 39, Loss: 3836.7529297, Throughput: 2694.197361 im/s
Epoch 36, Train Loss: 3842.0073242, Time: 1.8530s, Throughput: 2693.956096 im/s
Epoch 37, Iter 39, Loss: 3989.4477539, Throughput: 2678.097083 im/s
Epoch 37, Train Loss: 3841.5598145, Time: 1.8642s, Throughput: 2677.861433 im/s
Epoch 38, Iter 39, Loss: 3852.2570801, Throughput: 2678.072763 im/s
Epoch 38, Train Loss: 3821.3955078, Time: 1.8642s, Throughput: 2677.873077 im/s
Epoch 39, Iter 39, Loss: 3937.3830566, Throughput: 2663.191068 im/s
Epoch 39, Train Loss: 3818.8432617, Time: 1.8746s, Throughput: 2663.003757 im/s
Epoch 40, Iter 39, Loss: 3703.7741699, Throughput: 2659.720434 im/s
Epoch 40, Train Loss: 3823.7143555, Time: 1.8771s, Throughput: 2659.479561 im/s
Epoch 41, Iter 39, Loss: 3756.3898926, Throughput: 2631.530300 im/s
Epoch 41, Train Loss: 3814.0805664, Time: 1.8972s, Throughput: 2631.296160 im/s
Epoch 42, Iter 39, Loss: 3903.4404297, Throughput: 2683.459729 im/s
Epoch 42, Train Loss: 3809.2236328, Time: 1.8604s, Throughput: 2683.250643 im/s
Epoch 43, Iter 39, Loss: 3731.2587891, Throughput: 2667.861022 im/s
Epoch 43, Train Loss: 3814.3786621, Time: 1.8713s, Throughput: 2667.665576 im/s
Epoch 44, Iter 39, Loss: 3684.8073730, Throughput: 2734.146880 im/s
Epoch 44, Train Loss: 3798.5549316, Time: 1.8259s, Throughput: 2733.934461 im/s
Epoch 45, Iter 39, Loss: 3750.5175781, Throughput: 2679.610962 im/s
Epoch 45, Train Loss: 3788.1166992, Time: 1.8631s, Throughput: 2679.389445 im/s
Epoch 46, Iter 39, Loss: 3634.9873047, Throughput: 2709.991777 im/s
Epoch 46, Train Loss: 3795.3398438, Time: 1.8422s, Throughput: 2709.730141 im/s
Epoch 47, Iter 39, Loss: 3804.2333984, Throughput: 2717.504985 im/s
Epoch 47, Train Loss: 3788.6843262, Time: 1.8371s, Throughput: 2717.305371 im/s
Epoch 48, Iter 39, Loss: 3884.7756348, Throughput: 2719.003025 im/s
Epoch 48, Train Loss: 3772.5898438, Time: 1.8361s, Throughput: 2718.797189 im/s
Epoch 49, Iter 39, Loss: 3758.1743164, Throughput: 2704.101085 im/s
Epoch 49, Train Loss: 3771.7187500, Time: 1.8462s, Throughput: 2703.876898 im/s
Epoch 50, Iter 39, Loss: 3832.2338867, Throughput: 2711.535970 im/s
Epoch 50, Train Loss: 3774.1118164, Time: 1.8412s, Throughput: 2711.290185 im/s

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
  CPU: 4 × Intel(R) Xeon(R) 6975P-C
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, graniterapids)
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
