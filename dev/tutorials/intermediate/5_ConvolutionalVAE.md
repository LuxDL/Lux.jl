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
Epoch 1, Iter 39, Loss: 7256.6855469, Throughput: 38.655329 im/s
Epoch 1, Train Loss: 11077.1777344, Time: 129.2930s, Throughput: 38.609991 im/s
Epoch 2, Iter 39, Loss: 5856.4150391, Throughput: 3387.530278 im/s
Epoch 2, Train Loss: 6515.1977539, Time: 1.4738s, Throughput: 3387.143936 im/s
Epoch 3, Iter 39, Loss: 5302.7475586, Throughput: 3144.806670 im/s
Epoch 3, Train Loss: 5691.7021484, Time: 1.5875s, Throughput: 3144.507708 im/s
Epoch 4, Iter 39, Loss: 5085.0405273, Throughput: 3259.226042 im/s
Epoch 4, Train Loss: 5174.2768555, Time: 1.5318s, Throughput: 3258.904931 im/s
Epoch 5, Iter 39, Loss: 4723.8227539, Throughput: 3347.839206 im/s
Epoch 5, Train Loss: 4860.0834961, Time: 1.4913s, Throughput: 3347.487017 im/s
Epoch 6, Iter 39, Loss: 4427.7539062, Throughput: 3152.104192 im/s
Epoch 6, Train Loss: 4656.2783203, Time: 1.5839s, Throughput: 3151.801943 im/s
Epoch 7, Iter 39, Loss: 4522.8549805, Throughput: 3294.357678 im/s
Epoch 7, Train Loss: 4511.5449219, Time: 1.5155s, Throughput: 3294.047227 im/s
Epoch 8, Iter 39, Loss: 4239.0219727, Throughput: 3293.853938 im/s
Epoch 8, Train Loss: 4420.2900391, Time: 1.5157s, Throughput: 3293.536329 im/s
Epoch 9, Iter 39, Loss: 4329.7846680, Throughput: 3213.867199 im/s
Epoch 9, Train Loss: 4339.4116211, Time: 1.5534s, Throughput: 3213.573213 im/s
Epoch 10, Iter 39, Loss: 4135.5898438, Throughput: 3169.264167 im/s
Epoch 10, Train Loss: 4272.2602539, Time: 1.5753s, Throughput: 3168.946149 im/s
Epoch 11, Iter 39, Loss: 4388.7153320, Throughput: 2913.547667 im/s
Epoch 11, Train Loss: 4223.2167969, Time: 1.7135s, Throughput: 2913.284165 im/s
Epoch 12, Iter 39, Loss: 4116.6660156, Throughput: 3265.774148 im/s
Epoch 12, Train Loss: 4183.2065430, Time: 1.5287s, Throughput: 3265.434430 im/s
Epoch 13, Iter 39, Loss: 4163.3510742, Throughput: 3435.903357 im/s
Epoch 13, Train Loss: 4165.7773438, Time: 1.4531s, Throughput: 3435.513231 im/s
Epoch 14, Iter 39, Loss: 4084.9101562, Throughput: 3256.906131 im/s
Epoch 14, Train Loss: 4117.2016602, Time: 1.5329s, Throughput: 3256.572308 im/s
Epoch 15, Iter 39, Loss: 4043.8051758, Throughput: 3462.108316 im/s
Epoch 15, Train Loss: 4088.7819824, Time: 1.4421s, Throughput: 3461.702488 im/s
Epoch 16, Iter 39, Loss: 4235.3061523, Throughput: 3399.717989 im/s
Epoch 16, Train Loss: 4077.8151855, Time: 1.4685s, Throughput: 3399.370807 im/s
Epoch 17, Iter 39, Loss: 4028.9794922, Throughput: 3469.425504 im/s
Epoch 17, Train Loss: 4047.3388672, Time: 1.4390s, Throughput: 3469.082906 im/s
Epoch 18, Iter 39, Loss: 4029.1340332, Throughput: 3455.357293 im/s
Epoch 18, Train Loss: 4028.8393555, Time: 1.4450s, Throughput: 3454.747822 im/s
Epoch 19, Iter 39, Loss: 4041.5505371, Throughput: 3296.006795 im/s
Epoch 19, Train Loss: 4007.3967285, Time: 1.5147s, Throughput: 3295.686696 im/s
Epoch 20, Iter 39, Loss: 4023.1923828, Throughput: 3436.875673 im/s
Epoch 20, Train Loss: 3991.6938477, Time: 1.4527s, Throughput: 3436.473482 im/s
Epoch 21, Iter 39, Loss: 4134.5986328, Throughput: 3463.842600 im/s
Epoch 21, Train Loss: 3973.3967285, Time: 1.4413s, Throughput: 3463.455844 im/s
Epoch 22, Iter 39, Loss: 3985.2780762, Throughput: 3423.955227 im/s
Epoch 22, Train Loss: 3968.2912598, Time: 1.4581s, Throughput: 3423.591321 im/s
Epoch 23, Iter 39, Loss: 3874.2983398, Throughput: 3463.647779 im/s
Epoch 23, Train Loss: 3958.2624512, Time: 1.4414s, Throughput: 3463.294291 im/s
Epoch 24, Iter 39, Loss: 4131.5566406, Throughput: 3426.594457 im/s
Epoch 24, Train Loss: 3943.4392090, Time: 1.4570s, Throughput: 3426.225505 im/s
Epoch 25, Iter 39, Loss: 3883.0107422, Throughput: 3449.529675 im/s
Epoch 25, Train Loss: 3913.9086914, Time: 1.4473s, Throughput: 3449.181336 im/s
Epoch 26, Iter 39, Loss: 3957.2885742, Throughput: 3352.760991 im/s
Epoch 26, Train Loss: 3927.6437988, Time: 1.4891s, Throughput: 3352.396495 im/s
Epoch 27, Iter 39, Loss: 3821.3349609, Throughput: 3463.309186 im/s
Epoch 27, Train Loss: 3927.0324707, Time: 1.4415s, Throughput: 3462.951186 im/s
Epoch 28, Iter 39, Loss: 3874.5439453, Throughput: 3397.603429 im/s
Epoch 28, Train Loss: 3888.1955566, Time: 1.4694s, Throughput: 3397.253923 im/s
Epoch 29, Iter 39, Loss: 3924.3725586, Throughput: 3424.020738 im/s
Epoch 29, Train Loss: 3898.7976074, Time: 1.4581s, Throughput: 3423.636106 im/s
Epoch 30, Iter 39, Loss: 3878.2348633, Throughput: 3451.394170 im/s
Epoch 30, Train Loss: 3880.2976074, Time: 1.4465s, Throughput: 3451.012464 im/s
Epoch 31, Iter 39, Loss: 3723.8376465, Throughput: 3384.642795 im/s
Epoch 31, Train Loss: 3892.4982910, Time: 1.4751s, Throughput: 3384.236873 im/s
Epoch 32, Iter 39, Loss: 3801.0502930, Throughput: 3505.234099 im/s
Epoch 32, Train Loss: 3870.4001465, Time: 1.4243s, Throughput: 3504.875006 im/s
Epoch 33, Iter 39, Loss: 3921.6633301, Throughput: 3444.791939 im/s
Epoch 33, Train Loss: 3862.6613770, Time: 1.4493s, Throughput: 3444.423591 im/s
Epoch 34, Iter 39, Loss: 3689.4650879, Throughput: 3424.549400 im/s
Epoch 34, Train Loss: 3848.1735840, Time: 1.4578s, Throughput: 3424.225127 im/s
Epoch 35, Iter 39, Loss: 3891.7971191, Throughput: 3549.937085 im/s
Epoch 35, Train Loss: 3852.5473633, Time: 1.4064s, Throughput: 3549.535679 im/s
Epoch 36, Iter 39, Loss: 3706.1474609, Throughput: 3489.113719 im/s
Epoch 36, Train Loss: 3841.6110840, Time: 1.4309s, Throughput: 3488.732925 im/s
Epoch 37, Iter 39, Loss: 3704.4394531, Throughput: 3458.246791 im/s
Epoch 37, Train Loss: 3836.0732422, Time: 1.4437s, Throughput: 3457.892120 im/s
Epoch 38, Iter 39, Loss: 3880.6831055, Throughput: 3475.168895 im/s
Epoch 38, Train Loss: 3824.9562988, Time: 1.4366s, Throughput: 3474.806132 im/s
Epoch 39, Iter 39, Loss: 3604.2143555, Throughput: 3494.391169 im/s
Epoch 39, Train Loss: 3822.7006836, Time: 1.4287s, Throughput: 3493.987649 im/s
Epoch 40, Iter 39, Loss: 3872.5266113, Throughput: 3425.202611 im/s
Epoch 40, Train Loss: 3805.1794434, Time: 1.4576s, Throughput: 3424.847403 im/s
Epoch 41, Iter 39, Loss: 3807.4082031, Throughput: 3398.713617 im/s
Epoch 41, Train Loss: 3814.7905273, Time: 1.4689s, Throughput: 3398.376017 im/s
Epoch 42, Iter 39, Loss: 3837.5703125, Throughput: 3503.622865 im/s
Epoch 42, Train Loss: 3811.8750000, Time: 1.4250s, Throughput: 3503.268792 im/s
Epoch 43, Iter 39, Loss: 3828.5253906, Throughput: 3443.896140 im/s
Epoch 43, Train Loss: 3788.3686523, Time: 1.4497s, Throughput: 3443.480412 im/s
Epoch 44, Iter 39, Loss: 3753.8188477, Throughput: 3414.147942 im/s
Epoch 44, Train Loss: 3795.4245605, Time: 1.4623s, Throughput: 3413.811721 im/s
Epoch 45, Iter 39, Loss: 3638.5273438, Throughput: 3531.406866 im/s
Epoch 45, Train Loss: 3791.1887207, Time: 1.4137s, Throughput: 3531.051919 im/s
Epoch 46, Iter 39, Loss: 3880.1401367, Throughput: 3230.283684 im/s
Epoch 46, Train Loss: 3774.6054688, Time: 1.5455s, Throughput: 3229.989178 im/s
Epoch 47, Iter 39, Loss: 3669.3327637, Throughput: 3482.932483 im/s
Epoch 47, Train Loss: 3785.3613281, Time: 1.4334s, Throughput: 3482.570415 im/s
Epoch 48, Iter 39, Loss: 3632.7866211, Throughput: 3394.368557 im/s
Epoch 48, Train Loss: 3776.6926270, Time: 1.4709s, Throughput: 3393.930590 im/s
Epoch 49, Iter 39, Loss: 3797.0336914, Throughput: 3457.624310 im/s
Epoch 49, Train Loss: 3781.6574707, Time: 1.4439s, Throughput: 3457.231520 im/s
Epoch 50, Iter 39, Loss: 3754.9057617, Throughput: 3318.233255 im/s
Epoch 50, Train Loss: 3777.9692383, Time: 1.5046s, Throughput: 3317.898309 im/s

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
