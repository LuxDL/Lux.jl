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
Total Trainable Parameters: 0.1493 M
Epoch 1, Iter 39, Loss: 24963.1484375, Throughput: 17.397915 im/s
Epoch 1, Train Loss: 39979.2421875, Time: 287.1804s, Throughput: 17.382805 im/s
Epoch 2, Iter 39, Loss: 18533.1328125, Throughput: 75.760329 im/s
Epoch 2, Train Loss: 20519.4433594, Time: 65.8922s, Throughput: 75.760070 im/s
Epoch 3, Iter 39, Loss: 15707.6044922, Throughput: 75.771868 im/s
Epoch 3, Train Loss: 17070.4023438, Time: 65.8822s, Throughput: 75.771629 im/s
Epoch 4, Iter 39, Loss: 14352.8945312, Throughput: 75.869644 im/s
Epoch 4, Train Loss: 15470.5468750, Time: 65.7973s, Throughput: 75.869428 im/s
Epoch 5, Iter 39, Loss: 14924.1542969, Throughput: 75.925390 im/s
Epoch 5, Train Loss: 14557.6806641, Time: 65.7490s, Throughput: 75.925151 im/s
Epoch 6, Iter 39, Loss: 13648.2539062, Throughput: 75.752462 im/s
Epoch 6, Train Loss: 13878.2675781, Time: 65.8990s, Throughput: 75.752233 im/s
Epoch 7, Iter 39, Loss: 13675.5390625, Throughput: 76.050316 im/s
Epoch 7, Train Loss: 13262.4667969, Time: 65.6410s, Throughput: 76.050077 im/s
Epoch 8, Iter 39, Loss: 13013.3388672, Throughput: 76.038375 im/s
Epoch 8, Train Loss: 12929.8369141, Time: 65.6513s, Throughput: 76.038142 im/s
Epoch 9, Iter 39, Loss: 12534.7929688, Throughput: 76.057366 im/s
Epoch 9, Train Loss: 12620.4267578, Time: 65.6349s, Throughput: 76.057108 im/s
Epoch 10, Iter 39, Loss: 11883.7939453, Throughput: 76.167967 im/s
Epoch 10, Train Loss: 12339.1474609, Time: 65.5396s, Throughput: 76.167724 im/s
Epoch 11, Iter 39, Loss: 11964.0947266, Throughput: 76.119663 im/s
Epoch 11, Train Loss: 12155.0439453, Time: 65.5812s, Throughput: 76.119416 im/s
Epoch 12, Iter 39, Loss: 12622.3457031, Throughput: 75.734743 im/s
Epoch 12, Train Loss: 11991.5644531, Time: 65.9145s, Throughput: 75.734522 im/s
Epoch 13, Iter 39, Loss: 12482.2968750, Throughput: 75.988503 im/s
Epoch 13, Train Loss: 11790.0205078, Time: 65.6944s, Throughput: 75.988264 im/s
Epoch 14, Iter 39, Loss: 10972.1738281, Throughput: 76.058672 im/s
Epoch 14, Train Loss: 11622.4306641, Time: 65.6337s, Throughput: 76.058446 im/s
Epoch 15, Iter 39, Loss: 11388.5703125, Throughput: 76.241411 im/s
Epoch 15, Train Loss: 11448.7167969, Time: 65.4764s, Throughput: 76.241165 im/s
Epoch 16, Iter 39, Loss: 11494.1904297, Throughput: 76.538679 im/s
Epoch 16, Train Loss: 11324.3330078, Time: 65.2221s, Throughput: 76.538445 im/s
Epoch 17, Iter 39, Loss: 11550.9238281, Throughput: 76.639916 im/s
Epoch 17, Train Loss: 11212.4394531, Time: 65.1360s, Throughput: 76.639634 im/s
Epoch 18, Iter 39, Loss: 11176.7519531, Throughput: 76.779057 im/s
Epoch 18, Train Loss: 11121.8398438, Time: 65.0180s, Throughput: 76.778795 im/s
Epoch 19, Iter 39, Loss: 12432.4160156, Throughput: 76.367952 im/s
Epoch 19, Train Loss: 11055.7705078, Time: 65.3680s, Throughput: 76.367697 im/s
Epoch 20, Iter 39, Loss: 10879.5664062, Throughput: 76.223507 im/s
Epoch 20, Train Loss: 10960.3691406, Time: 65.4918s, Throughput: 76.223301 im/s
Epoch 21, Iter 39, Loss: 10759.1835938, Throughput: 75.873000 im/s
Epoch 21, Train Loss: 10882.3525391, Time: 65.7943s, Throughput: 75.872786 im/s
Epoch 22, Iter 39, Loss: 10559.9238281, Throughput: 75.979261 im/s
Epoch 22, Train Loss: 10857.6689453, Time: 65.7023s, Throughput: 75.979043 im/s
Epoch 23, Iter 39, Loss: 10519.8505859, Throughput: 76.412081 im/s
Epoch 23, Train Loss: 10740.4599609, Time: 65.3302s, Throughput: 76.411859 im/s
Epoch 24, Iter 39, Loss: 10878.0195312, Throughput: 76.590670 im/s
Epoch 24, Train Loss: 10700.2792969, Time: 65.1778s, Throughput: 76.590486 im/s
Epoch 25, Iter 39, Loss: 10035.8652344, Throughput: 76.765453 im/s
Epoch 25, Train Loss: 10593.8994141, Time: 65.0294s, Throughput: 76.765230 im/s
Epoch 26, Iter 39, Loss: 9966.1269531, Throughput: 76.823878 im/s
Epoch 26, Train Loss: 10448.7158203, Time: 64.9800s, Throughput: 76.823662 im/s
Epoch 27, Iter 39, Loss: 10104.5000000, Throughput: 76.333136 im/s
Epoch 27, Train Loss: 10423.7998047, Time: 65.3977s, Throughput: 76.332905 im/s
Epoch 28, Iter 39, Loss: 10428.1064453, Throughput: 76.356482 im/s
Epoch 28, Train Loss: 10391.7968750, Time: 65.3777s, Throughput: 76.356270 im/s
Epoch 29, Iter 39, Loss: 10461.9140625, Throughput: 76.230915 im/s
Epoch 29, Train Loss: 10352.0732422, Time: 65.4854s, Throughput: 76.230703 im/s
Epoch 30, Iter 39, Loss: 9471.2763672, Throughput: 76.539713 im/s
Epoch 30, Train Loss: 10267.9218750, Time: 65.2212s, Throughput: 76.539488 im/s
Epoch 31, Iter 39, Loss: 10626.9384766, Throughput: 76.628493 im/s
Epoch 31, Train Loss: 10281.9062500, Time: 65.1457s, Throughput: 76.628257 im/s
Epoch 32, Iter 39, Loss: 9472.5429688, Throughput: 76.596008 im/s
Epoch 32, Train Loss: 10325.5781250, Time: 65.1733s, Throughput: 76.595803 im/s
Epoch 33, Iter 39, Loss: 9647.8271484, Throughput: 76.893357 im/s
Epoch 33, Train Loss: 10173.4501953, Time: 64.9213s, Throughput: 76.893128 im/s
Epoch 34, Iter 39, Loss: 9791.6191406, Throughput: 76.699174 im/s
Epoch 34, Train Loss: 10138.4843750, Time: 65.0856s, Throughput: 76.698961 im/s
Epoch 35, Iter 39, Loss: 9947.2041016, Throughput: 76.367804 im/s
Epoch 35, Train Loss: 10008.1845703, Time: 65.3680s, Throughput: 76.367603 im/s
Epoch 36, Iter 39, Loss: 10333.3798828, Throughput: 76.132927 im/s
Epoch 36, Train Loss: 9958.1738281, Time: 65.5697s, Throughput: 76.132719 im/s
Epoch 37, Iter 39, Loss: 10297.6699219, Throughput: 76.405170 im/s
Epoch 37, Train Loss: 9976.1347656, Time: 65.3361s, Throughput: 76.404950 im/s
Epoch 38, Iter 39, Loss: 10182.6484375, Throughput: 76.452698 im/s
Epoch 38, Train Loss: 9999.2109375, Time: 65.2955s, Throughput: 76.452478 im/s
Epoch 39, Iter 39, Loss: 10052.5546875, Throughput: 76.691820 im/s
Epoch 39, Train Loss: 9988.8154297, Time: 65.0919s, Throughput: 76.691602 im/s
Epoch 40, Iter 39, Loss: 9563.4003906, Throughput: 76.257671 im/s
Epoch 40, Train Loss: 9972.5830078, Time: 65.4625s, Throughput: 76.257444 im/s
Epoch 41, Iter 39, Loss: 11078.2011719, Throughput: 76.348562 im/s
Epoch 41, Train Loss: 9866.8251953, Time: 65.3845s, Throughput: 76.348342 im/s
Epoch 42, Iter 39, Loss: 9570.6718750, Throughput: 76.270449 im/s
Epoch 42, Train Loss: 9836.4453125, Time: 65.4515s, Throughput: 76.270255 im/s
Epoch 43, Iter 39, Loss: 9845.8437500, Throughput: 76.066875 im/s
Epoch 43, Train Loss: 9810.2656250, Time: 65.6266s, Throughput: 76.066662 im/s
Epoch 44, Iter 39, Loss: 10044.7304688, Throughput: 76.216854 im/s
Epoch 44, Train Loss: 9791.2216797, Time: 65.4975s, Throughput: 76.216635 im/s
Epoch 45, Iter 39, Loss: 9020.0664062, Throughput: 76.277432 im/s
Epoch 45, Train Loss: 9711.6904297, Time: 65.4455s, Throughput: 76.277223 im/s
Epoch 46, Iter 39, Loss: 9857.9765625, Throughput: 76.474411 im/s
Epoch 46, Train Loss: 9656.5380859, Time: 65.2769s, Throughput: 76.474197 im/s
Epoch 47, Iter 39, Loss: 9109.6826172, Throughput: 76.314555 im/s
Epoch 47, Train Loss: 9699.2080078, Time: 65.4137s, Throughput: 76.314342 im/s
Epoch 48, Iter 39, Loss: 9808.1259766, Throughput: 76.410036 im/s
Epoch 48, Train Loss: 9622.1748047, Time: 65.3319s, Throughput: 76.409813 im/s
Epoch 49, Iter 39, Loss: 9975.7539062, Throughput: 76.232249 im/s
Epoch 49, Train Loss: 9614.2431641, Time: 65.4843s, Throughput: 76.232000 im/s
Epoch 50, Iter 39, Loss: 9368.7148438, Throughput: 76.183760 im/s
Epoch 50, Train Loss: 9607.0214844, Time: 65.5260s, Throughput: 76.183553 im/s

```

***

## Appendix {#Appendix}

```
Julia Version 1.13.4
Commit c1ac32ab733 (2026-11-13 17:30 UTC)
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
