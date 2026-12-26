---
url: /previews/PR1905/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 24190.0410156, Throughput: 18.262191 im/s
Epoch 1, Train Loss: 39839.5859375, Time: 273.6237s, Throughput: 18.244034 im/s
Epoch 2, Iter 39, Loss: 18778.4824219, Throughput: 146.953574 im/s
Epoch 2, Train Loss: 20640.5644531, Time: 33.9701s, Throughput: 146.952693 im/s
Epoch 3, Iter 39, Loss: 15740.1669922, Throughput: 147.503198 im/s
Epoch 3, Train Loss: 17124.5957031, Time: 33.8435s, Throughput: 147.502431 im/s
Epoch 4, Iter 39, Loss: 14296.5546875, Throughput: 147.097061 im/s
Epoch 4, Train Loss: 15610.7001953, Time: 33.9369s, Throughput: 147.096368 im/s
Epoch 5, Iter 39, Loss: 14261.9179688, Throughput: 147.729514 im/s
Epoch 5, Train Loss: 14594.8896484, Time: 33.7917s, Throughput: 147.728728 im/s
Epoch 6, Iter 39, Loss: 13502.3759766, Throughput: 147.573567 im/s
Epoch 6, Train Loss: 14014.3476562, Time: 33.8274s, Throughput: 147.572891 im/s
Epoch 7, Iter 39, Loss: 13798.5898438, Throughput: 147.208119 im/s
Epoch 7, Train Loss: 13416.8281250, Time: 33.9113s, Throughput: 147.207411 im/s
Epoch 8, Iter 39, Loss: 13716.9746094, Throughput: 147.770674 im/s
Epoch 8, Train Loss: 13066.5957031, Time: 33.7823s, Throughput: 147.769786 im/s
Epoch 9, Iter 39, Loss: 12911.3906250, Throughput: 147.714702 im/s
Epoch 9, Train Loss: 12905.8994141, Time: 33.7951s, Throughput: 147.713937 im/s
Epoch 10, Iter 39, Loss: 12884.7216797, Throughput: 148.321493 im/s
Epoch 10, Train Loss: 12536.7519531, Time: 33.6568s, Throughput: 148.320652 im/s
Epoch 11, Iter 39, Loss: 12025.0410156, Throughput: 147.475362 im/s
Epoch 11, Train Loss: 12295.3066406, Time: 33.8499s, Throughput: 147.474539 im/s
Epoch 12, Iter 39, Loss: 11944.6201172, Throughput: 148.187720 im/s
Epoch 12, Train Loss: 12073.3544922, Time: 33.6872s, Throughput: 148.186892 im/s
Epoch 13, Iter 39, Loss: 11665.2773438, Throughput: 147.909831 im/s
Epoch 13, Train Loss: 11878.1035156, Time: 33.7505s, Throughput: 147.909095 im/s
Epoch 14, Iter 39, Loss: 11700.5214844, Throughput: 147.706584 im/s
Epoch 14, Train Loss: 11744.2050781, Time: 33.7969s, Throughput: 147.705937 im/s
Epoch 15, Iter 39, Loss: 10992.5947266, Throughput: 147.423913 im/s
Epoch 15, Train Loss: 11653.1181641, Time: 33.8617s, Throughput: 147.423191 im/s
Epoch 16, Iter 39, Loss: 11596.6748047, Throughput: 147.599656 im/s
Epoch 16, Train Loss: 11512.8955078, Time: 33.8214s, Throughput: 147.598989 im/s
Epoch 17, Iter 39, Loss: 12388.0644531, Throughput: 147.658625 im/s
Epoch 17, Train Loss: 11339.7373047, Time: 33.8079s, Throughput: 147.657922 im/s
Epoch 18, Iter 39, Loss: 11793.2714844, Throughput: 147.443302 im/s
Epoch 18, Train Loss: 11245.7236328, Time: 33.8572s, Throughput: 147.442602 im/s
Epoch 19, Iter 39, Loss: 11030.9052734, Throughput: 147.979089 im/s
Epoch 19, Train Loss: 11120.1533203, Time: 33.7347s, Throughput: 147.978247 im/s
Epoch 20, Iter 39, Loss: 10713.5781250, Throughput: 147.501821 im/s
Epoch 20, Train Loss: 11111.4931641, Time: 33.8438s, Throughput: 147.501120 im/s
Epoch 21, Iter 39, Loss: 10042.8378906, Throughput: 147.713656 im/s
Epoch 21, Train Loss: 10913.5332031, Time: 33.7953s, Throughput: 147.713001 im/s
Epoch 22, Iter 39, Loss: 11612.7812500, Throughput: 147.570907 im/s
Epoch 22, Train Loss: 10883.7656250, Time: 33.8279s, Throughput: 147.570288 im/s
Epoch 23, Iter 39, Loss: 11099.3740234, Throughput: 147.175626 im/s
Epoch 23, Train Loss: 10758.3818359, Time: 33.9188s, Throughput: 147.174914 im/s
Epoch 24, Iter 39, Loss: 10463.5380859, Throughput: 147.102721 im/s
Epoch 24, Train Loss: 10767.4228516, Time: 33.9356s, Throughput: 147.102015 im/s
Epoch 25, Iter 39, Loss: 11327.5869141, Throughput: 147.437320 im/s
Epoch 25, Train Loss: 10666.5917969, Time: 33.8586s, Throughput: 147.436697 im/s
Epoch 26, Iter 39, Loss: 11286.5878906, Throughput: 147.539530 im/s
Epoch 26, Train Loss: 10743.7734375, Time: 33.8352s, Throughput: 147.538733 im/s
Epoch 27, Iter 39, Loss: 11152.8867188, Throughput: 147.782061 im/s
Epoch 27, Train Loss: 10569.4707031, Time: 33.7796s, Throughput: 147.781331 im/s
Epoch 28, Iter 39, Loss: 11341.9140625, Throughput: 147.559674 im/s
Epoch 28, Train Loss: 10483.0244141, Time: 33.8306s, Throughput: 147.558910 im/s
Epoch 29, Iter 39, Loss: 10538.2636719, Throughput: 147.428994 im/s
Epoch 29, Train Loss: 10497.7792969, Time: 33.8605s, Throughput: 147.428241 im/s
Epoch 30, Iter 39, Loss: 9744.2929688, Throughput: 147.253540 im/s
Epoch 30, Train Loss: 10359.6884766, Time: 33.9009s, Throughput: 147.252833 im/s
Epoch 31, Iter 39, Loss: 10395.0078125, Throughput: 147.737376 im/s
Epoch 31, Train Loss: 10339.0830078, Time: 33.7899s, Throughput: 147.736651 im/s
Epoch 32, Iter 39, Loss: 9863.6787109, Throughput: 147.342240 im/s
Epoch 32, Train Loss: 10267.1113281, Time: 33.8805s, Throughput: 147.341501 im/s
Epoch 33, Iter 39, Loss: 10242.8046875, Throughput: 147.517957 im/s
Epoch 33, Train Loss: 10251.2089844, Time: 33.8401s, Throughput: 147.517316 im/s
Epoch 34, Iter 39, Loss: 10413.9062500, Throughput: 147.662211 im/s
Epoch 34, Train Loss: 10173.9091797, Time: 33.8070s, Throughput: 147.661526 im/s
Epoch 35, Iter 39, Loss: 9495.4453125, Throughput: 147.573131 im/s
Epoch 35, Train Loss: 10151.9072266, Time: 33.8275s, Throughput: 147.572451 im/s
Epoch 36, Iter 39, Loss: 10574.2460938, Throughput: 147.180711 im/s
Epoch 36, Train Loss: 10358.9873047, Time: 33.9176s, Throughput: 147.180060 im/s
Epoch 37, Iter 39, Loss: 10594.8125000, Throughput: 147.938648 im/s
Epoch 37, Train Loss: 10084.3017578, Time: 33.7439s, Throughput: 147.937863 im/s
Epoch 38, Iter 39, Loss: 9892.4863281, Throughput: 147.362108 im/s
Epoch 38, Train Loss: 9974.2402344, Time: 33.8759s, Throughput: 147.361316 im/s
Epoch 39, Iter 39, Loss: 10236.5664062, Throughput: 147.418963 im/s
Epoch 39, Train Loss: 10034.9042969, Time: 33.8629s, Throughput: 147.418136 im/s
Epoch 40, Iter 39, Loss: 9986.9902344, Throughput: 147.918426 im/s
Epoch 40, Train Loss: 9937.8232422, Time: 33.7485s, Throughput: 147.917654 im/s
Epoch 41, Iter 39, Loss: 10480.6328125, Throughput: 147.588306 im/s
Epoch 41, Train Loss: 9931.2666016, Time: 33.8240s, Throughput: 147.587608 im/s
Epoch 42, Iter 39, Loss: 10258.2724609, Throughput: 147.573773 im/s
Epoch 42, Train Loss: 9906.3212891, Time: 33.8273s, Throughput: 147.573079 im/s
Epoch 43, Iter 39, Loss: 9485.5097656, Throughput: 147.566592 im/s
Epoch 43, Train Loss: 9800.0097656, Time: 33.8290s, Throughput: 147.565911 im/s
Epoch 44, Iter 39, Loss: 9535.0996094, Throughput: 147.630775 im/s
Epoch 44, Train Loss: 9809.7851562, Time: 33.8142s, Throughput: 147.630089 im/s
Epoch 45, Iter 39, Loss: 9736.6357422, Throughput: 147.654620 im/s
Epoch 45, Train Loss: 9788.9072266, Time: 33.8088s, Throughput: 147.653826 im/s
Epoch 46, Iter 39, Loss: 9687.7880859, Throughput: 147.683592 im/s
Epoch 46, Train Loss: 9821.8544922, Time: 33.8022s, Throughput: 147.682909 im/s
Epoch 47, Iter 39, Loss: 9806.0615234, Throughput: 147.762133 im/s
Epoch 47, Train Loss: 9686.2080078, Time: 33.7842s, Throughput: 147.761498 im/s
Epoch 48, Iter 39, Loss: 10152.7773438, Throughput: 148.113432 im/s
Epoch 48, Train Loss: 9673.3115234, Time: 33.7041s, Throughput: 148.112583 im/s
Epoch 49, Iter 39, Loss: 10088.7226562, Throughput: 148.028700 im/s
Epoch 49, Train Loss: 9664.3056641, Time: 33.7233s, Throughput: 148.028012 im/s
Epoch 50, Iter 39, Loss: 10180.0546875, Throughput: 147.376207 im/s
Epoch 50, Train Loss: 9620.7744141, Time: 33.8733s, Throughput: 147.372923 im/s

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
  CPU: 4 × AMD EPYC 7763 64-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver3)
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
