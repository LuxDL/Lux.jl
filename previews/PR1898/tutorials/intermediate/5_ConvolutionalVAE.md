---
url: /previews/PR1898/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 25437.3867188, Throughput: 18.992703 im/s
Epoch 1, Train Loss: 40210.8125000, Time: 263.1030s, Throughput: 18.973556 im/s
Epoch 2, Iter 39, Loss: 18415.7773438, Throughput: 147.209751 im/s
Epoch 2, Train Loss: 20777.8964844, Time: 33.9110s, Throughput: 147.208952 im/s
Epoch 3, Iter 39, Loss: 16750.4257812, Throughput: 147.502601 im/s
Epoch 3, Train Loss: 17208.9648438, Time: 33.8436s, Throughput: 147.501860 im/s
Epoch 4, Iter 39, Loss: 14678.8154297, Throughput: 147.819292 im/s
Epoch 4, Train Loss: 15657.0869141, Time: 33.7711s, Throughput: 147.818491 im/s
Epoch 5, Iter 39, Loss: 14213.0283203, Throughput: 147.621637 im/s
Epoch 5, Train Loss: 14634.2050781, Time: 33.8164s, Throughput: 147.620887 im/s
Epoch 6, Iter 39, Loss: 14182.8271484, Throughput: 148.384610 im/s
Epoch 6, Train Loss: 13991.4580078, Time: 33.6425s, Throughput: 148.383868 im/s
Epoch 7, Iter 39, Loss: 12089.9492188, Throughput: 146.762117 im/s
Epoch 7, Train Loss: 13447.8281250, Time: 34.0144s, Throughput: 146.761366 im/s
Epoch 8, Iter 39, Loss: 12951.9345703, Throughput: 146.979998 im/s
Epoch 8, Train Loss: 13169.8105469, Time: 33.9640s, Throughput: 146.979276 im/s
Epoch 9, Iter 39, Loss: 11957.5507812, Throughput: 147.226319 im/s
Epoch 9, Train Loss: 12800.8798828, Time: 33.9071s, Throughput: 147.225629 im/s
Epoch 10, Iter 39, Loss: 12543.5761719, Throughput: 147.213098 im/s
Epoch 10, Train Loss: 12611.9794922, Time: 33.9102s, Throughput: 147.212430 im/s
Epoch 11, Iter 39, Loss: 12088.2304688, Throughput: 147.703464 im/s
Epoch 11, Train Loss: 12265.4462891, Time: 33.7976s, Throughput: 147.702716 im/s
Epoch 12, Iter 39, Loss: 12366.4785156, Throughput: 147.321750 im/s
Epoch 12, Train Loss: 12091.8193359, Time: 33.8852s, Throughput: 147.321063 im/s
Epoch 13, Iter 39, Loss: 11666.1015625, Throughput: 147.774896 im/s
Epoch 13, Train Loss: 11951.3261719, Time: 33.7813s, Throughput: 147.774244 im/s
Epoch 14, Iter 39, Loss: 12235.2089844, Throughput: 147.351477 im/s
Epoch 14, Train Loss: 11766.3906250, Time: 33.8783s, Throughput: 147.350777 im/s
Epoch 15, Iter 39, Loss: 10925.2480469, Throughput: 147.482482 im/s
Epoch 15, Train Loss: 11623.7343750, Time: 33.8482s, Throughput: 147.481784 im/s
Epoch 16, Iter 39, Loss: 11006.7402344, Throughput: 147.253215 im/s
Epoch 16, Train Loss: 11426.9863281, Time: 33.9010s, Throughput: 147.252463 im/s
Epoch 17, Iter 39, Loss: 11726.3642578, Throughput: 147.697735 im/s
Epoch 17, Train Loss: 11299.7255859, Time: 33.7990s, Throughput: 147.696839 im/s
Epoch 18, Iter 39, Loss: 11273.7773438, Throughput: 147.403737 im/s
Epoch 18, Train Loss: 11230.7519531, Time: 33.8663s, Throughput: 147.403058 im/s
Epoch 19, Iter 39, Loss: 12168.0693359, Throughput: 147.014082 im/s
Epoch 19, Train Loss: 11214.0556641, Time: 33.9561s, Throughput: 147.013389 im/s
Epoch 20, Iter 39, Loss: 11334.1523438, Throughput: 147.528307 im/s
Epoch 20, Train Loss: 11073.8212891, Time: 33.8377s, Throughput: 147.527639 im/s
Epoch 21, Iter 39, Loss: 11040.5068359, Throughput: 147.100815 im/s
Epoch 21, Train Loss: 10998.1484375, Time: 33.9361s, Throughput: 147.100143 im/s
Epoch 22, Iter 39, Loss: 11177.0322266, Throughput: 147.850438 im/s
Epoch 22, Train Loss: 10931.9414062, Time: 33.7640s, Throughput: 147.849750 im/s
Epoch 23, Iter 39, Loss: 11912.4863281, Throughput: 147.262710 im/s
Epoch 23, Train Loss: 10771.1582031, Time: 33.8988s, Throughput: 147.261967 im/s
Epoch 24, Iter 39, Loss: 10331.3437500, Throughput: 147.050506 im/s
Epoch 24, Train Loss: 10716.9707031, Time: 33.9477s, Throughput: 147.049796 im/s
Epoch 25, Iter 39, Loss: 10647.3662109, Throughput: 147.203857 im/s
Epoch 25, Train Loss: 10638.4228516, Time: 33.9123s, Throughput: 147.203141 im/s
Epoch 26, Iter 39, Loss: 10559.5078125, Throughput: 147.612436 im/s
Epoch 26, Train Loss: 10537.0634766, Time: 33.8185s, Throughput: 147.611703 im/s
Epoch 27, Iter 39, Loss: 10786.5644531, Throughput: 147.708874 im/s
Epoch 27, Train Loss: 10533.7294922, Time: 33.7964s, Throughput: 147.708053 im/s
Epoch 28, Iter 39, Loss: 10146.6474609, Throughput: 147.854799 im/s
Epoch 28, Train Loss: 10502.4394531, Time: 33.7630s, Throughput: 147.854054 im/s
Epoch 29, Iter 39, Loss: 10075.4511719, Throughput: 147.817568 im/s
Epoch 29, Train Loss: 10410.7568359, Time: 33.7715s, Throughput: 147.816925 im/s
Epoch 30, Iter 39, Loss: 9764.9531250, Throughput: 147.826563 im/s
Epoch 30, Train Loss: 10276.0722656, Time: 33.7695s, Throughput: 147.825880 im/s
Epoch 31, Iter 39, Loss: 10817.0312500, Throughput: 147.492917 im/s
Epoch 31, Train Loss: 10282.9355469, Time: 33.8459s, Throughput: 147.492041 im/s
Epoch 32, Iter 39, Loss: 10023.3798828, Throughput: 147.758686 im/s
Epoch 32, Train Loss: 10351.9667969, Time: 33.7850s, Throughput: 147.757890 im/s
Epoch 33, Iter 39, Loss: 10201.5859375, Throughput: 147.700266 im/s
Epoch 33, Train Loss: 10173.2695312, Time: 33.7983s, Throughput: 147.699549 im/s
Epoch 34, Iter 39, Loss: 10291.0361328, Throughput: 147.746367 im/s
Epoch 34, Train Loss: 10152.7294922, Time: 33.7878s, Throughput: 147.745610 im/s
Epoch 35, Iter 39, Loss: 10168.0351562, Throughput: 147.383722 im/s
Epoch 35, Train Loss: 10129.2285156, Time: 33.8709s, Throughput: 147.382999 im/s
Epoch 36, Iter 39, Loss: 10027.9238281, Throughput: 147.249253 im/s
Epoch 36, Train Loss: 10044.8095703, Time: 33.9019s, Throughput: 147.248592 im/s
Epoch 37, Iter 39, Loss: 10483.3867188, Throughput: 147.546281 im/s
Epoch 37, Train Loss: 10021.6044922, Time: 33.8336s, Throughput: 147.545575 im/s
Epoch 38, Iter 39, Loss: 9789.5009766, Throughput: 147.791582 im/s
Epoch 38, Train Loss: 9983.8144531, Time: 33.7774s, Throughput: 147.790925 im/s
Epoch 39, Iter 39, Loss: 9977.5878906, Throughput: 147.917011 im/s
Epoch 39, Train Loss: 9977.7636719, Time: 33.7488s, Throughput: 147.916200 im/s
Epoch 40, Iter 39, Loss: 10129.9394531, Throughput: 147.807064 im/s
Epoch 40, Train Loss: 9960.8447266, Time: 33.7739s, Throughput: 147.806312 im/s
Epoch 41, Iter 39, Loss: 10400.2568359, Throughput: 148.007191 im/s
Epoch 41, Train Loss: 9930.8164062, Time: 33.7282s, Throughput: 148.006515 im/s
Epoch 42, Iter 39, Loss: 10177.3857422, Throughput: 147.472386 im/s
Epoch 42, Train Loss: 9745.8105469, Time: 33.8506s, Throughput: 147.471737 im/s
Epoch 43, Iter 39, Loss: 10210.3886719, Throughput: 148.562621 im/s
Epoch 43, Train Loss: 9851.1259766, Time: 33.6022s, Throughput: 148.561843 im/s
Epoch 44, Iter 39, Loss: 9412.5156250, Throughput: 147.975072 im/s
Epoch 44, Train Loss: 9802.4042969, Time: 33.7356s, Throughput: 147.974299 im/s
Epoch 45, Iter 39, Loss: 9740.6679688, Throughput: 147.934768 im/s
Epoch 45, Train Loss: 9727.2958984, Time: 33.7448s, Throughput: 147.934093 im/s
Epoch 46, Iter 39, Loss: 9473.2607422, Throughput: 147.995031 im/s
Epoch 46, Train Loss: 9707.7050781, Time: 33.7310s, Throughput: 147.994299 im/s
Epoch 47, Iter 39, Loss: 10190.2968750, Throughput: 147.777319 im/s
Epoch 47, Train Loss: 9697.9482422, Time: 33.7807s, Throughput: 147.776676 im/s
Epoch 48, Iter 39, Loss: 10415.0429688, Throughput: 148.225370 im/s
Epoch 48, Train Loss: 9676.5957031, Time: 33.6786s, Throughput: 148.224610 im/s
Epoch 49, Iter 39, Loss: 10302.3662109, Throughput: 147.858798 im/s
Epoch 49, Train Loss: 9678.6679688, Time: 33.7621s, Throughput: 147.858066 im/s
Epoch 50, Iter 39, Loss: 9389.9042969, Throughput: 148.201981 im/s
Epoch 50, Train Loss: 9618.5488281, Time: 33.6839s, Throughput: 148.201265 im/s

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
