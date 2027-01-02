---
url: /previews/PR1925/tutorials/intermediate/3_HyperNet.md
---

# Training a HyperNetwork on MNIST and FashionMNIST {#Training-a-HyperNetwork-on-MNIST-and-FashionMNIST}

## Package Imports {#Package-Imports}

## Loading Datasets {#Loading-Datasets}

## Implement a HyperNet Layer {#Implement-a-HyperNet-Layer}

Defining functions on the CompactLuxLayer requires some understanding of how the layer is structured, as such we don't recommend doing it unless you are familiar with the internals. In this case, we simply write it to ignore the initialization of the `core_network` parameters.

## Create and Initialize the HyperNet {#Create-and-Initialize-the-HyperNet}

## Define Utility Functions {#Define-Utility-Functions}

## Training {#Training}

```
┌ Warning: Reactant unsafe_free! is not defined for OneHotArrays.OneHotMatrix{UInt32, Reactant.ConcretePJRTArray{UInt32, 1, 1}}.
└ @ ReactantExt ~/work/Lux.jl/Lux.jl/lib/MLDataDevices/ext/ReactantExt.jl:106
[  1/ 50]	       MNIST	Time 29.35939s	Training Accuracy: 35.35%	Test Accuracy: 37.50%
[  1/ 50]	FashionMNIST	Time 0.01331s	Training Accuracy: 32.81%	Test Accuracy: 43.75%
[  2/ 50]	       MNIST	Time 0.03932s	Training Accuracy: 41.70%	Test Accuracy: 40.62%
[  2/ 50]	FashionMNIST	Time 0.01292s	Training Accuracy: 58.20%	Test Accuracy: 65.62%
[  3/ 50]	       MNIST	Time 0.01043s	Training Accuracy: 56.05%	Test Accuracy: 43.75%
[  3/ 50]	FashionMNIST	Time 0.00889s	Training Accuracy: 68.36%	Test Accuracy: 68.75%
[  4/ 50]	       MNIST	Time 0.00952s	Training Accuracy: 66.70%	Test Accuracy: 56.25%
[  4/ 50]	FashionMNIST	Time 0.01939s	Training Accuracy: 74.22%	Test Accuracy: 65.62%
[  5/ 50]	       MNIST	Time 0.00987s	Training Accuracy: 75.78%	Test Accuracy: 56.25%
[  5/ 50]	FashionMNIST	Time 0.01130s	Training Accuracy: 78.32%	Test Accuracy: 65.62%
[  6/ 50]	       MNIST	Time 0.00936s	Training Accuracy: 80.08%	Test Accuracy: 56.25%
[  6/ 50]	FashionMNIST	Time 0.00896s	Training Accuracy: 82.91%	Test Accuracy: 68.75%
[  7/ 50]	       MNIST	Time 0.02172s	Training Accuracy: 85.25%	Test Accuracy: 56.25%
[  7/ 50]	FashionMNIST	Time 0.00978s	Training Accuracy: 84.38%	Test Accuracy: 68.75%
[  8/ 50]	       MNIST	Time 0.01037s	Training Accuracy: 88.87%	Test Accuracy: 59.38%
[  8/ 50]	FashionMNIST	Time 0.00803s	Training Accuracy: 87.40%	Test Accuracy: 68.75%
[  9/ 50]	       MNIST	Time 0.01238s	Training Accuracy: 91.80%	Test Accuracy: 71.88%
[  9/ 50]	FashionMNIST	Time 0.01958s	Training Accuracy: 90.62%	Test Accuracy: 68.75%
[ 10/ 50]	       MNIST	Time 0.00870s	Training Accuracy: 95.41%	Test Accuracy: 71.88%
[ 10/ 50]	FashionMNIST	Time 0.00883s	Training Accuracy: 92.68%	Test Accuracy: 71.88%
[ 11/ 50]	       MNIST	Time 0.00941s	Training Accuracy: 97.27%	Test Accuracy: 71.88%
[ 11/ 50]	FashionMNIST	Time 0.00994s	Training Accuracy: 93.46%	Test Accuracy: 75.00%
[ 12/ 50]	       MNIST	Time 0.01978s	Training Accuracy: 98.24%	Test Accuracy: 75.00%
[ 12/ 50]	FashionMNIST	Time 0.01291s	Training Accuracy: 94.92%	Test Accuracy: 71.88%
[ 13/ 50]	       MNIST	Time 0.01025s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 13/ 50]	FashionMNIST	Time 0.01066s	Training Accuracy: 95.41%	Test Accuracy: 71.88%
[ 14/ 50]	       MNIST	Time 0.01218s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 14/ 50]	FashionMNIST	Time 0.02104s	Training Accuracy: 97.85%	Test Accuracy: 71.88%
[ 15/ 50]	       MNIST	Time 0.00953s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 15/ 50]	FashionMNIST	Time 0.01168s	Training Accuracy: 98.83%	Test Accuracy: 75.00%
[ 16/ 50]	       MNIST	Time 0.00976s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 16/ 50]	FashionMNIST	Time 0.00985s	Training Accuracy: 99.32%	Test Accuracy: 78.12%
[ 17/ 50]	       MNIST	Time 0.02004s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 17/ 50]	FashionMNIST	Time 0.00905s	Training Accuracy: 97.17%	Test Accuracy: 75.00%
[ 18/ 50]	       MNIST	Time 0.01150s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 18/ 50]	FashionMNIST	Time 0.00998s	Training Accuracy: 99.32%	Test Accuracy: 75.00%
[ 19/ 50]	       MNIST	Time 0.01037s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 19/ 50]	FashionMNIST	Time 0.03444s	Training Accuracy: 99.51%	Test Accuracy: 75.00%
[ 20/ 50]	       MNIST	Time 0.01002s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 20/ 50]	FashionMNIST	Time 0.01065s	Training Accuracy: 99.80%	Test Accuracy: 75.00%
[ 21/ 50]	       MNIST	Time 0.00969s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 21/ 50]	FashionMNIST	Time 0.00993s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 22/ 50]	       MNIST	Time 0.02005s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 22/ 50]	FashionMNIST	Time 0.00977s	Training Accuracy: 99.80%	Test Accuracy: 81.25%
[ 23/ 50]	       MNIST	Time 0.01036s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 23/ 50]	FashionMNIST	Time 0.00913s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 24/ 50]	       MNIST	Time 0.00945s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 24/ 50]	FashionMNIST	Time 0.02252s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 25/ 50]	       MNIST	Time 0.01139s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 25/ 50]	FashionMNIST	Time 0.01016s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 26/ 50]	       MNIST	Time 0.01125s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 26/ 50]	FashionMNIST	Time 0.00911s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 27/ 50]	       MNIST	Time 0.01959s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 27/ 50]	FashionMNIST	Time 0.00963s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 28/ 50]	       MNIST	Time 0.00972s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 28/ 50]	FashionMNIST	Time 0.01059s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 29/ 50]	       MNIST	Time 0.00906s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 29/ 50]	FashionMNIST	Time 0.02028s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 30/ 50]	       MNIST	Time 0.00934s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 30/ 50]	FashionMNIST	Time 0.01185s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 31/ 50]	       MNIST	Time 0.01067s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 31/ 50]	FashionMNIST	Time 0.01174s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 32/ 50]	       MNIST	Time 0.00915s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 32/ 50]	FashionMNIST	Time 0.00942s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 33/ 50]	       MNIST	Time 0.01022s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 33/ 50]	FashionMNIST	Time 0.01696s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 34/ 50]	       MNIST	Time 0.01048s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 34/ 50]	FashionMNIST	Time 0.01117s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 35/ 50]	       MNIST	Time 0.01115s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 35/ 50]	FashionMNIST	Time 0.01044s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 36/ 50]	       MNIST	Time 0.01875s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 36/ 50]	FashionMNIST	Time 0.01011s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 37/ 50]	       MNIST	Time 0.01126s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 37/ 50]	FashionMNIST	Time 0.01099s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 38/ 50]	       MNIST	Time 0.01022s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 38/ 50]	FashionMNIST	Time 0.02179s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 39/ 50]	       MNIST	Time 0.01145s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 39/ 50]	FashionMNIST	Time 0.00952s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 40/ 50]	       MNIST	Time 0.00998s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 40/ 50]	FashionMNIST	Time 0.00908s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 41/ 50]	       MNIST	Time 0.02185s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 41/ 50]	FashionMNIST	Time 0.01281s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 42/ 50]	       MNIST	Time 0.01225s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 42/ 50]	FashionMNIST	Time 0.01122s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 43/ 50]	       MNIST	Time 0.00912s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 43/ 50]	FashionMNIST	Time 0.01944s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 44/ 50]	       MNIST	Time 0.00959s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 44/ 50]	FashionMNIST	Time 0.00987s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 45/ 50]	       MNIST	Time 0.01113s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 45/ 50]	FashionMNIST	Time 0.00909s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 46/ 50]	       MNIST	Time 0.01817s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 46/ 50]	FashionMNIST	Time 0.00862s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 47/ 50]	       MNIST	Time 0.01101s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 47/ 50]	FashionMNIST	Time 0.00883s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 48/ 50]	       MNIST	Time 0.00895s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 48/ 50]	FashionMNIST	Time 0.01834s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 49/ 50]	       MNIST	Time 0.01225s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 49/ 50]	FashionMNIST	Time 0.00907s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 50/ 50]	       MNIST	Time 0.00863s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 50/ 50]	FashionMNIST	Time 0.00886s	Training Accuracy: 100.00%	Test Accuracy: 78.12%

[FINAL]	       MNIST	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[FINAL]	FashionMNIST	Training Accuracy: 100.00%	Test Accuracy: 78.12%

```

## Appendix {#Appendix}

```
Julia Version 1.13.6
Commit e9123f2d814 (2026-12-28 16:20 UTC)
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
