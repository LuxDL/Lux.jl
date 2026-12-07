---
url: /previews/PR1848/tutorials/intermediate/3_HyperNet.md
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
[  1/ 50]	       MNIST	Time 22.30430s	Training Accuracy: 35.35%	Test Accuracy: 37.50%
[  1/ 50]	FashionMNIST	Time 0.01508s	Training Accuracy: 32.62%	Test Accuracy: 43.75%
[  2/ 50]	       MNIST	Time 0.01439s	Training Accuracy: 41.80%	Test Accuracy: 37.50%
[  2/ 50]	FashionMNIST	Time 0.02033s	Training Accuracy: 57.62%	Test Accuracy: 65.62%
[  3/ 50]	       MNIST	Time 0.01522s	Training Accuracy: 55.76%	Test Accuracy: 46.88%
[  3/ 50]	FashionMNIST	Time 0.01451s	Training Accuracy: 67.29%	Test Accuracy: 68.75%
[  4/ 50]	       MNIST	Time 0.01246s	Training Accuracy: 66.70%	Test Accuracy: 56.25%
[  4/ 50]	FashionMNIST	Time 0.01290s	Training Accuracy: 73.34%	Test Accuracy: 65.62%
[  5/ 50]	       MNIST	Time 0.01527s	Training Accuracy: 75.59%	Test Accuracy: 53.12%
[  5/ 50]	FashionMNIST	Time 0.01323s	Training Accuracy: 78.12%	Test Accuracy: 65.62%
[  6/ 50]	       MNIST	Time 0.01253s	Training Accuracy: 80.66%	Test Accuracy: 56.25%
[  6/ 50]	FashionMNIST	Time 0.01004s	Training Accuracy: 82.52%	Test Accuracy: 68.75%
[  7/ 50]	       MNIST	Time 0.00975s	Training Accuracy: 85.25%	Test Accuracy: 62.50%
[  7/ 50]	FashionMNIST	Time 0.00985s	Training Accuracy: 84.08%	Test Accuracy: 68.75%
[  8/ 50]	       MNIST	Time 0.01123s	Training Accuracy: 90.23%	Test Accuracy: 59.38%
[  8/ 50]	FashionMNIST	Time 0.01565s	Training Accuracy: 88.38%	Test Accuracy: 68.75%
[  9/ 50]	       MNIST	Time 0.01742s	Training Accuracy: 91.70%	Test Accuracy: 65.62%
[  9/ 50]	FashionMNIST	Time 0.01220s	Training Accuracy: 91.31%	Test Accuracy: 68.75%
[ 10/ 50]	       MNIST	Time 0.01992s	Training Accuracy: 95.61%	Test Accuracy: 71.88%
[ 10/ 50]	FashionMNIST	Time 0.01238s	Training Accuracy: 91.89%	Test Accuracy: 65.62%
[ 11/ 50]	       MNIST	Time 0.01475s	Training Accuracy: 97.27%	Test Accuracy: 65.62%
[ 11/ 50]	FashionMNIST	Time 0.01302s	Training Accuracy: 93.75%	Test Accuracy: 68.75%
[ 12/ 50]	       MNIST	Time 0.01221s	Training Accuracy: 98.63%	Test Accuracy: 65.62%
[ 12/ 50]	FashionMNIST	Time 0.01379s	Training Accuracy: 95.41%	Test Accuracy: 71.88%
[ 13/ 50]	       MNIST	Time 0.01175s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 13/ 50]	FashionMNIST	Time 0.01407s	Training Accuracy: 95.51%	Test Accuracy: 71.88%
[ 14/ 50]	       MNIST	Time 0.01177s	Training Accuracy: 100.00%	Test Accuracy: 68.75%
[ 14/ 50]	FashionMNIST	Time 0.01920s	Training Accuracy: 98.73%	Test Accuracy: 78.12%
[ 15/ 50]	       MNIST	Time 0.01342s	Training Accuracy: 100.00%	Test Accuracy: 68.75%
[ 15/ 50]	FashionMNIST	Time 0.02077s	Training Accuracy: 99.22%	Test Accuracy: 71.88%
[ 16/ 50]	       MNIST	Time 0.01352s	Training Accuracy: 100.00%	Test Accuracy: 68.75%
[ 16/ 50]	FashionMNIST	Time 0.01030s	Training Accuracy: 99.51%	Test Accuracy: 78.12%
[ 17/ 50]	       MNIST	Time 0.01357s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 17/ 50]	FashionMNIST	Time 0.01227s	Training Accuracy: 99.02%	Test Accuracy: 75.00%
[ 18/ 50]	       MNIST	Time 0.01275s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 18/ 50]	FashionMNIST	Time 0.01544s	Training Accuracy: 99.61%	Test Accuracy: 75.00%
[ 19/ 50]	       MNIST	Time 0.01236s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 19/ 50]	FashionMNIST	Time 0.01271s	Training Accuracy: 99.61%	Test Accuracy: 75.00%
[ 20/ 50]	       MNIST	Time 0.02158s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 20/ 50]	FashionMNIST	Time 0.01297s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 21/ 50]	       MNIST	Time 0.02168s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 21/ 50]	FashionMNIST	Time 0.01670s	Training Accuracy: 99.90%	Test Accuracy: 78.12%
[ 22/ 50]	       MNIST	Time 0.01483s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 22/ 50]	FashionMNIST	Time 0.01392s	Training Accuracy: 99.90%	Test Accuracy: 78.12%
[ 23/ 50]	       MNIST	Time 0.01498s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 23/ 50]	FashionMNIST	Time 0.01291s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 24/ 50]	       MNIST	Time 0.01446s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 24/ 50]	FashionMNIST	Time 0.01508s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 25/ 50]	       MNIST	Time 0.01447s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 25/ 50]	FashionMNIST	Time 0.02764s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 26/ 50]	       MNIST	Time 0.01336s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 26/ 50]	FashionMNIST	Time 0.01966s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 27/ 50]	       MNIST	Time 0.01103s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 27/ 50]	FashionMNIST	Time 0.01364s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 28/ 50]	       MNIST	Time 0.01066s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 28/ 50]	FashionMNIST	Time 0.01194s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 29/ 50]	       MNIST	Time 0.01531s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 29/ 50]	FashionMNIST	Time 0.01221s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 30/ 50]	       MNIST	Time 0.01284s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 30/ 50]	FashionMNIST	Time 0.01225s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 31/ 50]	       MNIST	Time 0.01963s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 31/ 50]	FashionMNIST	Time 0.01440s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 32/ 50]	       MNIST	Time 0.01804s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 32/ 50]	FashionMNIST	Time 0.01302s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 33/ 50]	       MNIST	Time 0.01007s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 33/ 50]	FashionMNIST	Time 0.01083s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 34/ 50]	       MNIST	Time 0.01209s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 34/ 50]	FashionMNIST	Time 0.01442s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 35/ 50]	       MNIST	Time 0.01086s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 35/ 50]	FashionMNIST	Time 0.01333s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 36/ 50]	       MNIST	Time 0.01149s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 36/ 50]	FashionMNIST	Time 0.02061s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 37/ 50]	       MNIST	Time 0.01213s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 37/ 50]	FashionMNIST	Time 0.02294s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 38/ 50]	       MNIST	Time 0.01114s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 38/ 50]	FashionMNIST	Time 0.01460s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 39/ 50]	       MNIST	Time 0.01259s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 39/ 50]	FashionMNIST	Time 0.01019s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 40/ 50]	       MNIST	Time 0.01142s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 40/ 50]	FashionMNIST	Time 0.01209s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 41/ 50]	       MNIST	Time 0.01224s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 41/ 50]	FashionMNIST	Time 0.01544s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 42/ 50]	       MNIST	Time 0.01891s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 42/ 50]	FashionMNIST	Time 0.01247s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 43/ 50]	       MNIST	Time 0.01971s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 43/ 50]	FashionMNIST	Time 0.01354s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 44/ 50]	       MNIST	Time 0.02268s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 44/ 50]	FashionMNIST	Time 0.01300s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 45/ 50]	       MNIST	Time 0.01370s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 45/ 50]	FashionMNIST	Time 0.01444s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 46/ 50]	       MNIST	Time 0.01183s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 46/ 50]	FashionMNIST	Time 0.01564s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 47/ 50]	       MNIST	Time 0.01091s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 47/ 50]	FashionMNIST	Time 0.01877s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 48/ 50]	       MNIST	Time 0.01493s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 48/ 50]	FashionMNIST	Time 0.01995s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 49/ 50]	       MNIST	Time 0.01196s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 49/ 50]	FashionMNIST	Time 0.01192s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 50/ 50]	       MNIST	Time 0.01454s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 50/ 50]	FashionMNIST	Time 0.01507s	Training Accuracy: 100.00%	Test Accuracy: 75.00%

[FINAL]	       MNIST	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[FINAL]	FashionMNIST	Training Accuracy: 100.00%	Test Accuracy: 75.00%

```

## Appendix {#Appendix}

```
Julia Version 1.13.4
Commit c1ac32ab733 (2026-11-13 17:30 UTC)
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
