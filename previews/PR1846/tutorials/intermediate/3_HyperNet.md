---
url: /previews/PR1846/tutorials/intermediate/3_HyperNet.md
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
[  1/ 50]	       MNIST	Time 31.63064s	Training Accuracy: 35.35%	Test Accuracy: 37.50%
[  1/ 50]	FashionMNIST	Time 0.01417s	Training Accuracy: 32.62%	Test Accuracy: 43.75%
[  2/ 50]	       MNIST	Time 0.01223s	Training Accuracy: 41.80%	Test Accuracy: 37.50%
[  2/ 50]	FashionMNIST	Time 0.03520s	Training Accuracy: 57.62%	Test Accuracy: 65.62%
[  3/ 50]	       MNIST	Time 0.01218s	Training Accuracy: 55.76%	Test Accuracy: 46.88%
[  3/ 50]	FashionMNIST	Time 0.01115s	Training Accuracy: 67.19%	Test Accuracy: 68.75%
[  4/ 50]	       MNIST	Time 0.02320s	Training Accuracy: 66.41%	Test Accuracy: 56.25%
[  4/ 50]	FashionMNIST	Time 0.01198s	Training Accuracy: 74.51%	Test Accuracy: 65.62%
[  5/ 50]	       MNIST	Time 0.01134s	Training Accuracy: 75.78%	Test Accuracy: 53.12%
[  5/ 50]	FashionMNIST	Time 0.01113s	Training Accuracy: 78.91%	Test Accuracy: 65.62%
[  6/ 50]	       MNIST	Time 0.01182s	Training Accuracy: 80.66%	Test Accuracy: 56.25%
[  6/ 50]	FashionMNIST	Time 0.02212s	Training Accuracy: 82.52%	Test Accuracy: 68.75%
[  7/ 50]	       MNIST	Time 0.01353s	Training Accuracy: 84.96%	Test Accuracy: 59.38%
[  7/ 50]	FashionMNIST	Time 0.01159s	Training Accuracy: 84.28%	Test Accuracy: 68.75%
[  8/ 50]	       MNIST	Time 0.01996s	Training Accuracy: 89.84%	Test Accuracy: 62.50%
[  8/ 50]	FashionMNIST	Time 0.01158s	Training Accuracy: 87.01%	Test Accuracy: 68.75%
[  9/ 50]	       MNIST	Time 0.01128s	Training Accuracy: 92.29%	Test Accuracy: 68.75%
[  9/ 50]	FashionMNIST	Time 0.01134s	Training Accuracy: 91.02%	Test Accuracy: 71.88%
[ 10/ 50]	       MNIST	Time 0.01054s	Training Accuracy: 95.51%	Test Accuracy: 71.88%
[ 10/ 50]	FashionMNIST	Time 0.03182s	Training Accuracy: 91.89%	Test Accuracy: 71.88%
[ 11/ 50]	       MNIST	Time 0.01185s	Training Accuracy: 96.78%	Test Accuracy: 68.75%
[ 11/ 50]	FashionMNIST	Time 0.01261s	Training Accuracy: 93.36%	Test Accuracy: 71.88%
[ 12/ 50]	       MNIST	Time 0.01943s	Training Accuracy: 98.73%	Test Accuracy: 68.75%
[ 12/ 50]	FashionMNIST	Time 0.01156s	Training Accuracy: 95.70%	Test Accuracy: 71.88%
[ 13/ 50]	       MNIST	Time 0.01160s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 13/ 50]	FashionMNIST	Time 0.01213s	Training Accuracy: 95.31%	Test Accuracy: 75.00%
[ 14/ 50]	       MNIST	Time 0.01152s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 14/ 50]	FashionMNIST	Time 0.01973s	Training Accuracy: 98.44%	Test Accuracy: 75.00%
[ 15/ 50]	       MNIST	Time 0.01132s	Training Accuracy: 100.00%	Test Accuracy: 68.75%
[ 15/ 50]	FashionMNIST	Time 0.01092s	Training Accuracy: 99.32%	Test Accuracy: 78.12%
[ 16/ 50]	       MNIST	Time 0.01166s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 16/ 50]	FashionMNIST	Time 0.01187s	Training Accuracy: 99.71%	Test Accuracy: 81.25%
[ 17/ 50]	       MNIST	Time 0.01152s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 17/ 50]	FashionMNIST	Time 0.01253s	Training Accuracy: 97.17%	Test Accuracy: 78.12%
[ 18/ 50]	       MNIST	Time 0.01232s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 18/ 50]	FashionMNIST	Time 0.01970s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 19/ 50]	       MNIST	Time 0.01217s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 19/ 50]	FashionMNIST	Time 0.01148s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 20/ 50]	       MNIST	Time 0.01140s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 20/ 50]	FashionMNIST	Time 0.01109s	Training Accuracy: 99.80%	Test Accuracy: 78.12%
[ 21/ 50]	       MNIST	Time 0.01211s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 21/ 50]	FashionMNIST	Time 0.01142s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 22/ 50]	       MNIST	Time 0.01340s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 22/ 50]	FashionMNIST	Time 0.02221s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 23/ 50]	       MNIST	Time 0.01107s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 23/ 50]	FashionMNIST	Time 0.01190s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 24/ 50]	       MNIST	Time 0.01089s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 24/ 50]	FashionMNIST	Time 0.01032s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 25/ 50]	       MNIST	Time 0.01880s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 25/ 50]	FashionMNIST	Time 0.01153s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 26/ 50]	       MNIST	Time 0.01264s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 26/ 50]	FashionMNIST	Time 0.02093s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 27/ 50]	       MNIST	Time 0.01095s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 27/ 50]	FashionMNIST	Time 0.01131s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 28/ 50]	       MNIST	Time 0.01121s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 28/ 50]	FashionMNIST	Time 0.01185s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 29/ 50]	       MNIST	Time 0.02173s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 29/ 50]	FashionMNIST	Time 0.01111s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 30/ 50]	       MNIST	Time 0.01058s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 30/ 50]	FashionMNIST	Time 0.01964s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 31/ 50]	       MNIST	Time 0.01152s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 31/ 50]	FashionMNIST	Time 0.01262s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 32/ 50]	       MNIST	Time 0.01200s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 32/ 50]	FashionMNIST	Time 0.01398s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 33/ 50]	       MNIST	Time 0.01984s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 33/ 50]	FashionMNIST	Time 0.01067s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 34/ 50]	       MNIST	Time 0.01149s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 34/ 50]	FashionMNIST	Time 0.01165s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 35/ 50]	       MNIST	Time 0.01296s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 35/ 50]	FashionMNIST	Time 0.01124s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 36/ 50]	       MNIST	Time 0.01271s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 36/ 50]	FashionMNIST	Time 0.01159s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 37/ 50]	       MNIST	Time 0.01989s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 37/ 50]	FashionMNIST	Time 0.01058s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 38/ 50]	       MNIST	Time 0.01069s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 38/ 50]	FashionMNIST	Time 0.01229s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 39/ 50]	       MNIST	Time 0.01420s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 39/ 50]	FashionMNIST	Time 0.00990s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 40/ 50]	       MNIST	Time 0.01176s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 40/ 50]	FashionMNIST	Time 0.01099s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 41/ 50]	       MNIST	Time 0.02072s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 41/ 50]	FashionMNIST	Time 0.01218s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 42/ 50]	       MNIST	Time 0.01136s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 42/ 50]	FashionMNIST	Time 0.01173s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 43/ 50]	       MNIST	Time 0.01368s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 43/ 50]	FashionMNIST	Time 0.02028s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 44/ 50]	       MNIST	Time 0.01099s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 44/ 50]	FashionMNIST	Time 0.01302s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 45/ 50]	       MNIST	Time 0.02036s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 45/ 50]	FashionMNIST	Time 0.01172s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 46/ 50]	       MNIST	Time 0.01155s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 46/ 50]	FashionMNIST	Time 0.01252s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 47/ 50]	       MNIST	Time 0.01325s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 47/ 50]	FashionMNIST	Time 0.02178s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 48/ 50]	       MNIST	Time 0.01173s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 48/ 50]	FashionMNIST	Time 0.01149s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 49/ 50]	       MNIST	Time 0.01151s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 49/ 50]	FashionMNIST	Time 0.01141s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 50/ 50]	       MNIST	Time 0.01060s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 50/ 50]	FashionMNIST	Time 0.01133s	Training Accuracy: 100.00%	Test Accuracy: 75.00%

[FINAL]	       MNIST	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[FINAL]	FashionMNIST	Training Accuracy: 100.00%	Test Accuracy: 75.00%

```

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
