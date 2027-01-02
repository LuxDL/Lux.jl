---
url: /previews/PR1845/tutorials/intermediate/3_HyperNet.md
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
[  1/ 50]	       MNIST	Time 31.19055s	Training Accuracy: 35.35%	Test Accuracy: 37.50%
[  1/ 50]	FashionMNIST	Time 0.01499s	Training Accuracy: 32.81%	Test Accuracy: 43.75%
[  2/ 50]	       MNIST	Time 0.01183s	Training Accuracy: 41.70%	Test Accuracy: 40.62%
[  2/ 50]	FashionMNIST	Time 0.01190s	Training Accuracy: 58.20%	Test Accuracy: 65.62%
[  3/ 50]	       MNIST	Time 0.01667s	Training Accuracy: 56.05%	Test Accuracy: 43.75%
[  3/ 50]	FashionMNIST	Time 0.01164s	Training Accuracy: 68.36%	Test Accuracy: 68.75%
[  4/ 50]	       MNIST	Time 0.01090s	Training Accuracy: 66.70%	Test Accuracy: 56.25%
[  4/ 50]	FashionMNIST	Time 0.01060s	Training Accuracy: 74.22%	Test Accuracy: 65.62%
[  5/ 50]	       MNIST	Time 0.01122s	Training Accuracy: 75.78%	Test Accuracy: 56.25%
[  5/ 50]	FashionMNIST	Time 0.01000s	Training Accuracy: 78.32%	Test Accuracy: 65.62%
[  6/ 50]	       MNIST	Time 0.02178s	Training Accuracy: 80.08%	Test Accuracy: 56.25%
[  6/ 50]	FashionMNIST	Time 0.01078s	Training Accuracy: 82.91%	Test Accuracy: 68.75%
[  7/ 50]	       MNIST	Time 0.01155s	Training Accuracy: 85.25%	Test Accuracy: 56.25%
[  7/ 50]	FashionMNIST	Time 0.01034s	Training Accuracy: 84.38%	Test Accuracy: 68.75%
[  8/ 50]	       MNIST	Time 0.00977s	Training Accuracy: 88.87%	Test Accuracy: 59.38%
[  8/ 50]	FashionMNIST	Time 0.00877s	Training Accuracy: 87.40%	Test Accuracy: 68.75%
[  9/ 50]	       MNIST	Time 0.01200s	Training Accuracy: 91.80%	Test Accuracy: 71.88%
[  9/ 50]	FashionMNIST	Time 0.01022s	Training Accuracy: 90.62%	Test Accuracy: 68.75%
[ 10/ 50]	       MNIST	Time 0.01930s	Training Accuracy: 95.41%	Test Accuracy: 71.88%
[ 10/ 50]	FashionMNIST	Time 0.01054s	Training Accuracy: 92.68%	Test Accuracy: 71.88%
[ 11/ 50]	       MNIST	Time 0.01249s	Training Accuracy: 97.27%	Test Accuracy: 71.88%
[ 11/ 50]	FashionMNIST	Time 0.01083s	Training Accuracy: 93.46%	Test Accuracy: 75.00%
[ 12/ 50]	       MNIST	Time 0.01080s	Training Accuracy: 98.24%	Test Accuracy: 75.00%
[ 12/ 50]	FashionMNIST	Time 0.01256s	Training Accuracy: 94.92%	Test Accuracy: 71.88%
[ 13/ 50]	       MNIST	Time 0.01040s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 13/ 50]	FashionMNIST	Time 0.01020s	Training Accuracy: 95.41%	Test Accuracy: 71.88%
[ 14/ 50]	       MNIST	Time 0.02412s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 14/ 50]	FashionMNIST	Time 0.01814s	Training Accuracy: 97.85%	Test Accuracy: 71.88%
[ 15/ 50]	       MNIST	Time 0.01038s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 15/ 50]	FashionMNIST	Time 0.01135s	Training Accuracy: 98.83%	Test Accuracy: 75.00%
[ 16/ 50]	       MNIST	Time 0.00976s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 16/ 50]	FashionMNIST	Time 0.00962s	Training Accuracy: 99.32%	Test Accuracy: 78.12%
[ 17/ 50]	       MNIST	Time 0.01020s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 17/ 50]	FashionMNIST	Time 0.01098s	Training Accuracy: 97.17%	Test Accuracy: 75.00%
[ 18/ 50]	       MNIST	Time 0.02281s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 18/ 50]	FashionMNIST	Time 0.01272s	Training Accuracy: 99.32%	Test Accuracy: 75.00%
[ 19/ 50]	       MNIST	Time 0.00995s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 19/ 50]	FashionMNIST	Time 0.01119s	Training Accuracy: 99.51%	Test Accuracy: 75.00%
[ 20/ 50]	       MNIST	Time 0.01181s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 20/ 50]	FashionMNIST	Time 0.02259s	Training Accuracy: 99.80%	Test Accuracy: 75.00%
[ 21/ 50]	       MNIST	Time 0.00928s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 21/ 50]	FashionMNIST	Time 0.01149s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 22/ 50]	       MNIST	Time 0.02288s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 22/ 50]	FashionMNIST	Time 0.01084s	Training Accuracy: 99.80%	Test Accuracy: 81.25%
[ 23/ 50]	       MNIST	Time 0.01255s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 23/ 50]	FashionMNIST	Time 0.01226s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 24/ 50]	       MNIST	Time 0.01040s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 24/ 50]	FashionMNIST	Time 0.02071s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 25/ 50]	       MNIST	Time 0.01144s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 25/ 50]	FashionMNIST	Time 0.01358s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 26/ 50]	       MNIST	Time 0.02141s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 26/ 50]	FashionMNIST	Time 0.01221s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 27/ 50]	       MNIST	Time 0.00982s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 27/ 50]	FashionMNIST	Time 0.00919s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 28/ 50]	       MNIST	Time 0.00893s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 28/ 50]	FashionMNIST	Time 0.01948s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 29/ 50]	       MNIST	Time 0.01010s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 29/ 50]	FashionMNIST	Time 0.01238s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 30/ 50]	       MNIST	Time 0.01829s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 30/ 50]	FashionMNIST	Time 0.00996s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 31/ 50]	       MNIST	Time 0.01019s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 31/ 50]	FashionMNIST	Time 0.01053s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 32/ 50]	       MNIST	Time 0.01222s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 32/ 50]	FashionMNIST	Time 0.02170s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 33/ 50]	       MNIST	Time 0.01301s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 33/ 50]	FashionMNIST	Time 0.01166s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 34/ 50]	       MNIST	Time 0.00956s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 34/ 50]	FashionMNIST	Time 0.01034s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 35/ 50]	       MNIST	Time 0.00959s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 35/ 50]	FashionMNIST	Time 0.01041s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 36/ 50]	       MNIST	Time 0.01542s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 36/ 50]	FashionMNIST	Time 0.02220s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 37/ 50]	       MNIST	Time 0.01129s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 37/ 50]	FashionMNIST	Time 0.01008s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 38/ 50]	       MNIST	Time 0.00989s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 38/ 50]	FashionMNIST	Time 0.01114s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 39/ 50]	       MNIST	Time 0.00995s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 39/ 50]	FashionMNIST	Time 0.01070s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 40/ 50]	       MNIST	Time 0.01048s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 40/ 50]	FashionMNIST	Time 0.02113s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 41/ 50]	       MNIST	Time 0.01137s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 41/ 50]	FashionMNIST	Time 0.01271s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 42/ 50]	       MNIST	Time 0.01053s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 42/ 50]	FashionMNIST	Time 0.01116s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 43/ 50]	       MNIST	Time 0.00933s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 43/ 50]	FashionMNIST	Time 0.01004s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 44/ 50]	       MNIST	Time 0.01106s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 44/ 50]	FashionMNIST	Time 0.02262s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 45/ 50]	       MNIST	Time 0.01060s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 45/ 50]	FashionMNIST	Time 0.01020s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 46/ 50]	       MNIST	Time 0.00936s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 46/ 50]	FashionMNIST	Time 0.01134s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 47/ 50]	       MNIST	Time 0.02243s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 47/ 50]	FashionMNIST	Time 0.01130s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 48/ 50]	       MNIST	Time 0.01001s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 48/ 50]	FashionMNIST	Time 0.02298s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 49/ 50]	       MNIST	Time 0.00949s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 49/ 50]	FashionMNIST	Time 0.01165s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 50/ 50]	       MNIST	Time 0.01010s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 50/ 50]	FashionMNIST	Time 0.01020s	Training Accuracy: 100.00%	Test Accuracy: 78.12%

[FINAL]	       MNIST	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[FINAL]	FashionMNIST	Training Accuracy: 100.00%	Test Accuracy: 78.12%

```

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
