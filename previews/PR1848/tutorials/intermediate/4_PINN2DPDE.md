---
url: /previews/PR1848/tutorials/intermediate/4_PINN2DPDE.md
---

# Training a PINN on 2D PDE {#Training-a-PINN-on-2D-PDE}

In this tutorial we will go over using a PINN to solve 2D PDEs. We will be using the system from [NeuralPDE Tutorials](https://docs.sciml.ai/NeuralPDE/stable/tutorials/gpu/). However, we will be using our custom loss function and use nested AD capabilities of Lux.jl.

This is a demonstration of Lux.jl. For serious use cases of PINNs, please refer to the package: [NeuralPDE.jl](https://github.com/SciML/NeuralPDE.jl).

## Package Imports {#Package-Imports}

## Problem Definition {#Problem-Definition}

Since Lux supports efficient nested AD upto 2nd order, we will rewrite the problem with first order derivatives, so that we can compute the gradients of the loss using 2nd order AD.

## Define the Neural Networks {#Define-the-Neural-Networks}

All the networks take 3 input variables and output a scalar value. Here, we will define a wrapper over the 3 networks, so that we can train them using [`Training.TrainState`](/api/Lux/utilities#Lux.Training.TrainState).

## Define the Loss Functions {#Define-the-Loss-Functions}

We will define a custom loss function to compute the loss using 2nd order AD. For that, first we'll need to define the derivatives of our model:

We will use the following loss function

Additionally, we need to compute the loss with respect to the boundary conditions.

## Generate the Data {#Generate-the-Data}

We will generate some random data to train the model on. We will take data on a square spatial and temporal domain $x \in \[0, 2]$, $y \in \[0, 2]$, and $t \in \[0, 2]$. Typically, you want to be smarter about the sampling process, but for the sake of simplicity, we will skip that.

## Training {#Training}

```
Iteration: [     1/ 50000] 	 Loss: 19.575370789 (19.575370789) 	 Physics Loss: 15.844475746 (15.844475746) 	 Data Loss: 2.297609329 (2.297609329) 	 BC Loss: 1.433284044 (1.433284044)
Iteration: [  1001/ 50000] 	 Loss: 0.025148135 (0.019106071) 	 Physics Loss: 0.003427943 (0.000862859) 	 Data Loss: 0.009048493 (0.007053738) 	 BC Loss: 0.012671700 (0.011189476)
Iteration: [  2001/ 50000] 	 Loss: 0.021117285 (0.017542703) 	 Physics Loss: 0.000904973 (0.001242473) 	 Data Loss: 0.008763552 (0.005630504) 	 BC Loss: 0.011448760 (0.010669724)
Iteration: [  3001/ 50000] 	 Loss: 0.008555831 (0.010197757) 	 Physics Loss: 0.001971960 (0.001689514) 	 Data Loss: 0.002369115 (0.002719815) 	 BC Loss: 0.004214756 (0.005788427)
Iteration: [  4001/ 50000] 	 Loss: 0.004839302 (0.005516128) 	 Physics Loss: 0.002691830 (0.002357878) 	 Data Loss: 0.000913094 (0.001411880) 	 BC Loss: 0.001234378 (0.001746370)
Iteration: [  5001/ 50000] 	 Loss: 0.005594220 (0.003661345) 	 Physics Loss: 0.003103905 (0.001776703) 	 Data Loss: 0.001234742 (0.000926072) 	 BC Loss: 0.001255573 (0.000958570)
Iteration: [  6001/ 50000] 	 Loss: 0.000774199 (0.000953147) 	 Physics Loss: 0.000212446 (0.000259031) 	 Data Loss: 0.000440734 (0.000570357) 	 BC Loss: 0.000121019 (0.000123759)
Iteration: [  7001/ 50000] 	 Loss: 0.000656304 (0.000798631) 	 Physics Loss: 0.000268974 (0.000291902) 	 Data Loss: 0.000272143 (0.000426179) 	 BC Loss: 0.000115187 (0.000080550)
Iteration: [  8001/ 50000] 	 Loss: 0.000408565 (0.000631712) 	 Physics Loss: 0.000170293 (0.000232238) 	 Data Loss: 0.000186560 (0.000336785) 	 BC Loss: 0.000051712 (0.000062688)
Iteration: [  9001/ 50000] 	 Loss: 0.000450519 (0.000572781) 	 Physics Loss: 0.000251607 (0.000207053) 	 Data Loss: 0.000168176 (0.000309249) 	 BC Loss: 0.000030736 (0.000056480)
Iteration: [ 10001/ 50000] 	 Loss: 0.000539912 (0.000506876) 	 Physics Loss: 0.000245891 (0.000180957) 	 Data Loss: 0.000239045 (0.000273963) 	 BC Loss: 0.000054976 (0.000051956)
Iteration: [ 11001/ 50000] 	 Loss: 0.000399381 (0.000324058) 	 Physics Loss: 0.000064519 (0.000050269) 	 Data Loss: 0.000306237 (0.000239405) 	 BC Loss: 0.000028625 (0.000034384)
Iteration: [ 12001/ 50000] 	 Loss: 0.000251646 (0.000331715) 	 Physics Loss: 0.000040820 (0.000055971) 	 Data Loss: 0.000171246 (0.000241196) 	 BC Loss: 0.000039580 (0.000034548)
Iteration: [ 13001/ 50000] 	 Loss: 0.000238761 (0.000315373) 	 Physics Loss: 0.000035624 (0.000052151) 	 Data Loss: 0.000175712 (0.000228743) 	 BC Loss: 0.000027424 (0.000034479)
Iteration: [ 14001/ 50000] 	 Loss: 0.000251693 (0.000323633) 	 Physics Loss: 0.000038290 (0.000055938) 	 Data Loss: 0.000181248 (0.000235798) 	 BC Loss: 0.000032156 (0.000031897)
Iteration: [ 15001/ 50000] 	 Loss: 0.000228392 (0.000318541) 	 Physics Loss: 0.000041682 (0.000062034) 	 Data Loss: 0.000156114 (0.000225861) 	 BC Loss: 0.000030596 (0.000030647)
Iteration: [ 16001/ 50000] 	 Loss: 0.000306876 (0.000283628) 	 Physics Loss: 0.000052410 (0.000047850) 	 Data Loss: 0.000224056 (0.000205312) 	 BC Loss: 0.000030409 (0.000030467)
Iteration: [ 17001/ 50000] 	 Loss: 0.000368212 (0.000276358) 	 Physics Loss: 0.000058796 (0.000045517) 	 Data Loss: 0.000263796 (0.000202822) 	 BC Loss: 0.000045620 (0.000028019)
Iteration: [ 18001/ 50000] 	 Loss: 0.000298351 (0.000270684) 	 Physics Loss: 0.000068363 (0.000047765) 	 Data Loss: 0.000208881 (0.000195097) 	 BC Loss: 0.000021107 (0.000027822)
Iteration: [ 19001/ 50000] 	 Loss: 0.000329470 (0.000276219) 	 Physics Loss: 0.000084358 (0.000061920) 	 Data Loss: 0.000215840 (0.000186905) 	 BC Loss: 0.000029272 (0.000027395)
Iteration: [ 20001/ 50000] 	 Loss: 0.000263973 (0.000252286) 	 Physics Loss: 0.000050731 (0.000040489) 	 Data Loss: 0.000192507 (0.000184909) 	 BC Loss: 0.000020735 (0.000026888)
Iteration: [ 21001/ 50000] 	 Loss: 0.000319585 (0.000257538) 	 Physics Loss: 0.000050054 (0.000049474) 	 Data Loss: 0.000246727 (0.000182599) 	 BC Loss: 0.000022805 (0.000025465)
Iteration: [ 22001/ 50000] 	 Loss: 0.000345477 (0.000267610) 	 Physics Loss: 0.000097395 (0.000058407) 	 Data Loss: 0.000220139 (0.000182799) 	 BC Loss: 0.000027944 (0.000026404)
Iteration: [ 23001/ 50000] 	 Loss: 0.000232651 (0.000233986) 	 Physics Loss: 0.000022819 (0.000038231) 	 Data Loss: 0.000187922 (0.000171700) 	 BC Loss: 0.000021910 (0.000024056)
Iteration: [ 24001/ 50000] 	 Loss: 0.000268591 (0.000225045) 	 Physics Loss: 0.000039549 (0.000030829) 	 Data Loss: 0.000202421 (0.000169877) 	 BC Loss: 0.000026621 (0.000024340)
Iteration: [ 25001/ 50000] 	 Loss: 0.000273249 (0.000237948) 	 Physics Loss: 0.000045080 (0.000054726) 	 Data Loss: 0.000197426 (0.000159267) 	 BC Loss: 0.000030743 (0.000023955)
Iteration: [ 26001/ 50000] 	 Loss: 0.000185395 (0.000239244) 	 Physics Loss: 0.000024311 (0.000045249) 	 Data Loss: 0.000141317 (0.000170636) 	 BC Loss: 0.000019768 (0.000023359)
Iteration: [ 27001/ 50000] 	 Loss: 0.000201321 (0.000218757) 	 Physics Loss: 0.000032250 (0.000037849) 	 Data Loss: 0.000152705 (0.000159435) 	 BC Loss: 0.000016366 (0.000021473)
Iteration: [ 28001/ 50000] 	 Loss: 0.000206704 (0.000229271) 	 Physics Loss: 0.000031292 (0.000045533) 	 Data Loss: 0.000158541 (0.000160989) 	 BC Loss: 0.000016872 (0.000022748)
Iteration: [ 29001/ 50000] 	 Loss: 0.000245987 (0.000217507) 	 Physics Loss: 0.000044562 (0.000035144) 	 Data Loss: 0.000184293 (0.000161256) 	 BC Loss: 0.000017132 (0.000021107)
Iteration: [ 30001/ 50000] 	 Loss: 0.000185878 (0.000195069) 	 Physics Loss: 0.000025829 (0.000024431) 	 Data Loss: 0.000142752 (0.000148894) 	 BC Loss: 0.000017297 (0.000021744)
Iteration: [ 31001/ 50000] 	 Loss: 0.000179065 (0.000204906) 	 Physics Loss: 0.000034364 (0.000025810) 	 Data Loss: 0.000127311 (0.000158480) 	 BC Loss: 0.000017390 (0.000020616)
Iteration: [ 32001/ 50000] 	 Loss: 0.000209146 (0.000215421) 	 Physics Loss: 0.000035763 (0.000037535) 	 Data Loss: 0.000151337 (0.000153875) 	 BC Loss: 0.000022046 (0.000024011)
Iteration: [ 33001/ 50000] 	 Loss: 0.000239926 (0.000197654) 	 Physics Loss: 0.000032873 (0.000025526) 	 Data Loss: 0.000187317 (0.000152185) 	 BC Loss: 0.000019736 (0.000019943)
Iteration: [ 34001/ 50000] 	 Loss: 0.000173771 (0.000197104) 	 Physics Loss: 0.000029962 (0.000023467) 	 Data Loss: 0.000129115 (0.000153041) 	 BC Loss: 0.000014694 (0.000020596)
Iteration: [ 35001/ 50000] 	 Loss: 0.000197769 (0.000195259) 	 Physics Loss: 0.000033580 (0.000028975) 	 Data Loss: 0.000141419 (0.000144060) 	 BC Loss: 0.000022770 (0.000022224)
Iteration: [ 36001/ 50000] 	 Loss: 0.000173965 (0.000209618) 	 Physics Loss: 0.000030235 (0.000041283) 	 Data Loss: 0.000125020 (0.000147709) 	 BC Loss: 0.000018711 (0.000020626)
Iteration: [ 37001/ 50000] 	 Loss: 0.000196313 (0.000212381) 	 Physics Loss: 0.000024549 (0.000035959) 	 Data Loss: 0.000154684 (0.000154815) 	 BC Loss: 0.000017080 (0.000021608)
Iteration: [ 38001/ 50000] 	 Loss: 0.000167562 (0.000196968) 	 Physics Loss: 0.000020428 (0.000025896) 	 Data Loss: 0.000131625 (0.000151006) 	 BC Loss: 0.000015510 (0.000020066)
Iteration: [ 39001/ 50000] 	 Loss: 0.000205250 (0.000193026) 	 Physics Loss: 0.000034347 (0.000025156) 	 Data Loss: 0.000148314 (0.000147837) 	 BC Loss: 0.000022589 (0.000020033)
Iteration: [ 40001/ 50000] 	 Loss: 0.000235723 (0.000192707) 	 Physics Loss: 0.000024021 (0.000027160) 	 Data Loss: 0.000194599 (0.000145477) 	 BC Loss: 0.000017103 (0.000020070)
Iteration: [ 41001/ 50000] 	 Loss: 0.000221198 (0.000181853) 	 Physics Loss: 0.000029545 (0.000022006) 	 Data Loss: 0.000170603 (0.000140985) 	 BC Loss: 0.000021050 (0.000018862)
Iteration: [ 42001/ 50000] 	 Loss: 0.000230892 (0.000192431) 	 Physics Loss: 0.000030002 (0.000028548) 	 Data Loss: 0.000180805 (0.000143991) 	 BC Loss: 0.000020086 (0.000019892)
Iteration: [ 43001/ 50000] 	 Loss: 0.000208748 (0.000201147) 	 Physics Loss: 0.000038923 (0.000030217) 	 Data Loss: 0.000146945 (0.000149837) 	 BC Loss: 0.000022880 (0.000021094)
Iteration: [ 44001/ 50000] 	 Loss: 0.000169364 (0.000183193) 	 Physics Loss: 0.000015955 (0.000024874) 	 Data Loss: 0.000134557 (0.000139696) 	 BC Loss: 0.000018851 (0.000018623)
Iteration: [ 45001/ 50000] 	 Loss: 0.000134952 (0.000182345) 	 Physics Loss: 0.000017032 (0.000026489) 	 Data Loss: 0.000098258 (0.000136620) 	 BC Loss: 0.000019662 (0.000019236)
Iteration: [ 46001/ 50000] 	 Loss: 0.000175996 (0.000183969) 	 Physics Loss: 0.000017569 (0.000020116) 	 Data Loss: 0.000137979 (0.000144188) 	 BC Loss: 0.000020448 (0.000019664)
Iteration: [ 47001/ 50000] 	 Loss: 0.000173612 (0.000182516) 	 Physics Loss: 0.000033127 (0.000023116) 	 Data Loss: 0.000114959 (0.000140155) 	 BC Loss: 0.000025526 (0.000019245)
Iteration: [ 48001/ 50000] 	 Loss: 0.000159487 (0.000188146) 	 Physics Loss: 0.000023617 (0.000028470) 	 Data Loss: 0.000111686 (0.000140079) 	 BC Loss: 0.000024185 (0.000019597)
Iteration: [ 49001/ 50000] 	 Loss: 0.000182654 (0.000184530) 	 Physics Loss: 0.000013972 (0.000025502) 	 Data Loss: 0.000147362 (0.000138891) 	 BC Loss: 0.000021320 (0.000020137)

```

## Visualizing the Results {#Visualizing-the-Results}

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
