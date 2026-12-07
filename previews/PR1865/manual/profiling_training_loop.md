---
url: /previews/PR1865/manual/profiling_training_loop.md
---

# Profiling Lux Training Loops {#profiling-training-loop-reactant}

::: warning Only for Reactant

This tutorial is applicable iff you are using [`Reactant.jl`](https://enzymead.github.io/Reactant.jl/stable/index) ([`AutoEnzyme`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoEnzyme) with `ReactantDevice`) for training.

:::

To profile the training loop, wrap the training loop with [`Reactant.with_profiler`](https://enzymead.github.io/Reactant.jl/stable/api/api#Reactant.Profiler.with_profiler) and pass the path to the directory where the traces should be saved. Note that this will have some overhead and hence should be used only for debugging purposes.

A simple example is shown below:

```ansi
E1207 16:04:17.434144    9200 profiler_controller.cc:86] UNIMPLEMENTED: `collect_data` is not implemented by this profiler
=== Source Location Trace: ===
external/xla/xla/backends/profiler/plugin/plugin_tracer.cc:102
```

Once the run is completed, you can use [`xprof`](https://github.com/openxla/xprof) to analyze the traces. An example of the output is shown below:
