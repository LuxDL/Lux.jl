---
url: /previews/PR1845/manual/visualize_lux_models.md
---

# Visualizing Lux Models using Model Explorer {#Visualizing-Lux-Models-using-Model-Explorer}

We can use [model explorer](https://ai.google.dev/edge/model-explorer) to visualize both Lux models and the corresponding gradient expressions. To do this we just need to compile our model [using Reactant](/manual/compiling_lux_models#reactant-compilation) and save the resulting `mlir` file.

Following instructions from [exporting lux models to stablehlo](/manual/exporting_to_jax#exporting_to_stablehlo) we can save the `mlir` file.

![model-explorer-screenshot](../public/model_explorer_graph_forward_pass.png)

We can also visualize the gradients of the model using the same method.

This is going to be hard to read, but you get the idea.

![model-explorer-screenshot](../public/model_explorer_graph_backward_pass.png)
