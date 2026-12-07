---
url: /previews/PR1848/manual/gpu_management.md
---

# GPU Management {#GPU-Management}

`Lux.jl` supports multiple GPU backends via `MLDataDevices.jl` (see also [Flux's MLDataDevices reference](https://fluxml.ai/Flux.jl/stable/reference/data/mldatadevices/) and the [CUDA.jl installation guide](https://cuda.juliagpu.org/stable/installation/overview/) for native CUDA setup):

```ansi
("CUDA", "AMDGPU", "Metal", "oneAPI", "OpenCL")
```

::: tip GPU Support via Reactant

With [Reactant.jl](https://enzymead.github.io/Reactant.jl/stable/index), use [`reactant_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.reactant_device) to select the Reactant backend automatically (or call `Reactant.set_default_backend("gpu")`; see [Reactant.jl configuration](https://enzymead.github.io/Reactant.jl/stable/introduction/configuration)).

:::

::: danger AMD GPU Support

For AMD GPUs, we **strongly recommend using Reactant** instead of native `AMDGPU.jl`. Native `AMDGPU.jl` support is experimental and has known limitations including deadlocks in distributed training.

:::

::: danger Metal Support

Support for Metal GPUs should be considered extremely experimental at this point.

:::

## Automatic Backend Management (Recommended Approach) {#Automatic-Backend-Management-Recommended-Approach}

Use [`cpu_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.cpu_device) and [`gpu_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.gpu_device) for backend-agnostic device placement:

* [`cpu_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.cpu_device) returns a `CPUDevice`:

  ```ansi
  3×2 Matrix{Float32}:
    1.349       0.687216
   -1.06669     0.196703
   -0.00973899  0.261273
  ```

* [`gpu_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.gpu_device) automatically selects a GPU backend (falling back to `CPUDevice` if no working GPU with a loaded trigger package is available). To pin a specific backend via `LocalPreferences.toml`, call `Lux.gpu_backend!(<backend_name>)` (warns if the trigger package is not loaded):

  ```ansi
  3×2 Matrix{Float32}:
    1.349       0.687216
   -1.06669     0.196703
   -0.00973899  0.261273
  ```

  ```ansi
  true
  ```

## Manual Backend Management {#Manual-Backend-Management}

To bypass automatic selection, instantiate `CPUDevice` and `AbstractGPUDevice` subtypes directly:

```ansi
true
```
