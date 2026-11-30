---
url: /dev/manual/gpu_management.md
---

# GPU Management {#GPU-Management}

`Lux.jl` can handle multiple GPU backends. Currently, the following backends are supported:

```ansi
("CUDA", "AMDGPU", "Metal", "oneAPI", "OpenCL")
```

::: tip GPU Support via Reactant

If you are using Reactant, you can use the [`reactant_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.reactant_device) function to automatically select Reactant backend if available. Additionally to force Reactant to use `gpu`, you can run `Reactant.set_default_backend("gpu")` (this is automatic).

:::

::: danger AMD GPU Support

For AMD GPUs, we **strongly recommend using Reactant** instead of native AMDGPU.jl. Native AMDGPU.jl support is experimental with known limitations including deadlocks in distributed training. Use `reactant_device()` with Reactant for better AMD GPU support.

:::

::: danger Metal Support

Support for Metal GPUs should be considered extremely experimental at this point.

:::

## Automatic Backend Management (Recommended Approach) {#Automatic-Backend-Management-Recommended-Approach}

Automatic Backend Management is done by two simple functions: `cpu_device` and `gpu_device`.

* [`cpu_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.cpu_device): This is a simple function and just returns a `CPUDevice` object.

  ```ansi
  3×2 Matrix{Float32}:
    1.349       0.687216
   -1.06669     0.196703
   -0.00973899  0.261273
  ```

* [`gpu_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.gpu_device): This function performs automatic GPU device selection and returns an object.

  1. If no GPU is available, it returns a `CPUDevice` object.

  2. If a LocalPreferences file is present, then the backend specified in the file is used. To set a backend, use `Lux.gpu_backend!(<backend_name>)`. (a) If the trigger package corresponding to the device is not loaded, then a warning is displayed. (b) If no LocalPreferences file is present, then the first working GPU with loaded trigger package is used.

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

Automatic Device Selection can be circumvented by directly using `CPUDevice` and `AbstractGPUDevice` objects.

```ansi
true
```
