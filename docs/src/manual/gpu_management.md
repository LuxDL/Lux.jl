# GPU Management

`Lux.jl` supports multiple GPU backends via `MLDataDevices.jl` (see also
[Flux's MLDataDevices reference](@extref Flux :doc:`reference/data/mldatadevices`) and the
[CUDA.jl installation guide](@extref CUDA :doc:`installation/overview`) for native CUDA
setup):

```@example gpu_management
# Load a trigger package such as LuxCUDA, AMDGPU, Metal, or oneAPI
using Lux #, LuxCUDA, AMDGPU, Metal, oneAPI

supported_gpu_backends()
```

!!! tip "GPU Support via Reactant"

    With [Reactant.jl](@extref Reactant :doc:`index`), use [`reactant_device`](@ref) to
    select the Reactant backend automatically (or call `Reactant.set_default_backend("gpu")`;
    see [Reactant.jl configuration](@extref Reactant :doc:`introduction/configuration`)).

!!! danger "AMD GPU Support"

    For AMD GPUs, we **strongly recommend using Reactant** instead of native `AMDGPU.jl`.
    Native `AMDGPU.jl` support is experimental and has known limitations including deadlocks
    in distributed training.

!!! danger "Metal Support"

    Support for Metal GPUs should be considered extremely experimental at this point.

## Automatic Backend Management (Recommended Approach)

Use [`cpu_device`](@ref) and [`gpu_device`](@ref) for backend-agnostic device placement:

* [`cpu_device`](@ref) returns a `CPUDevice`:

  ```@example gpu_management
  cdev = cpu_device()

  x_cpu = randn(Float32, 3, 2)
  ```

* [`gpu_device`](@ref) automatically selects a GPU backend (falling back to `CPUDevice` if
  no working GPU with a loaded trigger package is available). To pin a specific backend via
  `LocalPreferences.toml`, call `Lux.gpu_backend!(<backend_name>)` (warns if the trigger
  package is not loaded):

  ```@example gpu_management
  gdev = gpu_device()

  x_gpu = x_cpu |> gdev
  ```

  ```@example gpu_management
  (x_gpu |> cdev) ≈ x_cpu
  ```

## Manual Backend Management

To bypass automatic selection, instantiate `CPUDevice` and `AbstractGPUDevice` subtypes
directly:

```@example gpu_management
cdev = cpu_device()

x_cpu = randn(Float32, 3, 2)

if MLDataDevices.functional(CUDADevice)
    gdev = CUDADevice()
    x_gpu = x_cpu |> gdev
elseif MLDataDevices.functional(AMDGPUDevice)
    gdev = AMDGPUDevice()
    x_gpu = x_cpu |> gdev
else
    @info "No GPU is available. Using CPU."
    x_gpu = x_cpu
end

(x_gpu |> cdev) ≈ x_cpu
```
