module Experimental

using ADTypes: ADTypes
using Adapt: Adapt
using ChainRulesCore: ChainRulesCore
using EnzymeCore: EnzymeCore
using SciMLPublic: @public
using ConcreteStructs: @concrete
using Functors: Functors, KeyPath, fmap_with_path, fmapstructure_with_path, functor
using LuxLib: fused_dense_bias_activation, fused_conv_bias_activation
using Markdown: @doc_str
using MLDataDevices: MLDataDevices
using NNlib: NNlib, DenseConvDims
using Optimisers: Optimisers
using Random: AbstractRNG, Random
using ReactantCore: @trace
using Setfield: Setfield
using Static: StaticSymbol, StaticBool, True, False, known, static, dynamic
using WeightInitializers: kaiming_uniform

using ..Lux:
    Lux,
    Optional,
    CompactLuxLayer,
    Dense,
    Conv,
    has_bias,
    safe_getproperty,
    make_abstract_matrix,
    matrix_to_array,
    construct_crosscor_convdims,
    init_linear_bias,
    init_conv_weight,
    init_conv_bias,
    IntegerType
using ..Utils: Utils, BoolType, SymbolType
using LuxCore:
    LuxCore, AbstractLuxLayer, AbstractLuxWrapperLayer, AbstractLuxContainerLayer, apply

const CRC = ChainRulesCore

include("map.jl")
include("freeze.jl")
include("share_parameters.jl")
include("debug.jl")
include("quantization.jl")

@public layer_map
@public FrozenLayer, freeze, unfreeze
@public share_parameters
@public DebugLayer
@public @debug_mode
@public QuantizationConfig,
    StaticQuantParams,
    compute_quant_params,
    quantize_array,
    dequantize_array,
    QuantizedDense,
    QuantizedConv,
    quantize_model,
    FakeQuantize,
    QATLayer,
    prepare_qat,
    convert_from_qat

end
