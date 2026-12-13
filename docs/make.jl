using Documenter,
    DocumenterVitepress, DocumenterCitations, DocumenterCodeBlocks, DocumenterInterLinks
using Lux, LuxCore, LuxLib, WeightInitializers
using LuxTestUtils, MLDataDevices

using Optimisers # for some docstrings

include("codeblocks_vitepress.jl")

const DRAFT_MODE = parse(Bool, get(ENV, "LUX_DOCS_DRAFT_BUILD", "false"))
if DRAFT_MODE
    @info "Building docs in DRAFT mode. This is intended for testing only."
    # In draft mode. This is only done locally, so we trigger the tutorial as well.
    withenv("LUX_DOCUMENTATION_NTASKS" => 12) do
        include("tutorials.jl")
    end
end

links = InterLinks(
    "Julia" => "https://docs.julialang.org/en/v1/",
    "Flux" => "https://fluxml.ai/Flux.jl/stable/",
    "NNlib" => "https://fluxml.ai/NNlib.jl/stable/",
    "Optimisers" => "https://fluxml.ai/Optimisers.jl/stable/",
    "Zygote" => "https://fluxml.ai/Zygote.jl/stable/",
    "MLUtils" => "https://juliaml.github.io/MLUtils.jl/stable/",
    "Functors" => "https://fluxml.ai/Functors.jl/stable/",
    "Reactant" => "https://enzymead.github.io/Reactant.jl/stable/",
    "Enzyme" => (
        "https://enzyme.mit.edu/julia/stable/",
        "https://enzyme.mit.edu/julia/stable/objects.inv",
        "https://enzymead.github.io/Enzyme.jl/stable/objects.inv",
    ),
    "ForwardDiff" => "https://juliadiff.org/ForwardDiff.jl/stable/",
    "ChainRulesCore" => "https://juliadiff.org/ChainRulesCore.jl/stable/",
    "ADTypes" => "https://sciml.github.io/ADTypes.jl/stable/",
    "Boltz" => "https://luxdl.github.io/Boltz.jl/stable/",
    "DiffEqFlux" => "https://docs.sciml.ai/DiffEqFlux/stable/",
    "NeuralPDE" => "https://docs.sciml.ai/NeuralPDE/stable/",
    "SciMLSensitivity" => "https://docs.sciml.ai/SciMLSensitivity/stable/",
    "Optimization" => "https://docs.sciml.ai/Optimization/stable/",
    "DeepEquilibriumNetworks" => "https://docs.sciml.ai/DeepEquilibriumNetworks/stable/",
    "CUDA" => "https://cuda.juliagpu.org/stable/",
    "ComponentArrays" => "https://sciml.github.io/ComponentArrays.jl/stable/",
    "DispatchDoctor" => "https://astroautomata.com/DispatchDoctor.jl/dev/",
    "LossFunctions" => "https://juliaml.github.io/LossFunctions.jl/stable/",
    "SimpleChains" => "https://pumasai.github.io/SimpleChains.jl/stable/",
    "MPI" => "https://juliaparallel.org/MPI.jl/stable/",
    "JET" => "https://aviatesk.github.io/JET.jl/stable/",
    "KernelAbstractions" => "https://juliagpu.github.io/KernelAbstractions.jl/stable/",
    "Turing" => "https://turinglang.org/Turing.jl/stable/",
    "Documenter" => "https://documenter.juliadocs.org/stable/",
    "DocumenterVitepress" => "https://luxdl.github.io/DocumenterVitepress.jl/stable/",
)

warnonly = [:linkcheck]
if DRAFT_MODE
    push!(warnonly, :cross_references)
end

makedocs(;
    sitename="Lux.jl Docs",
    authors="Avik Pal et al.",
    clean=DRAFT_MODE,
    doctest=false,  # We test it in the CI, no need to run it here
    modules=[Lux, LuxCore, LuxLib, WeightInitializers, LuxTestUtils, MLDataDevices],
    warnonly,
    linkcheck_ignore=[],
    repo="https://github.com/LuxDL/Lux.jl/blob/{commit}{path}#{line}",
    format=DocumenterVitepress.MarkdownVitepress(;
        repo="github.com/LuxDL/Lux.jl",
        devbranch="main",
        devurl="dev",
        deploy_url="https://lux.csail.mit.edu",
    ),
    plugins=[
        CitationBibliography(joinpath(@__DIR__, "references.bib")), CodeBlocks(), links
    ],
    draft=DRAFT_MODE,
)

DocumenterVitepress.deploydocs(;
    repo="github.com/LuxDL/Lux.jl.git", push_preview=true, target="build", devbranch="main"
)
