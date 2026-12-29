using Aqua, ChainRulesCore, ForwardDiff, Test, ExplicitImports
using Lux, LuxCore, LuxLib, MLDataDevices
using ComponentArrays, ReverseDiff, Tracker, Zygote, Enzyme, Reactant

@testset "Public API documentation" begin
    @test haskey(Base.Docs.meta(Lux), Base.Docs.Binding(Lux, :SamePad))
end

@testset "Aqua: Quality Assurance" begin
    Aqua.test_all(
        Lux; ambiguities=false, piracies=false, unbound_args=false, persistent_tasks=false
    )
    Aqua.test_ambiguities(
        Lux;
        exclude=[
            ForwardDiff.jacobian,
            ForwardDiff.gradient,
            ForwardDiff.extract_gradient_chunk!,
            Lux.AutoDiffInternalImpl.batched_jacobian,
            Lux.AutoDiffInternalImpl.jacobian_vector_product,
            Lux.AutoDiffInternalImpl.jacobian_vector_product_impl,
            Lux.AutoDiffInternalImpl.vector_jacobian_product,
            Lux.AutoDiffInternalImpl.vector_jacobian_product_impl,
        ],
    )
    treat_as_own = [
        Lux.outputsize,
        ForwardDiff.extract_gradient_chunk!,
        ForwardDiff.extract_gradient!,
        ForwardDiff.seed!,
    ]
    if isdefined(ForwardDiff, :_seed_zero_partials!)
        push!(treat_as_own, ForwardDiff._seed_zero_partials!)
    end
    Aqua.test_piracies(Lux; treat_as_own)
    Aqua.test_unbound_args(Lux; broken=true)
end

@testset "Explicit Imports: Quality Assurance" begin
    # Skip our own packages
    @test check_no_implicit_imports(
        Lux; skip=(Base, Core, LuxCore, MLDataDevices, LuxLib, WeightInitializers)
    ) === nothing
    @test check_no_stale_explicit_imports(
        Lux; ignore=(:setup, :testmode, :trainmode, :update_state)
    ) === nothing
    @test check_no_self_qualified_accesses(Lux) === nothing
    @test check_all_explicit_imports_via_owners(Lux) === nothing
    @test check_all_qualified_accesses_via_owners(
        Lux; ignore=(:static_size, :_pullback, :AContext, :PtrArray, :Reactant_jll)
    ) === nothing
    @test_broken check_all_explicit_imports_are_public(Lux) === nothing  # mostly upstream problems
    @test_broken check_all_qualified_accesses_are_public(Lux) === nothing  # mostly upstream problems
end
