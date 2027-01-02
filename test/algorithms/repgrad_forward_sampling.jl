struct RepGradSamplingTestDensity
    n_dims::Int
end

function LogDensityProblems.capabilities(::Type{RepGradSamplingTestDensity})
    return LogDensityProblems.LogDensityOrder{0}()
end
LogDensityProblems.dimension(prob::RepGradSamplingTestDensity) = prob.n_dims
function LogDensityProblems.logdensity(::RepGradSamplingTestDensity, x)
    all(iszero, x) && throw(DomainError(x, "the center is singular"))
    return -sum(abs2, x) / 2
end

@testset "RepGradELBO reuses draws across forward passes" begin
    ad = AD_str == "Mooncake" ? AutoMooncakeForward() : AutoForwardDiff(; chunksize=1)
    q = MeanFieldGaussian([0.0], Diagonal([0.6]))
    prob = RepGradSamplingTestDensity(1)
    alg = KLMinRepGradProxDescent(ad; n_samples=10)
    rng, reference_rng = Xoshiro(468), Xoshiro(468)
    previous_q = Ref(q)

    function check_step(; gradient, state, kwargs...)
        u = rand(reference_rng, Normal(), 1, 10)
        old_q = previous_q[]
        z = old_q.location .+ diag(old_q.scale) .* u
        expected_gradient = [mean(z), mean(z .* u)]
        expected_elbo = entropy(old_q) - mean(abs2, z) / 2

        @test gradient ≈ expected_gradient atol = 1e-12 rtol = 0
        @test rand(copy(rng), UInt64) == rand(copy(reference_rng), UInt64)
        previous_q[] = state.q
        return (; expected_elbo)
    end

    _, info, _ = optimize(rng, alg, 2, prob, q; callback=check_step, show_progress=false)
    @test length(info) == 2
    for step in info
        @test step.elbo ≈ step.expected_elbo atol = 1e-12 rtol = 0
    end
    @test rand(rng, UInt64) == rand(reference_rng, UInt64)
end

struct RepGradShiftedSampling <: AdvancedVI.AbstractEntropyEstimator end

# A user's sampling path, customized through `reparam_with_entropy`.
function AdvancedVI.reparam_with_entropy(
    rng::Random.AbstractRNG, q, q_stop, n_samples::Int, ::RepGradShiftedSampling
)
    return rand(rng, q, n_samples) .+ 1, entropy(q)
end

@testset "RepGradELBO forward passes share $(name)" for (name, make_rng, q, ent, shift) in (
    (
        "low-rank draws",
        () -> Xoshiro(468),
        LowRankGaussian(zeros(2), fill(0.6, 2), fill(0.1, 2, 1)),
        ClosedFormEntropy(),
        0,
    ),
    (
        "non-Gaussian draws",
        () -> StableRNG(468),
        MvLocationScale(zeros(2), Diagonal(fill(0.6, 2)), Laplace(0.0, 1.0)),
        ClosedFormEntropy(),
        0,
    ),
    (
        "a custom reparameterization",
        () -> (Random.seed!(468); Random.default_rng()),
        MeanFieldGaussian(zeros(2), Diagonal(fill(0.6, 2))),
        RepGradShiftedSampling(),
        1,
    ),
)
    ad = AD_str == "Mooncake" ? AutoMooncakeForward() : AutoForwardDiff(; chunksize=1)
    prob = RepGradSamplingTestDensity(2)
    obj = RepGradELBO(10; entropy=ent)
    params, re = Optimisers.destructure(q)
    rng = make_rng()
    reference_rng = copy(rng)
    state = AdvancedVI.init(rng, obj, ad, q, prob, params, re)
    out = DiffResults.DiffResult(0.0, similar(params))

    for _ in 1:2
        AdvancedVI.estimate_gradient!(rng, obj, ad, out, state, params, re)
        z = rand(reference_rng, q, 10) .+ shift

        # The location gradient of the negative ELBO is the sample mean.
        @test DiffResults.gradient(out)[1:2] ≈ vec(mean(z; dims=2)) atol = 1e-12 rtol = 0
        @test DiffResults.value(out) ≈ sum(abs2, z) / 20 - entropy(q) atol = 1e-12 rtol = 0
        @test rand(copy(rng), UInt64) == rand(copy(reference_rng), UInt64)
    end
end

# RNGs that provide no `copy!`: one rewinds through `copyto!`, the other cannot be copied.
struct RepGradCopytoRNG <: Random.AbstractRNG
    rng::Xoshiro
end
struct RepGradUncopyableRNG <: Random.AbstractRNG
    rng::Xoshiro
end

for T in (RepGradCopytoRNG, RepGradUncopyableRNG)
    @eval begin
        Random.rng_native_52(::$T) = UInt64
        Random.rand(rng::$T, ::Random.SamplerType{UInt64}) = rand(rng.rng, UInt64)
    end
end
Base.copy(rng::RepGradCopytoRNG) = RepGradCopytoRNG(copy(rng.rng))
function Base.copyto!(dst::RepGradCopytoRNG, src::RepGradCopytoRNG)
    copy!(dst.rng, src.rng)
    return dst
end

@testset "RepGradELBO forward mode with $(T)" for (T, ad) in (
    (
        RepGradCopytoRNG,
        AD_str == "Mooncake" ? AutoMooncakeForward() : AutoForwardDiff(; chunksize=1),
    ),
    # Without rewinding, the gradient is only consistent for a single forward pass, and
    # preparation consumes draws, so the reference stream starts after `init`.
    (RepGradUncopyableRNG, AutoForwardDiff(; chunksize=4)),
)
    q = MeanFieldGaussian(zeros(2), Diagonal(fill(0.6, 2)))
    prob = RepGradSamplingTestDensity(2)
    obj = RepGradELBO(10)
    params, re = Optimisers.destructure(q)
    rng = T(Xoshiro(468))
    reference_rng = T(Xoshiro(468))
    state = AdvancedVI.init(rng, obj, ad, q, prob, params, re)
    T == RepGradUncopyableRNG && (reference_rng = T(copy(rng.rng)))
    out = DiffResults.DiffResult(0.0, similar(params))

    for _ in 1:2
        AdvancedVI.estimate_gradient!(rng, obj, ad, out, state, params, re)
        z = rand(reference_rng, q, 10)
        @test DiffResults.gradient(out)[1:2] ≈ vec(mean(z; dims=2)) atol = 1e-12 rtol = 0
        @test DiffResults.value(out) ≈ sum(abs2, z) / 20 - entropy(q) atol = 1e-12 rtol = 0
    end
end
