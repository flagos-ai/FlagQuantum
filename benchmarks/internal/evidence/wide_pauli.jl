# Run with one thread and PauliPropagation.jl v0.10.0, commit 16ef1405.
using PauliPropagation
using Statistics

function run_case(n, active, mixed, cutoff)
    sites = [1 + div(i * (n - 1), active - 1) for i in 0:active-1]
    circuit = Gate[CliffordGate(:H, q) for q in sites]
    params = Float64[]
    for (i, q) in enumerate(sites)
        push!(circuit, PauliRotation(:Z, q))
        push!(params, 0.12 + 0.023 * mod(i-1, 5))
    end
    if mixed
        for (a, b) in zip(sites, sites[2:end])
            push!(circuit, CliffordGate(:CNOT, [a,b]), PauliRotation(:Y, a))
            push!(params, -0.13)
        end
    end
    observable = VectorPauliSum(PauliString(n, fill(:X, active), sites, 1.0))
    function execute()
        out = PauliPropagation.Performance.propagate(
            circuit, observable, params; min_abs_coeff=cutoff, thread=false)
        return (length(out), overlapwithzero(out; thread=false))
    end
    terms, value = execute()
    execute()
    samples = [1e3 * (@elapsed execute()) for _ in 1:9]
    println(join((n, active, Int(mixed), cutoff, terms, value, median(samples)), ","))
    flush(stdout)
end

println("width,active,mixed,cutoff,terms,expectation,median_ms")
for width in (32, 128, 1024)
    for (active, mixed, cutoff) in ((8, false, 0.0), (12, false, 0.0),
                                     (8, true, 0.0), (12, true, 1e-4))
        run_case(width, active, mixed, cutoff)
    end
end
for (width, active) in ((32, 18), (128, 18), (1024, 16))
    run_case(width, active, false, 0.0)
end
