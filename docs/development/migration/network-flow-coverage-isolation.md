# Isolate the measured second full network-flow case

Owner: Integration. Declaration precedes implementation.

Coverage jobs 141814818757 (head 5c0ae4fb4, run 46408397605) and
141814933224 (head e27ed7d37, run 46408397820) pass but take 673 and
625 whole-job seconds. Both include the complete original/native network
traffic state comparison parameterized as 1-network_traffic_optimization.
Its actual call takes 449.92 and 454.61 seconds respectively, while the
duration hints contain only the separate parameter-0 node. The missing
measurement causes the planner to batch this heavy case with ordinary tests.

Add the actual measured parameter-1 duration and its source identity to the
existing scheduling hint record. The existing planner will isolate this whole
node and retain its existing heavy-workload resource routing. Do not change
the case, parameter, marker, scientific input, tolerance, source reference,
coverage threshold or timeout. Verify original/new selection unions and sole
ownership using the actual downloaded full coverage plan; remote execution
and a whole-job time below 600 seconds remain required. Historical duration
misses remain recorded even after new routing passes.

Local verification: replaying all 38758 unique original nodes from the
digest-verified remote plan produces 256 nonempty shards with the identical
complete node union. The target node is alone on shard 29 with the existing
exclusive A800 route. All 31 coverage-planner tests and diff checks pass.
Remote elapsed-job acceptance remains outstanding.
