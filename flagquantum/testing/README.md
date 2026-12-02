# Public serialization compatibility

Runtime owns the watchdog implementation. This namespace retains only the three
released watchdog type exports and their historical watchdog module locator.
The exact-byte general_mps_capacity_16 workload also requires one lazy validation
function binding. See ../../docs/development/migration/developer-distribution-extraction.md
for individual evidence, ownership and removal conditions.

Install repository validation tools with pip install -e tools/validation and
import flagquantum_validation directly for maintained development workflows.
