# SM90 three-WG split-output implementation

Engine 20540 owns the existing 64 x 64 tile domain: exact D64 paged KV,
native D128/D256/D512, the bounded head envelopes and exact page-64 MLA
decode (576 Q/K columns, 512 V/O columns). The body keeps
its existing QK/softmax/PV pipeline and cross-WG probability/row-factor handoff.

The immutable parameter ABI, layout helpers, prepared binder and launch
services remain shared. `host.py` fixes the body before lowering; candidate
ranking stays centralized. THD keeps NATURAL when the scheduler is omitted.
No runtime Stats-stride note is added.

The standalone entry remains in use and is retained. The MLA contraction uses a ninth Q/K slab and two probability slots. A bias
plan binds through `prepared_host.host_bias`: each WG1 warp stages its 16 bias rows
in shared memory with `cp.async` before QK, the softmax forms `scale * Q.K + bias`
before masking, and each exponent subtracts the row anchor before the base-2
conversion (SDPA Rule S17).
