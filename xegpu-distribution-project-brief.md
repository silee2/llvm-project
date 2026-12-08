# Separating GPU distribution from Xe-specific lowering

**Status:** Design notes and project brief. Proposed IR names and semantics are not upstream commitments.

See the [2027 planning note](xegpu-2027-planning.md) for the roadmap rationale, priorities, and evidence needed to expand scope.

## Goal

Separate two jobs that XeGPU currently does together:

1. **Distribution:** Decide which execution entity owns each logical element, propagate ownership through ordinary operations, and make communication explicit.
2. **Xe-specific lowering:** Choose block I/O, DPAS, shuffles, shared local memory (SLM), and instruction tile sizes that implement that distribution on Intel Xe hardware.

A distribution pass should be able to start from `memref` + `vector` IR with **no XeGPU operations**. XeGPU should be one consumer of the resulting distribution, not a prerequisite for expressing it. The memref attribute may initially live in XeGPU; extracting a reusable interface or dialect is a separate step.

## Frontend handoff: where does ownership come from?

Two entry paths matter today. A frontend lowering directly to XeGPU can attach XeGPU layouts to the ops or descriptors it creates, but the frontend has to decide how to express and transport that intent. A frontend lowering through ordinary `vector` IR has no standard element-ownership field on vector types or transfers. For example, [`VectorToXeGPU`'s block transfer lowering](mlir/lib/Conversion/VectorToXeGPU/VectorToXeGPU.cpp#L1017) builds a tile descriptor without an ownership layout; later XeGPU propagation can infer one. Tile shape, strides, and execution mapping can inform that inference, but they do not by themselves specify which entity owns each element.

Define a shared handoff rather than requiring every frontend to invent a route to XeGPU anchor attributes:

- **Required ownership:** A frontend that needs an exact partition establishes it on a backing memref view, or at an explicit distribution boundary for vector values without a backing view. Conversions preserve it or diagnose that they cannot honor it.
- **Preferred ownership:** A frontend or schedule may supply a hint for layout selection. Keep this distinct from committed ownership so the compiler can trade it off against other uses and available instructions. The hint syntax is open.
- **No ownership supplied:** This is a supported entry path. Leave ownership unknown and let the selection stage choose it. Do not require the frontend to manufacture a target layout.

Both the direct-to-XeGPU and Vector-first paths should be able to carry the same ownership contract. For the prototype, test that an explicit memref ownership map reaches a generic vector access with no XeGPU ops in the input. A migration test can later check that Vector-to-XeGPU honors that contract instead of replacing it with an unrelated inferred layout.

### Tensor-to-memref bufferization

A [ranked tensor's optional `encoding`](mlir/include/mlir/IR/BuiltinTypes.td#L1236) can carry frontend ownership before bufferization. It is a single attribute slot, so a frontend that already uses an encoding must compose the ownership information with it rather than overwrite it. At bufferization, translate the ownership into the composite memref memory-space attribute, keeping it distinct from the physical memory space.

[`BufferizationOptions::defaultMemorySpaceFn`](mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h#L275) is an existing hook for this translation: it receives a tensor-like type and can return a memory-space attribute. It is a **defaulting hook**, not a callback for every tensor-to-buffer mapping. For example, [`alloc_tensor` with a copy operand](mlir/lib/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.cpp#L76) can inherit the source buffer's memory space instead. Audit existing-buffer and alias paths as well as paths that query the default.

If every relevant tensor has a required layout and all participating buffers are derived from those tensors, there is **no layout-selection gap**. There is still a preservation check: multiple tensor SSA values may bufferize to the same storage. Compare their ownership in common backing coordinates, not by raw attribute equality. A transposed view can change coordinate order without changing who owns any element. If tensors require different owners for the same backing elements, do not silently reuse the buffer under conflicting contracts: avoid the incompatible reuse, introduce an explicit ownership transfer where appropriate, or diagnose it.

**Make-or-break acceptance test: tensor encoding → bufferization → memref view → generic vector access.** Start with an explicitly encoded tensor and run bufferization with the ownership-aware hook. Then run distribution over ordinary `vector.transfer_read` / `vector.transfer_write` through the resulting memref or a derived view. Use no XeGPU operations in this test: it must pass before Xe-specific instruction selection. Check that the access derives or checks the original element owners in backing coordinates, that physical memory space is unchanged by carrying ownership, and that compatible accesses need no implicit redistribution.

Exercise three variants of the same pipeline:

1. **Fresh buffer:** the bufferized memref carries the ownership specified by the tensor encoding.
2. **Compatible reuse or alias:** a reused buffer or transposed memref view preserves the same element owners after applying its coordinate mapping.
3. **Incompatible reuse or lost annotation:** the pipeline must not accept conflicting ownership or treat it as an opportunity to infer a new layout. It must avoid incompatible reuse, represent a supported ownership transfer explicitly, or diagnose the access.

## Ownership contract

**Owner computes.** An ownership map assigns logical elements to execution entities within a scope. Changing coordinates, changing owners, and changing instruction granularity are different operations.

| Operation | Proposed rule |
| --- | --- |
| Load / store | A load delivers each element directly to the owner determined by the backing view. A store requires its data to match the destination ownership. Neither inserts implicit redistribution. |
| Elementwise op | Execute locally when the owner of each output has the corresponding inputs. Otherwise, make the required redistribution explicit. |
| `vector.transpose` | Derive result ownership from input ownership and the permutation: the owner of `x[i, j]` also owns `transpose(x)[j, i]`. Insert an explicit conversion if a consumer needs different owners. |
| `dist.convert_layout` (working name) | Preserve the logical value and its type while changing the source ownership map to a destination map within a specified execution scope. Do not prescribe shuffles, memory, or another implementation. |
| Reduction | A local reduction needs no transfer. A cross-owner reduction combines contributions and is not just a layout conversion; its result owners and replication policy must be defined. |

Keep builtin `vector` types unchanged. Derive ownership from producers and indexing semantics; an analysis can track `Value → Ownership` within a pipeline. If distributed IR must survive serialization, calls, or unrelated passes, define durable contracts at the relevant boundaries rather than making every `layout_result_N` annotation permanent. A vector-only function with no memory-backed inputs needs an explicit ownership seed at its boundary.

The explicit operations are semantic, not instruction boundaries. If a target instruction implements both a transpose and the requested ownership change, lowering may fuse `vector.transpose` + `dist.convert_layout`. The same principle applies to a load followed by an explicit conversion: any fusion must implement their combined semantics.

### Selecting ownership when the user supplies no layout

An unspecified layout is **unknown**, not a default or a commitment to replication. Separate hard ownership requirements (explicit contracts or already committed ownership) from preferences (coalescing, fewer conversions, lower register pressure). Ordinary op semantics constrain how layouts relate; often the only target-specific hard restrictions are the fragment and participation rules of an instruction. A constraint of an optional fast path is hard **if that path is selected**, not a requirement of the original generic vector program.

Today, [`xegpu-propagate-layout`](mlir/lib/Dialect/XeGPU/Transforms/XeGPUPropagateLayout.cpp#L64) combines target-dependent anchor setup, backward requests (one requested layout per value, with the nearest consumer prevailing in the backward scan), forward fill, and conflict resolution. This is a useful baseline, but a local request winning during traversal is not the same as choosing a good plan across all uses. Fan-out can make that distinction visible: two consumers can request different layouts even though the producer can commit to only one.

A first prototype can use a small, deterministic set of candidates rather than a global solver:

1. Collect required layouts, local ownership relationships, and legal candidate instruction/fragment layouts from the target's `uArch` information. Keep alternative implementations available where supported.
2. Choose a compatible plan for each value and account for **all** of its uses. Rank legal plans separately from legality, for example by the cost of the required redistribution and the selected instructions.
3. Commit ownership, then materialize explicit conversions at conflicting uses. Once committed, lower without silently changing ownership. If no plan is supported, diagnose the conflicting requirements.

A useful follow-up test starts with no user layouts and a value with two consumers that prefer different layouts. Check that selection is deterministic, respects any hard requirements, and avoids unnecessary redistribution when a compatible plan exists. This is a separate milestone from proving that propagation works when ownership is already supplied.

### Reduction policy

A reasonable first step is to document and test standard XeGPU lowering semantics for `vector.multi_reduction`, rather than introduce a new reduction op immediately. Specify who participates and who receives each result, including whether results are replicated. One candidate is to project the input ownership onto the surviving dimensions and replicate across contributors that differ only along reduced axes; this is a proposal, not a description of current behavior. Leave instruction selection to lowering subject to ordering and floating-point semantics. Users needing a different result layout can request an explicit conversion where applicable; users needing a different collective algorithm or participation policy can provide an explicit implementation. Add a reusable collective op only if the need recurs.

## Memrefs and tensor descriptors

See the [tensor descriptor IR draft](xegpu-tensor-descriptor-ir-draft.md) for the type, constructor rules, and direct/indirect migration surfaces.

- Put ownership on the memref view via a composite memory-space attribute containing **physical memory space** and **distribution layout**. Keep strided addressing in the ordinary memref layout. Distribution reads ownership; address-space lowering uses the physical space. Different ownership maps need not mean different hardware address spaces.
- Make `!xegpu.tensor_desc` a backing memref type plus a static tile specification. Whether construction starts from a memref SSA value or a raw address and metadata is a constructor detail. Both forms produce the same type for the same view, and can share the backing memref’s runtime representation. Packing a native access payload remains a lowering decision.
- Access offsets are **element coordinates**, not counts of tiles. If ownership is expressed in backing coordinates, a tile inherits its owners at the specified origin. For a same-rank access at origin `o`, tile element `i` inherits the owner of backing element `o + i`. The ownership pattern must not silently restart at the tile origin.
- Offset legality depends on whether the access can preserve the inherited ownership. A fixed result layout may require alignment to the ownership pattern, not necessarily to the tile size. A shifted origin can still be legal if the inherited layout is representable and directly implementable. For a first prototype, it is reasonable to support only provably aligned offsets. Define lower-rank axis mapping, tile shape/distributability, backing bounds, and target instruction restrictions separately.

### Verify all accesses, including through aliases

Every memory access inside a distributed region must be accounted for. This does **not** require converting every load or store to XeGPU: a supported `vector.transfer_read` or `vector.transfer_write` can derive or check ownership from the memref view, access indices, and transfer semantics. Today, a layout on an XeGPU descriptor does not govern an independent access to the same backing memory.

Distinguish two cases before treating a missing annotation as an input to layout selection:

| Case | Required behavior |
| --- | --- |
| No ownership was specified or committed for the accessed region | Treat ownership as unknown. Select a legal layout from the program and target constraints, then commit it consistently across the accesses. |
| The storage is already covered by an ownership contract, but an access reaches it through an unannotated or inconsistently annotated alias | Treat this as a verification problem, not a chance to choose a new layout. Recover the existing ownership through a supported view mapping, or diagnose the access if preservation cannot be established. |

For the initial prototype, support only view operations whose coordinate mapping can be tracked. Do not silently accept accesses through unmodeled aliases or calls that may access the same storage; require an explicit boundary with defined ownership semantics, or reject them as unsupported. This is a conservative prototype rule, not a claim that every unannotated alias is a violation.

## One distribution engine, multiple lowering hooks

Workgroup → subgroup and subgroup → lane can use the same structural algorithm: given a parent tile and a child ownership map, compute child fragments, map fragment coordinates back to the parent, and rewrite owner-local computation. The engine can run once per hierarchy edge without requiring a different implementation for each edge. Keep level-specific materialization where execution actually differs.

**Blocking is separate from distribution.** If an owner’s `32×32` tile exceeds the `16×16` logical tile handled by a selected instruction at that same scope, split it without changing owners. An instruction’s collective tile size and its per-lane register fragment are not interchangeable. Blocking and distribution can share fragment and tiling utilities without becoming one semantic decision.

For cross-owner operations, query capabilities at the participant scope instead of branching on the names of hardware levels. Relevant capabilities include direct exchange, shared scratch accessible to all participants, and synchronization at that scope. More than one can be available. Shared scratch without appropriate synchronization is not a sufficient communication mechanism. Target lowering chooses a legal implementation; distribution only specifies which values need to move or combine. DPAS and specific block accesses can retain target-specific legality and fragment rules.

## Suggested project scope

**Recommended deliverable:** A narrow, tested ownership analysis and distribution prototype for `vector.transfer_read → vector.transpose → vector.transfer_write` over decorated memrefs. Use one execution boundary and initially support static shapes, same-rank tiles, and aligned origins. Do not make the prototype depend on a full tensor descriptor migration or a new production dialect.

| Milestone | Deliverable and acceptance test |
| --- | --- |
| 1. Specify ownership | Define a small, testable ownership map and the supported memref attribute/query API. Document the mapping from backing to tile coordinates. Verify that changing only ownership does not change physical address space. |
| 2. Propagate local ownership | Ingest `memref` + `vector` IR with no XeGPU ops. Derive transpose ownership and verify that a matching destination requires no communication. Reject or explicitly diagnose unsupported offsets/layouts rather than silently changing owners. Add a positive test for a supported alias and a negative test for a generic access through an alias that drops a known ownership contract. |
| 3. Make redistribution explicit | For a mismatching destination, emit or model one explicit conversion before the store. Lower one supported conversion using an existing GPU/XeGPU path. Check that the conversion preserves the logical vector type and data. |
| 4. Demonstrate reuse | Exercise the same fragment engine with a second hierarchy edge or a second set of capabilities. Show that only materialization/communication hooks change. Document the limits rather than attempting to merge the production passes. |

Milestones 1–3 are a standalone internship project; milestone 4 is a stretch goal. The tensor descriptor type migration is also a viable **separate** project, especially if upstreaming a smaller XeGPU-only change is the priority. Other follow-ups are layout selection for genuinely unannotated IR, broader alias and call handling, a default reduction contract, dynamic or unaligned origins, lower-rank tiles, function-boundary ownership, and target-specific fusion.

## Starting points in the tree

- Current XeGPU distribution: [layout propagation](mlir/lib/Dialect/XeGPU/Transforms/XeGPUPropagateLayout.cpp), [workgroup to subgroup](mlir/lib/Dialect/XeGPU/Transforms/XeGPUWgToSgDistribute.cpp), [subgroup to lane](mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp), and [instruction blocking](mlir/lib/Dialect/XeGPU/Transforms/XeGPUBlocking.cpp).
- Current explicit Xe operation and target lowering: [`xegpu.convert_layout`](mlir/include/mlir/Dialect/XeGPU/IR/XeGPUOps.td#L1234) and [XeGPU-to-XeVM conversion](mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp).
- Separate lowering follow-up: [defer address calculation and preserve declared 2D surfaces](xegpu-address-lowering-draft.md). This can be prototyped independently of distribution and the tensor descriptor type migration.
- Upstream precedents: [`shard`](mlir/docs/Dialects/Shard.md) models distribution and collectives over device grids without putting sharding in tensor types; [GPU/Vector distribution patterns](mlir/include/mlir/Dialect/Vector/Transforms/VectorDistribution.h) distribute vector work across lanes. Neither is a drop-in implementation of memref-seeded ownership and explicit intra-GPU layout conversion.
