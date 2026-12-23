# Separating compute distribution from Intel GPU feature exposure

> [!NOTE]
> **Parent issue:** #2166
> **Status:** Design notes and project brief. Proposed IR names and semantics are not upstream commitments. See the parent umbrella issue (#2166) for the roadmap rationale, priorities, and evidence needed to expand scope.

## Goal

Separate two jobs that XeGPU currently does together:

1. **Compute distribution and lowering:** Decide which execution entity owns each logical element, propagate ownership through ordinary operations, lower computation into owner-local fragments, and make required communication explicit.
2. **Intel GPU feature exposure:** Give frontends and lowering passes explicit operations for Intel GPU features such as native block I/O and DPAS. Intel GPU lowering can select these operations and implement communication using facilities such as shuffles or shared local memory (SLM).

A distribution pass should be able to start from `memref` + `vector` IR with **no XeGPU operations**. Target capabilities and costs can inform distribution without requiring target-specific operations in that IR. Intel GPU lowering should be one consumer of the resulting distribution; direct-to-XeGPU frontends can still request hardware features explicitly. The memref attribute may initially live in XeGPU; extracting a reusable interface or dialect is a separate step.

## Frontend handoff: where does ownership come from?

Two entry paths matter today. A frontend lowering directly to XeGPU can attach XeGPU layouts to the ops or descriptors it creates, but the frontend has to decide how to express and transport that intent. A frontend lowering through ordinary `vector` IR has no standard element-ownership field on vector types or transfers. For example, [`VectorToXeGPU`'s block transfer lowering](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/VectorToXeGPU/VectorToXeGPU.cpp#L1017) builds a tile descriptor without an ownership layout; later XeGPU propagation can infer one. Tile shape, strides, and execution mapping can inform that inference, but they do not by themselves specify which entity owns each element.

Define a shared handoff rather than requiring every frontend to invent a route to XeGPU anchor attributes:

- **Required ownership:** A frontend that needs an exact partition establishes it on a backing memref view, or at an explicit distribution boundary for vector values without a backing view. Conversions preserve it or diagnose that they cannot honor it.
- **Preferred ownership:** A frontend or schedule may supply a hint for layout selection. Keep this distinct from committed ownership so the compiler can trade it off against other uses and available instructions. The hint syntax is open.
- **No ownership supplied:** This is a supported entry path. Leave ownership unknown and let the selection stage choose it. Do not require the frontend to manufacture a target layout.

Both the direct-to-XeGPU and Vector-first paths should be able to carry the same ownership contract. For the prototype, test that an explicit memref ownership map reaches a generic vector access with no XeGPU ops in the input. A migration test can later check that Vector-to-XeGPU honors that contract instead of replacing it with an unrelated inferred layout.

### Tensor-to-memref bufferization

A [ranked tensor's optional `encoding`](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/include/mlir/IR/BuiltinTypes.td#L1236) can carry frontend ownership before bufferization. It is a single attribute slot, so a frontend that already uses an encoding must compose the ownership information with it rather than overwrite it. At bufferization, translate the ownership into the composite memref memory-space attribute, keeping it distinct from the physical memory space.

[`BufferizationOptions::defaultMemorySpaceFn`](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h#L275) is an existing hook for this translation: it receives a tensor-like type and can return a memory-space attribute. It is a **defaulting hook**, not a callback for every tensor-to-buffer mapping. For example, [`alloc_tensor` with a copy operand](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.cpp#L76) can inherit the source buffer's memory space instead. Audit existing-buffer and alias paths as well as paths that query the default.

If every relevant tensor has a required layout and all participating buffers are derived from those tensors, their **backing ownership does not need to be inferred**. Vector values and lower-level intermediates can still need layout selection. Multiple tensor SSA values may bufferize to the same storage, so compare their required ownership in common backing coordinates, not by raw attribute equality. A view can change coordinate order or origin without changing who owns any element. If tensors require different owners for the same backing elements at the same scope, avoid incompatible reuse or diagnose it. Changing a committed backing ownership contract is outside the first prototype.

**Make-or-break acceptance test: tensor encoding → bufferization → memref view → generic vector access.** Start with an explicitly encoded tensor and run bufferization with the ownership-aware hook. Then run distribution over ordinary `vector.transfer_read` / `vector.transfer_write` through the resulting memref or a derived view. Use no XeGPU operations in this test: it must pass before Xe-specific instruction selection. Check that the access derives or checks the original element owners in backing coordinates, that physical memory space is unchanged by carrying ownership, and that compatible accesses need no implicit redistribution.

Exercise three variants of the same pipeline:

1. **Fresh buffer:** the bufferized memref carries the ownership specified by the tensor encoding.
2. **Compatible reuse or subview:** a reused buffer or supported `memref.subview` preserves the same element owners after applying its coordinate mapping.
3. **Incompatible reuse or lost annotation:** the pipeline must not accept conflicting ownership or treat it as an opportunity to infer a new layout. It must avoid incompatible reuse, recover the original contract when the mapping is known, or diagnose the access.

## Ownership contract

**Owner computes.** An ownership map assigns logical elements to execution entities within a scope. Changing coordinates, changing owners, and changing instruction granularity are different operations.

| Operation | Proposed rule |
| --- | --- |
| Load / store | A load delivers each element directly to the owner determined by the backing view. A store requires its data to match the destination ownership. Neither inserts implicit redistribution. |
| Elementwise op | Execute locally when the owner of each output has the corresponding inputs. Otherwise, make the required redistribution explicit. |
| `vector.transpose` | Derive result ownership from input ownership and the permutation: the owner of `x[i, j]` also owns `transpose(x)[j, i]`. Insert an explicit conversion if a consumer needs different owners. |
| `dist.convert_layout` (working name) | Preserve the logical vector value and its type while changing its ownership map within a specified execution scope. A loaded vector is an SSA value, not an alias of the backing memref: converting its layout does not change the memory's ownership contract. Do not prescribe shuffles, memory, or another implementation. |
| Reduction | A local reduction needs no transfer. A cross-owner reduction combines contributions and is not just a layout conversion; its result owners and replication policy must be defined. |

Keep builtin `vector` types unchanged. An analysis can track `Value → Ownership` within a pipeline. If a commitment must survive serialization, calls, or unrelated passes, represent it explicitly at the relevant boundary rather than making every `layout_result_N` annotation permanent. When no source or consumer constrains a value, its layout remains unknown until selection.

The explicit operations are semantic, not instruction boundaries. If a target instruction implements both a transpose and the requested ownership change, lowering may fuse `vector.transpose` + `dist.convert_layout`. The same principle applies to a load followed by an explicit conversion: any fusion must implement their combined semantics.

### Where layout decisions come from

1. **Memory-backed values.** Kernel inputs representing arrays commonly arrive as memrefs. The distribution component of the memory-space attribute seeds ownership at a supported load or transfer; a store constrains its input from the destination view. Many ordinary ops carry that ownership forward, possibly through a coordinate mapping. A transpose changes the coordinates used to describe ownership without necessarily moving data between owners.
2. **Ops that change ownership.** Define an observable default for ops such as reductions: which participants contribute, which receive results, and whether results are replicated. An explicit layout conversion can change who receives the *completed* result, but cannot specify intermediate layouts or change who participated in the original operation. At a given scope, users who need a different decomposition can express the steps and ownership changes explicitly. Multi-level lowering also needs a way to express decisions deferred to a lower scope.
3. **Cooperative ops with layout requirements.** Some ops constrain the layouts of particular operands and results. A committed hardware operation can impose hard constraints; for a generic op, the requirements of a candidate cooperative implementation apply only if that implementation is chosen. Feed these constraints into propagation in both directions. Do not silently overwrite a conflicting producer contract.
4. **Constants and other source ops.** An unannotated vector constant has no input layout to inherit, so consumer constraints can flow backward and guide how to materialize it. Also allow a producer-side seed that says whether the logical value is replicated across participants or distributed by an explicit map at a given scope. Such a seed drives forward propagation. A splat is a property of the literal, not proof of replication; neither replication nor distribution dictates whether the constant uses shared storage. Leave the IR syntax open (a layout annotation or an explicit source contract are candidates). A constant with required distributed ownership is a source with that ownership from the start, not necessarily a replicated constant followed by communication.

### Layouts of intermediates introduced during lowering

A workgroup-level plan can commit which subgroup owns an external result without specifying how lanes inside that subgroup own private intermediates that do not exist yet. For example, a reduction can produce partial-result vectors only when decomposed at a lower scope. A conversion on the final result cannot tell those partial vectors how to distribute their elements.

As a design proposal, give each hierarchy edge an explicit input/output ownership contract where ownership is already committed. When a lowering hook introduces new values, expose their layout relationships and any implementation constraints to the same propagation engine at that scope, then resolve those intermediate layouts before lowering further. The lower-level decision may refine the parent layout, but it must preserve the parent contract. If a decomposition is legal only for certain boundary layouts, surface that requirement before selecting it; if it cannot honor an already committed contract, reject the candidate rather than silently changing the contract. This leaves intermediate layouts inferable by default, while allowing an explicit scoped requirement where a caller needs to control a finer level. How to represent that requirement across lowering boundaries remains open.

A follow-up test can hold a reduction's subgroup-level result layout fixed, lower it through two legal decompositions, and verify their lane-level partial-result layouts independently. A decomposition that violates the subgroup contract must not be selected.

### Selecting ownership when the user supplies no layout

An unspecified layout is **unknown**, not a default or a commitment to replication. Separate hard ownership requirements (explicit contracts or already committed ownership) from preferences (coalescing, fewer conversions, lower register pressure). Ordinary op semantics constrain how layouts relate; often the only target-specific hard restrictions are the fragment and participation rules of an instruction. A constraint of an optional fast path is hard **if that path is selected**, not a requirement of the original generic vector program.

Today, [`xegpu-propagate-layout`](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Dialect/XeGPU/Transforms/XeGPUPropagateLayout.cpp#L64) combines target-dependent anchor setup, backward requests (one requested layout per value, with the nearest consumer prevailing in the backward scan), forward fill, and conflict resolution. This is a useful baseline, but a local request winning during traversal is not the same as choosing a good plan across all uses. Fan-out can make that distinction visible: two consumers can request different layouts even though the producer can commit to only one.

Keep the **propagation algorithm target-independent**. Operation rules supply semantic layout relationships, such as how a transpose permutes ownership. A separate target hook can supply default layout constraints for an op at the current execution scope: required constraints for operations already committed to hardware-specific semantics, and preferred layouts or candidate-specific constraints for generic ops. A default for a generic op must not override explicit ownership or rule out a legal fallback. The shared engine propagates these inputs, checks compatibility across uses, and reports conflicts without consulting chip or microarchitecture identifiers. This hook supplies constraints; it does not rewrite ops or choose how to lower communication.

A first prototype can use a small, deterministic set of candidates rather than a global solver:

1. Collect explicit ownership requirements and local layout relationships from the IR and operation rules. Query the target hook for default constraints and candidate instruction/fragment layouts. Keep alternative implementations available where supported.
2. Choose a compatible plan for each value and account for **all** of its uses. Rank legal plans separately from legality, for example by the cost of the required redistribution and the selected instructions.
3. Commit ownership, then materialize explicit conversions at conflicting uses. Once committed, lower without silently changing ownership. If no plan is supported, diagnose the conflicting requirements.

A useful follow-up test starts with no user layouts and a value with two consumers that prefer different layouts. Check that selection is deterministic, respects any hard requirements, and avoids unnecessary redistribution when a compatible plan exists. Run the same IR with two sets of target defaults to check that they can change the selected layout without changing the propagation rules or overriding explicit ownership in an annotated variant. This is a separate milestone from proving that propagation works when ownership is already supplied.

### Reduction policy

A reasonable first step is to document and test standard XeGPU lowering semantics for `vector.multi_reduction`, rather than introduce a new reduction op immediately. Specify who participates and who receives each result, including whether results are replicated. One candidate is to project the input ownership onto the surviving dimensions and replicate across contributors that differ only along reduced axes; this is a proposal, not a description of current behavior. Leave instruction selection to lowering subject to ordering and floating-point semantics. Users needing a different result layout can request an explicit conversion where applicable; users needing a different collective algorithm or participation policy can provide an explicit implementation. Add a reusable collective op only if the need recurs.

## Memrefs and tensor descriptors

See **XeGPU tensor descriptors as typed tile views** (#2170) for the type, constructor rules, and direct/indirect migration surfaces.

- Put ownership on the memref view via a composite memory-space attribute containing **physical memory space** and **distribution layout**. Keep strided addressing in the ordinary memref layout. Distribution reads ownership; address-space lowering uses the physical space. Different ownership maps need not mean different hardware address spaces.
- Make `!xegpu.tensor_desc` a backing memref type plus a static per-block tile shape and any retained access encoding. Whether construction starts from a memref SSA value or a raw address and metadata is a constructor detail. Both forms produce the same type when the backing type, tile shape, and retained encoding match, and can share the backing memref’s runtime representation. Packing a native access payload remains a lowering decision.
- Access offsets are **element coordinates**, not counts of tiles. If ownership is expressed in backing coordinates, a tile inherits its owners at the specified origin. For a same-rank access at origin `o`, tile element `i` inherits the owner of backing element `o + i`. The ownership pattern must not silently restart at the tile origin.
- Offset legality depends on whether the access can preserve the inherited ownership. A fixed result layout may require alignment to the ownership pattern, not necessarily to the tile size. A shifted origin can still be legal if the inherited layout is representable and directly implementable. For a first prototype, it is reasonable to support only provably aligned offsets. Define lower-rank axis mapping, tile shape/distributability, backing bounds, and target instruction restrictions separately.

### Verify all accesses, including through aliases

Every memory access inside a distributed region must be accounted for. This does **not** require converting every load or store to XeGPU: a supported `vector.transfer_read` or `vector.transfer_write` can derive or check ownership from the memref view, access indices, and transfer semantics. Today, a layout on an XeGPU descriptor does not govern an independent access to the same backing memory.

Distinguish two cases before treating a missing annotation as an input to layout selection:

| Case | Required behavior |
| --- | --- |
| No ownership was specified or committed for the accessed region | Treat ownership as unknown. Select a legal layout from the program and target constraints, then commit it consistently across the accesses. |
| The storage is already covered by an ownership contract, but an access reaches it through an unannotated or inconsistently annotated alias | Treat this as a verification problem, not a chance to choose a new layout. Recover the existing ownership through a supported view mapping, or diagnose the access if preservation cannot be established. |

For the first prototype, keep aliasing local and verifiable:

- **Kernel arguments:** Require the backing regions exposed by distinct memref arguments not to overlap. This is an explicit precondition on callers, not a fact inferred from distinct SSA arguments or different layouts. A frontend guarantee or a checked launch is needed before relying on it.
- **Views inside the kernel:** Start with same-rank `memref.subview` operations with static sizes, statically known aligned offsets, and unit slice strides. Trace each supported view back to its kernel argument or local allocation. Derive ownership in backing coordinates; overlapping subviews of one backing buffer are allowed only if they preserve the same contract on their intersection. Reject view or merge patterns whose backing and coordinate relationship cannot be established in this subset.
- **Nested calls:** Do not pass memrefs to or receive them from non-inlined callees in the prototype. Calls that may access tracked storage indirectly are also unsupported unless their effects can be ruled out. Supporting such calls later requires an explicit ownership and aliasing contract at the function boundary.

These restrictions keep the prototype from needing general interprocedural alias analysis. They are not proposed as restrictions on XeGPU or MLIR in general.

## One distribution engine, customizable lowering hooks

The shared planner works one parent-to-child step at a time: given a logical parent tile and a child ownership map, it computes child fragments and maps their coordinates back to the parent. The hierarchy step is an input, not a hard-coded workgroup → subgroup → lane chain. Those are the first two steps to test; a target could later describe levels such as clusters or chips without rewriting the fragment planner. The rewrite rules receive the step and its fragment mapping. Adding a level still requires defined participants, legal materialization, and communication and synchronization capabilities for that scope; the planner must not assume that participants share an address space or can exchange data.

- **Operation rules** describe how an op maps its inputs and results onto fragments and which values must cross owner boundaries. For example, a transpose permutes fragment coordinates, whereas a reduction may need to combine partial results from several owners. A rule can handle multiple hierarchy edges when the semantics are the same.
- **Target hooks** expose capabilities and costs for the current execution scope, materialize owner-local work and communication, and optionally provide specialized lowering for a supported op and edge. Keep a shared rule as the default where it applies. If neither the shared rule nor a target specialization can lower a case legally, report it as unsupported rather than silently changing ownership.

**Specialize within the Intel GPU family, too.** When lowering a common dialect op (for example, `vector.transfer_read`) to XeGPU, derive capabilities from the selected Intel target and register the hooks it supports. If one generation supports a native block-access form another lacks, enable that hook only where supported and keep a shared fallback where legal. Chip and microarchitecture knowledge stays in the target capability mapping rather than in a single handler with generation branches. Hooks still check per-op legality, such as tile shape and alignment, and generations with the same capabilities can reuse them.

The prototype need not choose an upstream extension mechanism. Hold the execution scope and fragment plan fixed, then give the same ownership change to two legal materialization hooks. Check that they move the same logical elements to the same owners even if they emit different IR. This tests the hook boundary without requiring a second GPU. If target constraints instead change which layouts are legal, test that separately by allowing layout selection to produce a different plan.

**Blocking is separate from distribution.** If an owner’s `32×32` tile exceeds the `16×16` logical tile handled by a selected instruction at that same scope, split it without changing owners. An instruction’s collective tile size and its per-lane register fragment are not interchangeable. Blocking and distribution can share fragment and tiling utilities without becoming one semantic decision.

For cross-owner operations, query capabilities at the participant scope instead of branching on the names of hardware levels. Relevant capabilities include direct exchange, shared scratch accessible to all participants, and synchronization at that scope. More than one can be available. Shared scratch without appropriate synchronization is not a sufficient communication mechanism. Target lowering chooses a legal implementation; distribution only specifies which values need to move or combine. DPAS and specific block accesses can retain target-specific legality and fragment rules.

## Suggested project scope

**Recommended deliverable:** A narrow, tested ownership analysis and distribution prototype for `vector.transfer_read → vector.transpose → vector.transfer_write` over decorated memrefs. Use one execution boundary and initially support static shapes, same-rank tiles, and aligned origins. Do not make the prototype depend on a full tensor descriptor migration or a new production dialect.

| Milestone | Deliverable and acceptance test |
| --- | --- |
| 1. Specify ownership | Define a small, testable ownership map and the supported memref attribute/query API. Document the mapping from backing to tile coordinates. Verify that changing only ownership does not change physical address space. |
| 2. Propagate local ownership | Ingest `memref` + `vector` IR with no XeGPU ops. Derive transpose ownership and verify that a matching destination requires no communication. Check that overlapping supported subviews agree in backing coordinates. Diagnose an access that cannot recover a known contract, a kernel with multiple memref arguments but no non-overlap guarantee, and a memref passed to a non-inlined callee. |
| 3. Make redistribution explicit | For a mismatching destination, emit or model one explicit conversion before the store. Lower one supported conversion using an existing GPU/XeGPU path. Check that the conversion preserves the logical vector type and data. |
| 4. Reuse the planner at another execution level | After testing one step in the hierarchy (for example, workgroup → subgroup), run the same ownership and fragment-planning logic for the other (subgroup → lane). Check that the fragments at each level map back to the right parent coordinates. Ownership maps, fragment shapes and counts, and emitted IR can differ. Document the limits rather than merging the production passes. |

Milestones 1–3 are a standalone internship project; milestone 4 is a stretch goal. The tensor descriptor type migration is also a viable **separate** project, especially if upstreaming a smaller XeGPU-only change is the priority. Other follow-ups are layout selection for genuinely unannotated IR, broader alias and call handling, a default reduction contract, dynamic or unaligned origins, lower-rank tiles, function-boundary ownership, and target-specific fusion.

## Starting points in the tree

- Current XeGPU distribution: [layout propagation](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Dialect/XeGPU/Transforms/XeGPUPropagateLayout.cpp), [workgroup to subgroup](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Dialect/XeGPU/Transforms/XeGPUWgToSgDistribute.cpp), [subgroup to lane](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp), and [instruction blocking](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Dialect/XeGPU/Transforms/XeGPUBlocking.cpp).
- Current explicit Xe operation and target lowering: [`xegpu.convert_layout`](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/include/mlir/Dialect/XeGPU/IR/XeGPUOps.td#L1234) and [XeGPU-to-XeVM conversion](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp).
- Separate lowering follow-up: **Defer address calculation in XeGPU lowering** (#2169). This can be prototyped independently of distribution and the tensor descriptor type migration.
- Upstream precedents: [`shard`](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/docs/Dialects/Shard.md) models distribution and collectives over device grids without putting sharding in tensor types; [GPU/Vector distribution patterns](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/include/mlir/Dialect/Vector/Transforms/VectorDistribution.h) distribute vector work across lanes. Neither is a drop-in implementation of memref-seeded ownership and explicit intra-GPU layout conversion.

## Newcomer / intern suitability

- **Mental complexity:** Medium–High (viable for a 6+ month intern with strong compiler fundamentals, though heavier for a complete MLIR newcomer).
- **Why:** Even the narrowed prototype spans multiple MLIR subsystems at once (Tensor encodings, One-Shot Bufferization aliasing/reuse, MemRef memory spaces and subviews, Vector ops, and XeGPU distribution).
- **Suggested onboarding sequence:** Start with the current XeGPU pipeline documentation follow-up from #2166, then build Milestones 1–3 starting from already-decorated `memref` + `vector` IR before adding the tensor-to-memref bufferization handoff.
