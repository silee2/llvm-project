# XeGPU tensor descriptors as typed tile views

> [!NOTE]
> **Parent issue:** #2166
> **Status:** Draft for discussion. Syntax and migration details are provisional.

## Proposal

**A tensor descriptor combines a backing memref type with a static per-block tile shape and any retained access encoding. How the backing region was supplied is a constructor detail.** `xegpu.create_nd_tdesc` can take an existing memref SSA value or a raw address with the required metadata. Both forms produce the same `!xegpu.tensor_desc` type when the backing type, per-block tile shape, and any retained encoding match. Consumers neither distinguish the constructors nor require a memref SSA value to exist.

Today, `TensorDescType` records the tile shape, element type, optional descriptor encoding, and optional distribution layout. The backing shape and strides are available from the memref operand or from explicit operands on the raw-address constructor, but they are not part of the resulting type. Static backing facts therefore cannot be recovered from a descriptor's type alone, for example in a callee that receives the descriptor as an argument.

Illustrative type syntax (not accepted today):

```mlir
!xegpu.tensor_desc<
  memref<?x4096xf16, strided<[4096, 1], offset: ?>,
         #xegpu.distributed_memory_space<space = #xegpu.memory_space<global>,
                                         layout = #layout>>,
  tile = [8, 16]
>
```

- **Backing memref type:** The single source of truth for element type, backing rank, static extents, strides, offset, physical memory space, and XeGPU ownership. Dynamic backing metadata belongs to the SSA value, not the type.
- **Tile specification:** The static tile shape. The tile rank need not equal the backing rank; preserve the supported rank relationships rather than treating tile and backing dimensions as interchangeable.
- **Access origin and policy:** `load_nd`, `store_nd`, and `prefetch_nd` continue to supply access offsets. Keep access policy such as boundary checking and block array length distinct from addressing and ownership. This draft does not require moving those settings out of the descriptor encoding; it does propose removing duplicate memory-space information from it.

**Block arrays:** Tile shape describes one block. For a 2D block-array load, `array_length` counts adjacent blocks along the fastest-changing dimension (FCD) of the backing view, but the logical result groups each whole block together rather than concatenating the blocks row by row. For example, two `16×16` blocks cover a `16×32` source region. For an unpacked, untransposed SIMD load, the [verifier](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Dialect/XeGPU/IR/XeGPUOps.cpp#L429) accepts `2×16×16` or a stacked `32×16` result. The stacked shape describes result order, not source coordinates. If `array_length` remains in the encoding, two descriptors with the same backing type and block shape but different counts have different types.

This is type composition, not subtyping. A descriptor is not interchangeable with a memref: it describes an access tile over a backing region, not an ordinary addressable region or a subview at a fixed origin. In particular, a checked tile access needs the backing bounds, including when a tile reaches the edge of that region.

## Ownership in the memref memory-space attribute

Add a composite `#xegpu.distributed_memory_space` attribute to the backing memref's [`memorySpace` type parameter](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/include/mlir/IR/BuiltinTypes.td#L990). The proposed attribute contains a physical space (for example, the existing `#xegpu.memory_space<global>` or `#xegpu.memory_space<slm>`) and a `DistributeLayoutAttr` describing ownership. No separate descriptor layout field is needed. The memref's ordinary layout parameter still describes addressing (for example, strides), not ownership. Two composite attributes with the same physical space but different ownership denote different view types, **not** different hardware address spaces.

The intended owner-computes interpretation is that loads and stores derive the tile's ownership from the backing view. Before adopting the existing `#xegpu.layout` unchanged, define how its ownership coordinates relate to the access offsets and tile dimensions. In particular, if ownership is defined in backing coordinates, a tile at a shifted origin must inherit the corresponding owners; the pattern cannot silently restart at tile coordinate zero. For lower-rank tiles, define the projection explicitly and verify supported cases. Layouts that currently describe a tile relative to its own origin may need restrictions or migration.

## Construction and representation

| Constructor input | Where the backing information comes from |
| --- | --- |
| Memref SSA value | An already decorated memref supplies the nested backing type and any dynamic metadata. For a plain memref, the construction may explicitly establish ownership in the result type, provided the element type, shape, addressing layout, and physical memory space are unchanged. A missing annotation is not permission to replace an ownership contract already established for the same backing elements. |
| Raw address | The nested backing type specifies static metadata. Address and any required dynamic sizes, strides, and offset come from the constructor operands. No intermediate memref SSA value or allocation is required. |

For the raw-address form, define the address convention explicitly. One option is to take an aligned base plus an element offset, mirroring the backing memref; a caller with the address of logical element zero can use a zero-offset view. In either case, apply the backing offset exactly once. The resulting view is borrowed: constructing it does not grant the right to deallocate the backing storage.

The current raw form accepts `i32`, `i64`, `ui32`, and `ui64` and treats them as global-memory addresses. Whether to add `index` or a typed pointer is independent of the result type change. If `index` is added, the lowering must not assume its configured width is sufficient for the pointer width of every memory space.

**Use the standard lowered ranked memref descriptor as the shared backing representation.** The tile shape and distribution are static and need no extra runtime fields. Today, `XeGPUToXeVM` converts rank-1 tensor descriptors to an index-sized integer and higher-rank descriptors to `vector<8xi32>`. Its [custom memref conversion](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L2158) also materializes memrefs as integer addresses. This is a local lowering choice resembling a bare-pointer representation, not the kernel calling convention. Replace that integer-only path for the first supported access with the regular memref representation, preserving the pointer's physical address space, backing offset, sizes, and strides. Form the target-specific access payload from those fields and the access operands only when lowering the access; reuse the packing when legal.

### Calling convention and non-memref inputs

For kernels that take dynamic memrefs, use the normal **metadata-bearing memref calling convention**, not the [bare-pointer calling convention](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/LLVMCommon/TypeConverter.cpp#L605). The launch and device signature must agree on how the offset, sizes, and strides are carried. This does not require a pointer-plus-scalars frontend such as Triton to change its external ABI. A device-side bridge can assemble a borrowed view from those arguments, preserving the pointer's memory space without taking ownership. One option to prototype is `!ptr.ptr` → borrowed rank-zero memref → `memref.reinterpret_cast`; the current `ptr.from_ptr` LLVM lowering needs metadata even for the rank-zero case, so that borrowed path needs explicit lowering support. During progressive lowering, the bridge and XeGPU consumers must agree on the lowered memref representation so temporary type-conversion materializations can be resolved.

## First milestone: shared runtime backing metadata

Lower one 2D block load from two equivalent dynamic, strided backing views with a nonzero backing offset: one supplied as a `memref.subview`, the other as a raw address with equivalent metadata. Construct the same descriptor type both ways and pass each result through a function or region argument to the same consumer. Use a legal backing view as the declared surface, with a nonzero tile origin relative to that view. Check that the consumer uses the same lowering path in both cases, without inspecting the constructor, and derives equivalent surface base, width, height, pitch, and tile coordinates. Check that the backing offset is applied exactly once and is not folded into the tile origin. The test is about preserving the logical view in the standard lowered memref representation. It does not change a pointer-plus-scalars frontend's launch ABI or settle the open 1D address-lowering design (**Defer address calculation in XeGPU lowering**, #2169). For the memref-backed variant, also exercise a dynamic, strided kernel argument and check that launch and device lowering agree on its metadata-bearing calling convention.

### What this changes for dynamic-shape work

- **Backing facts stay available.** The nested memref type exposes static facts; the shared runtime representation carries the pointer, element offset, sizes, and strides that remain dynamic. Memref-backed construction takes those facts from the view; raw-address construction supplies the missing facts explicitly. The [existing constructor verifier](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Dialect/XeGPU/IR/XeGPUOps.cpp#L265) already forbids separate sizes and strides on a memref source. This proposal preserves that single source of truth through descriptor rewrites and access lowering rather than adding another constructor workaround.
- **Dynamic memrefs already lower upstream.** The [existing conversion tests](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/test/Conversion/XeGPUToXeVM/create_nd_tdesc.mlir#L47) cover extracting their metadata. The remaining gap is that [constructor lowering](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L429) packs it into an access-oriented payload before it knows which view an access will need. The milestone is about preserving metadata, not enabling dynamic descriptors for the first time.
- **High-rank plane bounds still need an access decision.** A single-plane fast path can use ordinary view metadata to form its declared 2D surface rather than reconstructing the logical view from a flattened descriptor. The lowering still needs to establish whether the selected plane exists and preserve the required padding or write suppression. A single flattened hardware surface cannot enforce every logical dimension's bounds. Use a dynamic single-plane access as a follow-up test, not as a second dynamic-shape or masking project.
- **Runtime fast-path checks are a separate follow-up.** The shared metadata provides a common basis for expressing target-dependent pitch, extent, and alignment requirements. It does not prove those requirements or decide where to check them, how to expose them to callers, or what fallback to choose. See **Validate explicit XeGPU lowering overrides** (#2168) for the related compile-time legality boundary.

### Follow-up prototype: Triton pointer interoperability

**Standalone task for an intern or another contributor; not a prerequisite for the descriptor milestone.** Start with one Triton kernel that passes a scalar global `!tt.ptr` and separate size and stride arguments. Have a Triton-side adapter map the pointer to `!ptr.ptr` in the matching physical memory space. Use a device-side lowering to build a borrowed memref view from the pointer and scalars, and feed it to the same XeGPU 2D load lowering as an equivalent memref-backed view. Keep the pointer-plus-scalars launch ABI unchanged; no reverse bridge or generic metadata constructor is required for the prototype.

The prototype should check that the lowered access preserves the global address space, uses the runtime sizes and strides, applies the backing offset once, and does not round-trip the pointer through an integer. The core descriptor work can use ordinary memrefs and the existing raw-address form without demonstrating Triton interoperability.

## Benefits and tradeoffs

- **Constructor-independent consumers.** Loads, stores, and other consumers can use one descriptor contract regardless of where the backing metadata originated.
- **Static facts survive SSA boundaries.** Verification, specialization, and lowering can query backing rank, static extents, strides, and memory space without inspecting the defining `create_nd_tdesc`.
- **Separate addressing from ownership.** The memref's physical space and addressing layout describe where elements live; the ownership component describes which lanes or subgroups own them for this access view. Two views can describe ownership differently in their own coordinates. If they overlap, they must agree on the owners of the same backing elements at a scope where ownership is already committed. Building a different view cannot change that contract; redistributing a loaded vector changes only the vector's ownership.
- **More specific type identity.** Descriptors over `memref<1024x4096xf16>` and `memref<?x4096xf16>` are now distinct even if their tile contracts match. If this is burdensome at call boundaries, consider an explicit operation to forget compatible static backing facts rather than erasing them during construction.

Changing anchor layout properties or reduction semantics is out of scope for this type proposal.

## Impacted surfaces

### Direct XeGPU operations

The [ODS definitions](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/include/mlir/Dialect/XeGPU/IR/XeGPUOps.td) have one explicit `TensorDesc` producer and four explicit consumers:

| Op | Role | What to update or audit |
| --- | --- | --- |
| `xegpu.create_nd_tdesc` | Produces the descriptor | Builders, assembly, and verification for both constructor forms; backing rank/type, supported layout and memory space, and raw metadata consistency. |
| `xegpu.prefetch_nd` | Consumes the descriptor | Verify access offsets against the applicable tile/access rank; use backing metadata to lower the prefetch. |
| `xegpu.load_nd` | Consumes the descriptor | Verify the result against the tile and access policy; use the backing type for addressing and bounds. Audit array-length, transpose, and packing cases. |
| `xegpu.store_nd` | Consumes the descriptor | Verify the stored value against the tile; use the backing type for addressing and bounds. |
| `xegpu.atomic_rmw` | Consumes the descriptor | Preserve the tile shape constraints on mask, input, and result; audit address calculation in lowering. |

Gather/scatter `xegpu.load`, `xegpu.store`, and `xegpu.prefetch` do not use `TensorDescType`. `create_mem_desc`, `load_matrix`, and `store_matrix` use the separate `MemDescType`; DPAS ops use vectors.

### Indirect surfaces

- **Type definition and APIs:** Update [`XeGPUTypes.td`](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/include/mlir/Dialect/XeGPU/IR/XeGPUTypes.td), the parser/printer and verification in [`XeGPUDialect.cpp`](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Dialect/XeGPU/IR/XeGPUDialect.cpp), and descriptor encoding in [`XeGPUAttrs.td`](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/include/mlir/Dialect/XeGPU/IR/XeGPUAttrs.td). Audit builders, shape queries, and helpers so `getShape()` still means tile shape and backing queries are explicit. Derive element type, physical space, and ownership from the backing type. Audit memory-space queries such as `XeGPUDialect::isSharedMemory`, and unwrap or lower the composite attribute before generic LLVM address-space conversion.
- **Producers and rewrites:** [`VectorToXeGPU`](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/VectorToXeGPU/VectorToXeGPU.cpp) builds descriptors. [XeGPU transforms](https://github.com/llvm/llvm-project/tree/15fe47ffaeac/mlir/lib/Dialect/XeGPU/Transforms) and [utilities](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Dialect/XeGPU/Utils/XeGPUUtils.cpp) rebuild them in layout propagation/conflict resolution, blocking, workgroup/subgroup/lane distribution, array-length optimization, and peephole optimization. **Preserve the backing type for tile- or policy-only rewrites.** When committing an inferred layout for backing elements that have no ownership contract, update only the ownership component of the backing type. Do not resolve an access layout conflict by cloning or relabeling a view with different ownership for overlapping elements already covered by a contract; preserve the backing layout and handle the conflict on the vector value where legal, or diagnose it. If it changes the underlying memory interpretation (for example, changes element type), update the backing type and relevant address metadata together.
- **Generic SSA and interfaces:** Audit function arguments/results, calls, and region/control-flow edges where a descriptor can flow. These are not new XeGPU consumers, but type equality and lowering must work without access to the defining constructor.
- **Target conversion:** Update [`XeGPUToXeVM`](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp) for backing representation, constructor lowering, hardware payload packing, address-space handling, and atomic addressing. Check that both constructors can feed the same lowered consumer with equivalent metadata.
- **Textual IR and tests:** Update examples, builders, and checked IR in the [XeGPU dialect tests](https://github.com/llvm/llvm-project/tree/15fe47ffaeac/mlir/test/Dialect/XeGPU), [conversion tests](https://github.com/llvm/llvm-project/tree/15fe47ffaeac/mlir/test/Conversion/XeGPUToXeVM), and XeGPU integration coverage. Decide whether to make a coordinated syntax update or provide an upgrade path. The old descriptor type does not encode enough backing information for a parser to upgrade it in isolation.

## Suggested validation

- [ ] Round-trip descriptor types with static and dynamic backing metadata, nontrivial strides/offsets, and supported memory spaces. Reject mismatched memref operands and missing or incompatible raw-address metadata.
- [ ] Run the [shared runtime backing metadata milestone](#first-milestone-shared-runtime-backing-metadata) for both constructor forms across a function or region boundary.
- [ ] Exercise load, store, prefetch, and atomic lowering on representative supported cases. Include dynamic backing bounds, an edge tile, and a nonzero backing offset to catch loss or double application of metadata.
- [ ] Check that tile rewrites preserve the backing type, layout propagation changes only its ownership component, and memory reinterpretation rewrites update both the type and addressing metadata coherently.
- [ ] Test that different ownership layouts in the same physical space lower to the same target address space. Verify ownership at shifted origins and for lower-rank tiles.

## Newcomer / intern suitability

- **Mental complexity:** High (best kept with a core team member rather than a newcomer to MLIR/XeGPU).
- **Why:** Cross-cutting IR type redesign touching TableGen ODS, custom parser/printer, XeGPU verifiers, `VectorToXeGPU`, all XeGPU transforms/utilities, `XeGPUToXeVM`, calling conventions, and the full test suite, with high upstream review surface.
- **Scoped exception:** The standalone Triton pointer interoperability follow-up is better isolated, though it still requires ramping up on both Triton and MLIR `ptr`/memref lowering.
