# Defer address calculation in XeGPU lowering

> [!NOTE]
> **Parent issue:** #2166
> **Status:** Open design discussion. The 1D approaches and tests below are proposals, not agreed implementation or acceptance criteria. This work can be developed independently of **XeGPU tensor descriptors as typed tile views** (#2170), which would make a shared backing representation easier.

## Problem

`convert-xegpu-to-xevm` often turns a memref into an integer address before lowering its consumers. The [memref materialization](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L2169) extracts the aligned pointer as an index, applies the memref offset as bytes, and hands consumers an integer. Some consumers then scale and add an access offset and convert the result back to an LLVM pointer. This is largely an adapter between two representations, not a requirement of address generation or the memref kernel calling convention. The descriptor milestone (*First milestone: shared runtime backing metadata* in #2170) proposes replacing the integer-only path for its first 2D access with the standard metadata-bearing memref representation; the 1D options below remain open.

The issue is broader than `tensor_desc`: gather/scatter uses the same integer-address approach without a tensor descriptor, and SLM matrix I/O uses a separate `mem_desc` type. The pattern isn't universal: [atomic RMW](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L1581) already uses GEP after converting its integer base to a pointer. Today, rank-1 tensor descriptors lower to an index-sized integer and higher-rank descriptors to a `vector<8xi32>` payload. Neither needs to dictate the long-term representation of a memref-backed view.

## Proposed staging

**Preserve the backing metadata until the access is lowered.** Carry a typed base pointer, backing offset, extents, and strides as needed, using the standard lowered memref representation or a compatible intermediate form. Memref-backed and raw-address constructors should establish the same contract, without requiring an intermediate memref SSA value for the latter. Define whether the raw address is an aligned base or the address of logical element zero; apply the backing offset exactly once. Static tile shape and ownership need not occupy runtime fields.

- **Ordinary pointer-based access:** Linearize the logical indices using the element strides and backing offset, then use `llvm.getelementptr` to compute the pointer in the correct address space. See [standard memref address lowering](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/LLVMCommon/Pattern.cpp#L628) for the existing model. GEP can eliminate explicit element-to-byte scaling and integer address addition for byte-addressable types; it does not eliminate stride arithmetic.
- **Native 2D block access:** At the access, form the target's **declared surface**: a surface base pointer, width, height, and pitch, plus tile X/Y coordinates relative to that base. The [XeVM 2D op](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/include/mlir/Dialect/LLVMIR/XeVMOps.td#L278) takes these separately. Build or reuse the native access operands where needed; don't make their encoding the general backing-view representation.

Sharing the backing representation doesn't eliminate metadata extraction. It avoids extracting and repacking fields just to pass between memref and XeGPU representations. The access lowering still reads the fields it needs. More concise LLVM IR is a benefit, not a guarantee of faster machine code.

## GEP and the declared surface

GEP computes an address; it does not describe a bounded surface. **Once the surface is chosen, moving the tile changes X/Y, not the surface base.**

- If a subview **is the declared surface**, GEP can compute its base from the backing pointer. Use the subview's bounds and the applicable pitch, with tile coordinates relative to the subview.
- If the parent **remains the declared surface**, keep its base and bounds. Incorporate the subview origin into X/Y only if parent-surface bounds are the intended bounds. That is not equivalent to checking against the subview in general.

Example: a 16-column tile at column 56 of a 64-column surface has eight valid columns per row. Rebasing the pointer to column 56, setting X to zero, and retaining the original width would incorrectly classify all 16 columns as in bounds. Rebasing is only valid when the replacement surface preserves the accessed elements, bounds behavior, and target restrictions such as alignment.

Native 2D loads zero-fill elements outside the declared surface, so a separate software bounds check is unnecessary when that surface matches the intended bounds. If a chosen instruction cannot enforce required bounds, prove the access is in bounds, choose a different lowering, or add the required masking/checks. One existing limitation is [batched 2D lowering](https://github.com/llvm/llvm-project/blob/15fe47ffaeac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L227): hardware sees one flattened surface, not individual planes, so crossing a plane boundary can stay in bounds of the flattened surface.

## Candidate implementation steps and tests

1. **End-to-end target:** Start with a memref-backed, byte-addressable 1D block load through a subview with a nonzero backing offset and a nonzero access offset. Check that the final access uses an element-typed GEP on a typed pointer, that the backing and access offsets are each applied exactly once, and that the memref-derived pointer does not round-trip through an integer.
2. **Optional smaller first patch:** Keep the current integer base for 1D descriptors, convert it to a pointer once, and emit GEP for the access offset. This improves that path without a descriptor ABI change, but does not by itself defer the memref backing-address calculation in step 1.
3. **2D regression:** Exercise an edge tile through a subview. Check that the chosen surface base, bounds, and pitch describe the same surface, and that tile X/Y stay separate. Include a batched case if changing the higher-rank representation.
4. **Extend selectively:** Audit gather/scatter, SLM, raw addresses, and packed sub-byte formats. Use the target data layout and address-space index width; don't add `inbounds` or no-wrap flags without proof. Packed elements may need byte addressing plus element selection rather than GEP using the logical element type.

## Newcomer / intern suitability

- **Mental complexity:** Medium (strong follow-on task for a 6+ month intern, e.g., after #2168).
- **Why:** Concentrated at a clear dialect boundary (`XeGPUToXeVM` and standard `LLVMCommon` memref lowering) with incremental milestones (small 1D GEP patch → preserving memref pointers through subviews → 2D edge-tile regressions → auditing gather/scatter and SLM).
- **Guidance needed:** Upfront alignment on the 1D design path and review of subtle surface-bounds edge cases (rebasing vs. preserving parent surface bounds).
