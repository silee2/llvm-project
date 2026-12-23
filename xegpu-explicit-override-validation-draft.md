# Validate explicit XeGPU lowering overrides

> [!NOTE]
> **Parent issue:** #2166
> **Status:** Proposed, independently shippable 2027 correctness and diagnostics milestone. Start with `inst_data` on 2D block I/O; broader attribute coverage is follow-up work.

## Baseline and motivation

XeGPU has both automatic layout selection and explicit layout fields. The dialect verifier checks structural properties and whether a layout can distribute a value. That is not the same as checking whether the selected hardware instruction can implement it. For example, the [2D store heuristic](https://github.com/llvm/llvm-project/blob/a47cbba1fe81/mlir/include/mlir/Dialect/XeGPU/uArch/uArchBase.h#L274-L299) uses supported block shapes, but [explicit `inst_data` completion](https://github.com/llvm/llvm-project/blob/a47cbba1fe81/mlir/lib/Dialect/XeGPU/Transforms/XeGPULayoutImpl.cpp#L2414-L2441) can preserve an instruction tile after checking only that the lane layout fits. Depending on the stage, partial layouts can also be overwritten rather than checked or completed.

Observed with an assertions-enabled build of upstream `main` at `a47cbba1fe81` on `cri`, without applying [PR #253090](https://github.com/llvm/llvm-project/pull/253090):

| `f16` case | Observed result |
| --- | --- |
| `load_nd`, explicit `[8, 32]` | Lowers to a 2D block load. |
| `store_nd`, explicit `[8, 32]` | Passes XeGPU verification, instruction-layout propagation, blocking, and lane distribution. The [XeVM store verifier](https://github.com/llvm/llvm-project/blob/a47cbba1fe81/mlir/lib/Dialect/LLVMIR/IR/XeVMDialect.cpp#L251-L280) rejects width 32. |
| `store_nd`, explicit `[16, 16]` | Passes those same stages; the XeVM store verifier rejects height 16. |
| `store_nd`, explicit `[8, 16]` or no tile supplied | Lowers successfully. In the unannotated case the heuristic selects `[8, 16]`. |

In workgroup mode on that revision, a store with only `inst_data = [16, 16]` loses it during subgroup propagation. Adding compatible subgroup fields preserves it, exposing the late failure. PR #253090 addresses partial-layout completion for several ops. Preserving explicit fields and checking whether they can be implemented are separate problems.

## Proposed checks

1. **Verify structure without the target.** Keep checks such as field consistency, rank, and divisibility in the attribute and operation verifiers. Do not reject otherwise valid IR merely because no target has been attached yet.
2. **Check instruction legality when the target and instruction form are known.** For `load_nd`, `store_nd`, and `prefetch_nd`, share the legality query between explicit tiles and heuristic candidates. Check the original XeGPU op before blocking consumes `inst_data` where the necessary facts are known. Include the operation, element type, and applicable instruction form (for example, packing, transpose, or block count); a shape compatible with the layout is not necessarily legal for that instruction. Leave checks that depend on later choices or unavailable metadata at the appropriate later stage. Keep XeVM verification as a backstop.
3. **Define what an override promises.** For the initial milestone, treat an explicit `inst_data` on an in-scope op as a requirement: complete missing fields without replacing it, or diagnose why it cannot be honored. A documented preference or hint may fall back under its own contract; do not assume every existing user attribute has the same semantics. For an illegal required tile, report the chip, element type, requested tile, and the relevant limit on the original op.

## First acceptance tests

- [ ] On `cri`, keep `[8, 32]` legal for the unpacked `f16` load, reject `[8, 32]` for the `f16` store **before blocking**, and accept `[8, 16]` for the store. Also check a height failure such as `[16, 16]` and that the unannotated store still picks a legal tile.
- [ ] Cover both a partial tile-only layout and one with compatible subgroup fields. An unsupported requirement must not disappear during propagation. Add prefetch-specific coverage using its own instruction limits rather than assuming it follows the load or store rules.
- [ ] Audit DPAS operand/result layout agreement and non-layout overrides separately. The baseline already shows why a broader audit is useful: changing only `l2_hint` from `write_back` to `uncached` on a tested store produced the same `Use_Default` XeVM cache control. No DPAS redesign, cache-hint policy change, or distribution refactor is required for the first milestone.

## Newcomer / intern suitability

- **Mental complexity:** Low–Medium (best onboarding task for someone new to MLIR and XeGPU).
- **Why:** Narrow, self-contained surface (`uArchBase.h`, `XeGPULayoutImpl.cpp`, XeGPU verifiers, and `XeVMDialect.cpp` as a concrete oracle for hardware limits) with fast, pure `mlir-opt` lit-test feedback.
- **6-month growth arc:** Land `inst_data` validation on 2D block I/O early, then expand into prefetch limits, DPAS layout agreement, and non-layout overrides (such as `l2_hint`), or transition into #2169.
