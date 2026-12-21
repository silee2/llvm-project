# XeGPU 2027 planning: compute distribution and Intel GPU features

**Status:** December 2026 discussion draft. Priorities are recommendations, not commitments.

## Long-term goal

Separate **distributing and lowering parallel computation** from **exposing Intel GPU hardware features**. A Vector-first pipeline should be able to express and verify element ownership, partition work across execution scopes, and represent required communication without introducing XeGPU operations. An Intel GPU lowering can then use XeGPU to express hardware-specific operations such as DPAS and native block I/O. Frontends that want those features explicitly should still be able to use XeGPU directly.

The separation is about what the IR must express, not about ignoring the target. Intel GPU capabilities and costs can guide choices about layouts, fragments, and communication without making Intel-specific operations a prerequisite for expressing distribution.

## Near-term framing

These items are **correctness and optimization prerequisites**, not one large redesign. They are worth evaluating on the guarantees they establish, the lowering paths they simplify, and the optimizations they make easier to implement and verify. Do not claim a speedup from a type change, a pass refactor, or a shorter LLVM IR sequence alone. Where the case is performance, bring a representative kernel and measure it.

## Recommended priorities

| Item | Why prioritize it | Recommended scope and evidence |
| --- | --- | --- |
| **Ownership handoff and verification** | Direct-to-XeGPU and Vector-first frontends lack a shared handoff for required element ownership. A layout attached only to an XeGPU descriptor does not govern generic accesses or aliases to the same storage. This is an obstacle to enforcing owner-computes, not just an annotation problem. | **Core roadmap item.** Start with one supported path from tensor encoding through bufferization and a memref view to a generic vector access, without XeGPU ops. Show that fresh and reused buffers preserve ownership and that an access cannot silently bypass a known contract. |
| **Deferred address calculation** | The current XeGPU lowering materializes many backing addresses as integers early. Keeping the pointer and offset separate gives access lowering the information to apply each offset once and distinguish a final pointer from a bounded 2D surface. | **Open design item, independently shippable once scoped.** A candidate test is a memref-backed 1D load through a subview with nonzero backing and access offsets. The implementation and acceptance criteria are still under discussion. Keep native 2D surface base, bounds, pitch, and tile coordinates intact. |
| **Layout selection for unannotated IR** | The nearest consumer's request can win even when another layout would avoid redistribution across multiple uses. This is the most direct opportunity for a measurable optimization among these items. | **Prioritize after a baseline case.** Identify a representative fan-out kernel where the current choice introduces avoidable conversions, shuffles, or shared-memory traffic. Compare legal layouts across uses; measure inserted redistributions, lowered communication, and runtime where available. |
| **Shared distribution engine and generic layout conversion** | Ownership analysis and fragmentation can be shared across hierarchy steps even when executable rewrites differ. Taking the hierarchy step as input leaves room for future levels such as clusters or chips. Explicit target-independent conversion would let generic Vector IR describe required communication before instruction selection. | **Exploratory or internship-sized prototype.** With ownership fixed, test that different communication hooks implement the same plan. As a stretch goal, reuse the fragment planner for both workgroup → subgroup and subgroup → lane. Do not start by merging production passes or proposing a new upstream dialect. |

## Sequence the work so each milestone can land on its own

1. **Fund an ownership-preservation milestone.** Use the end-to-end bufferization acceptance test in the [distribution project brief](xegpu-distribution-project-brief.md). Start with explicitly supplied ownership and a narrow set of supported accesses and views. Unannotated layout selection is a separate problem.
2. **Keep 1D address lowering open for design discussion.** The [address lowering draft](xegpu-address-lowering-draft.md) distinguishes a local GEP patch that keeps the descriptor ABI from the stronger goal of preserving the memref pointer and metadata through access lowering. Neither implementation path is selected here.
3. **Treat the [tensor descriptor redesign](xegpu-tensor-descriptor-ir-draft.md) as an enabler, not a gate.** A backing memref type plus a static tile specification removes duplicate ownership and makes sharing the memref runtime representation possible. Neither the first generic-vector ownership test nor a local 1D address patch needs the full type migration.
4. **Use evidence to expand scope.** A measured layout-selection case can justify more work on candidate selection and redistribution costs. The shared-engine prototype can justify a larger refactor only after showing that a second lowering path actually reuses the machinery.

**Planning ask:** Put ownership preservation on the roadmap and track deferred address calculation as a separate, open design item. Keep broader layout selection and distribution work as follow-ups with explicit evidence gates. An internship can deliver a focused prototype, but it need not be the only path to landing the foundational work.

**Independent documentation follow-up:** Write down the current XeGPU pipeline: where Vector-to-XeGPU selects op forms, how layout inference and conflict repair work, and how staged distribution handles newly introduced values and constants. This is a description of current behavior, not a milestone or prerequisite for the distribution proposal.
