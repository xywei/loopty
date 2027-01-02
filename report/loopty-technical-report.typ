// The Loopty technical report: checked schedules.
//
// Build from the root of the repository with Typst 0.14:
//
//   typst compile --root . report/loopty-technical-report.typ
//
// Listings are read from files that the tests run. Each entry of `evidence` below
// names a file and a test, and the build fails when one of them is gone.

#let version = "0.18.0"
#let commit = "ae99c1eb"

#set document(title: "Checked schedules in Loopty", author: "The Loopty maintainers")
#set page(paper: "a4", margin: (x: 26mm, y: 26mm), numbering: "1")
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set block(above: 1.6em, below: 0.8em)
#show heading.where(level: 2): set block(above: 1.3em, below: 0.7em)
#set math.equation(numbering: "(1)")
#show raw: set text(font: "DejaVu Sans Mono", size: 8pt)
#show raw.where(block: true): it => block(
  width: 100%, inset: 7pt, radius: 2pt, fill: luma(246), breakable: false, it,
)
#show link: set text(fill: rgb("#1a4a7a"))
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: none, inset: (x: 5pt, y: 3.5pt))
#show table: set par(justify: false)

// {{{ evidence

#let evidence = (
  native: ("A kernel runs on NumPy, and a compiled schedule is compared with that run",
    "src/loopty/ir/kernel.py", "class KernelTheory",
    "tests/test_examples.py", "test_the_stencil_demo_prints_the_rejection_then_the_agreement"),
  deps: ("Dependences are compared with a second computation (the test: they agree on a stencil)",
    "src/loopty/schedule/dependences.py", "def _cross_check",
    "tests/test_schedule.py", "test_the_dependences_are_reconciled_with_the_flow_module"),
  mixedops: ("Updates by different operators on one cell do not commute",
    "src/loopty/ir/term.py", "def commuting_op",
    "tests/test_devex_startup_and_soundness.py", "test_mixmax_reproducer_refuses_illegal_interchange"),
  sizedep: ("Two updates of a cell that a size names are found",
    "src/loopty/schedule/dependences.py", "def _updates",
    "tests/test_schedule.py", "test_a_dependence_through_a_cell_a_size_names_is_found"),
  collapse: ("A map that collapses two instances is refused",
    "src/loopty/verify/oracle.py", "def is_bijection_on",
    "tests/test_schedule.py", "test_a_reindexing_that_collapses_instances_is_rejected"),
  misses: ("A map that misses an instance is refused",
    "src/loopty/verify/oracle.py", "def is_bijection_on",
    "tests/test_schedule.py", "test_a_reindexing_that_misses_instances_is_rejected"),
  monotone: ("A dependence that runs backwards is refused with the pair",
    "src/loopty/verify/oracle.py", "def is_monotone",
    "tests/test_oracle.py", "test_running_time_backwards_is_refuted_with_an_instance_pair"),
  unordered: ("A loop that carries a dependence may not run in parallel",
    "src/loopty/schedule/space.py", "def _time_map",
    "tests/test_schedule.py", "test_running_a_loop_that_carries_a_dependence_in_parallel_is_rejected"),
  permap: ("Maps per statement are checked together",
    "src/loopty/schedule/_loop_passes.py", "def _moved",
    "tests/test_schedule.py", "test_maps_per_statement_are_checked_together_across_the_statements"),
  intact: ("A refused step leaves its schedule as it was",
    "src/loopty/schedule/_commit_passes.py", "def _commit",
    "tests/test_schedule.py", "test_a_rejected_step_leaves_the_schedule_it_came_from_intact"),
  fuse: ("A fusion that runs a dependence backwards is refused, with the least shift that is accepted",
    "src/loopty/schedule/storage_ops.py", "def _fuse",
    "tests/test_fusion.py", "test_a_fusion_that_runs_a_dependence_backwards_is_refused_with_the_pair"),
  threads: ("Host threads: a dependence between two iterations is refused",
    "src/loopty/schedule/_commit_passes.py", "def _check_host_iterations",
    "tests/test_host_parallel.py", "test_a_dependence_between_iterations_is_refused_with_the_pair"),
  items: ("Device axes: a dependence between two work items is refused",
    "src/loopty/schedule/_witness_passes.py", "def _first_crossing",
    "tests/test_work_items.py", "test_a_stencil_step_on_two_work_items_is_refused"),
  fence: ("A work-group exchange without its fence is refused",
    "src/loopty/verify/cooperative.py", "def verify_local_barriers",
    "tests/test_cooperative.py", "test_later_steps_reject_missing_backend_fence"),
  atomic: ("Updates in no order are refused until the array is atomic",
    "src/loopty/schedule/_witness_passes.py", "def _concurrent_updates",
    "tests/test_scatter.py", "test_updates_in_no_order_are_refused_until_atomic_on_c"),
  exact: ("An exact sum is not run in parallel pieces",
    "src/loopty/schedule/_parallel_passes.py", "def _tag(",
    "tests/test_schedule.py", "test_tagging_a_piece_of_an_exact_reduction_in_parallel_is_rejected"),
  tree: ("An exact sum is not summed in a tree",
    "src/loopty/schedule/schedule.py", "def realize",
    "tests/test_schedule.py", "test_a_tree_over_an_exact_accumulation_is_rejected"),
  splitsum: ("A split sum adds its terms in the old order",
    "src/loopty/schedule/_loop_passes.py", "def _split_reduction",
    "tests/test_schedule.py", "test_a_split_sum_adds_its_terms_in_order"),
  lost: ("A rewrite that loses an instance is refused",
    "src/loopty/schedule/rewrites.py", "class _Check",
    "tests/test_rewrite_record.py", "test_a_lost_instance_is_refused"),
  twice: ("A rewrite that runs an instance twice is refused",
    "src/loopty/schedule/rewrites.py", "class _Check",
    "tests/test_rewrite_record.py", "test_an_instance_that_runs_twice_is_refused"),
  swap: ("A rewrite that swaps two statements that share a cell is refused",
    "src/loopty/schedule/rewrites.py", "class _Check",
    "tests/test_rewrite_record.py", "test_two_statements_that_share_a_cell_are_not_swapped"),
  share: ("Two live values may not share a cell",
    "src/loopty/schedule/rewrites.py", "class _Check",
    "tests/test_rewrite_record.py", "test_a_cell_is_not_shared_by_values_still_to_be_read"),
  law: ("A changed expression needs a law",
    "src/loopty/schedule/rewrites.py", "class Law",
    "tests/test_rewrite_record.py", "test_an_expression_that_changed_needs_a_law"),
  noevidence: ("No kernel is made from a kernel without evidence",
    "src/loopty/schedule/rewrites.py", "def rewritten",
    "tests/test_rewrite_record.py", "test_a_kernel_without_evidence_is_not_made"),
  onlyway: ("No other module of the two packages makes a kernel from a kernel",
    "src/loopty/schedule/rewrites.py", "def derived",
    "tests/test_rewrite_record.py", "test_no_other_module_makes_a_kernel_from_a_kernel"),
  window: ("A window that is too small is refused with the read and the overwrite",
    "src/loopty/schedule/storage_ops.py", "def contract",
    "tests/test_window.py", "test_a_window_too_small_is_refused_with_the_read_and_the_overwrite"),
  zeros: ("A read of a cell nothing stored refuses the window",
    "src/loopty/schedule/storage_ops.py", "def contract",
    "tests/test_window.py", "test_a_read_of_the_zeros_refuses_the_window"),
  slots: ("Steps after a window keep the order of its slots",
    "src/loopty/verify/window.py", "class ",
    "tests/test_window.py", "test_a_step_after_the_window_keeps_the_order_of_every_slot"),
  subst: ("A write between the producer and a read refuses the substitution",
    "src/loopty/schedule/storage_ops.py", "def substitute",
    "tests/test_fusion.py", "test_a_write_between_the_producer_and_a_read_is_refused"),
  example: ("The rectangular tiling of the stencil is refused with its pair",
    "examples/stencil_skew.py", "def rejected_tiling",
    "tests/test_examples.py", "test_the_rectangular_tiling_is_refuted_with_a_witness_pair"),
  skewed: ("The same tiling after a skew is decided",
    "examples/stencil_skew.py", "def skewed",
    "tests/test_examples.py", "test_skewing_first_makes_the_same_tiling_decided"),
  witness: ("A refused cast has isl's witness, and none where isl was not asked",
    "src/loopty/schedule/helpers.py", "class IllegalCast",
    "tests/test_schedule.py", "test_a_refused_cast_carries_a_witness_exactly_when_isl_gave_one"),
  quota: ("The oracle does not decide a question whose quota ran out",
    "src/loopty/verify/isl_quota.py", "def isl_quota",
    "tests/test_isl_quota.py", "test_oracle_returns_unproved_on_quota_exceeded_and_recovers"),
  quotacast: ("A cast whose bijection question ran out of quota is refused as undecided",
    "src/loopty/schedule/_commit_passes.py", "bijective_unproved",
    "tests/test_isl_quota.py", "test_schedule_bijective_quota_exceeded_is_undecided_not_refuted"),
  quotaorder: ("The same for the order question of a cast",
    "src/loopty/schedule/_commit_passes.py", "monotone_unproved",
    "tests/test_isl_quota.py", "test_schedule_monotone_quota_exceeded_is_undecided_not_refuted"),
  warn: ("A build that rests on an undecided fact warns once",
    "src/loopty/verify/decided.py", "def check_basis",
    "tests/test_undecided_facts.py", "test_a_build_warns_once_with_the_source_line"),
  strict: ("Strict mode refuses until the fact is waived",
    "src/loopty/verify/decided.py", "def waive",
    "tests/test_undecided_facts.py", "test_strict_mode_refuses_until_the_fact_is_waived"),
  callchecks: ("An undecided access is checked by the compiled call",
    "src/loopty/verify/decided.py", "def check_basis",
    "tests/test_undecided_facts.py", "test_an_access_a_call_checks_is_information_to_the_call"),
  gatetakes: ("The gate knows the box, the causal triangle and the sliding window",
    "src/loopty/verify/tcb_gate.py", "def _classify_isl_domain",
    "tests/test_tcb_domain_gates.py", "test_exact_isl_classification_dense_causal_sliding_window"),
  gatedenies: ("The gate refuses other domains and guards (the test: twelve of them)",
    "src/loopty/verify/tcb_gate.py", "def verify_template_domain_contract",
    "tests/test_tcb_domain_gates.py", "test_default_deny_refuses_unrecognized_masks_and_guards"),
  cudamatch: ("CUDA attention emitters refuse a kernel with other arithmetic",
    "src/loopty/backends/cuda/_template_match.py", "def match_attention",
    "tests/test_cuda_templates_refuse_other_kernels.py", "test_an_emitter_refuses_another_kernel"),
  readback: ("A changed C text from Loopy is refused",
    "src/loopty/verify/read_back.py", "def read_back",
    "tests/test_read_back.py", "test_a_changed_c_is_refused"),
  readtarget: ("The older reader does not take other targets",
    "src/loopty/verify/read_back.py", "def read_back",
    "tests/test_read_back.py", "test_another_target_is_not_read_back"),
  certified: ("Lean certifies a skew followed by a tile, for all sizes",
    "src/loopty/schedule/certificate.py", "RULES",
    "tests/test_certificate.py", "test_lean_certifies_for_all_sizes"),
  leanrefuses: ("Lean refuses a certificate that was changed after isl",
    "verified/Certificate.lean", "theorem reorders_sound",
    "tests/test_certificate.py", "test_lean_refuses_a_changed_map"),
  nolean: ("Without Lean nothing is certified",
    "src/loopty/schedule/_compile_passes.py", "def certify",
    "tests/test_certificate.py", "test_without_lean_nothing_is_certified"),
  table: ("The table of certified steps agrees with the code",
    "docs/lean-meaning.md", "### Every transform",
    "tests/test_certificate.py", "test_the_table_has_every_transform_once"),
  planted: ("A planted bug in a step is refused",
    "tests/soundness/planted_steps.py", "PLANTED",
    "tests/soundness/test_planted_bugs.py", "test_a_step_with_the_bug_is_refused"),
  allplanted: ("Every public step has a planted bug or a reason",
    "tests/soundness/planted_steps.py", "NO_BUG_TO_PLANT",
    "tests/soundness/test_planted_bugs.py", "test_every_public_method_has_a_planted_bug_or_a_reason"),
  random: ("Random kernels compute the same before and after a step",
    "tests/soundness/transforms.py", "def steps_for",
    "tests/soundness/test_random_kernels.py", "test_a_transform_keeps_what_the_kernel_computes"),
  library: ("Library kernels are compared with separate definitions",
    "tests/soundness/known.py", "KNOWN",
    "tests/soundness/test_library_kernels.py", "test_a_kernel_is_what_it_is_defined_to_be"),
  models: ("A planted error in a memory plan is found by its model",
    "verified/plan_models.py", "def ",
    "tests/test_plan_models.py", "test_a_planted_error_is_found"),
  claims: ("A gate takes a decided fact, not a claim",
    "src/loopty/verify/decided.py", "class DecidedFact",
    "tests/test_soundness_s2.py", "test_claim_rejected_across_all_gating_apis"),
  waiver: ("A schedule records what was waived and why",
    "src/loopty/schedule/schedule.py", "def waive",
    "tests/test_soundness_s2.py", "test_schedule_waive_records_in_report_and_survives_retarget"),
  storageonly: ("A refusal says when only the reuse of storage forbids the step",
    "src/loopty/schedule/values.py", "def rename_schedule",
    "tests/test_value_vs_storage_deps.py", "test_storage_only_refusal_reports_reason_and_succeeds_after_rename"),
  minimal: ("The value dependences agree with a brute force count on random kernels",
    "src/loopty/schedule/values.py", "def minimal_order",
    "tests/test_value_vs_storage_deps.py", "test_minimal_order_matches_brute_force_on_random_kernels"),
  finals: ("A renaming that loses the final values of an argument is refused",
    "src/loopty/schedule/rewrites.py", "def renaming",
    "tests/test_value_vs_storage_deps.py", "test_rewrite_gate_refuses_buggy_rename_that_loses_parameter_final_values"),
  narrowhalo: ("An MPI halo that is too narrow is refused with the read",
    "src/loopty/verify/mpi_halo.py", "def check_mpi_halo_soundness",
    "tests/test_mpi_halo_soundness_992.py", "test_1d_stencil_narrow_halo_refused_with_witness_and_wide_halo_exact"),
  mpicarried: ("A dependence along the divided axis is refused for any halo",
    "src/loopty/verify/mpi_halo.py", "def check_mpi_halo_soundness",
    "tests/test_mpi_halo_soundness_992.py", "test_running_sum_along_divided_axis_refused_for_any_halo"),
  mpiunknown: ("With a subscript that is not affine the halo is undecided",
    "src/loopty/verify/mpi_halo.py", "def check_mpi_halo_soundness",
    "tests/test_mpi_halo_soundness_992.py", "test_non_affine_subscript_is_undecided_not_decided_and_supports_strict_waive"),
  l2contract: ("Lean certifies a window",
    "verified/Remap.lean", "theorem same_memory",
    "tests/test_proof_l2_certificates.py", "test_lean_certifies_contract_scalar_and_modulo"),
  l2rename: ("Lean certifies a renaming",
    "verified/Remap.lean", "theorem same_memory",
    "tests/test_proof_l2_certificates.py", "test_lean_certifies_rename_privatize_and_split"),
  l2batch: ("Lean certifies a batch",
    "verified/Batch.lean", "theorem same_memory",
    "tests/test_proof_l2_certificates.py", "test_lean_certifies_batch_symbolic_and_literal"),
  l2atomic: ("Lean certifies atomic updates in exact arithmetic",
    "src/loopty/schedule/certificate.py", "self.atomic",
    "tests/test_proof_l2_certificates.py", "test_lean_certifies_atomic_in_exact_arithmetic"),
  l2refuses: ("Lean refuses a window certificate with a clobber",
    "verified/Remap.lean", "theorem same_memory",
    "tests/test_proof_l2_certificates.py", "test_lean_refuses_tampered_contract_clobber"),
  rounding: ("A regrouped sum gets a bound on its rounding difference",
    "src/loopty/schedule/certificate.py", "class RoundingBound",
    "tests/test_certify_rounding_bounds.py", "test_certify_reports_proved_bound_for_reordered_sum_and_dot"),
  defaultc: ("The default C build falls back to Loopy when it cannot lower a kernel",
    "src/loopty/backends/c_cache.py", "class LIRCFallbackNeeded",
    "tests/test_presets_and_c_cache.py", "test_transparent_loopy_fallback_and_explicit_backend_opt_in"),
  lirrefuted: ("The default C build refuses a schedule with a refuted fact",
    "src/loopty/schedule/_compile_passes.py", "def compile",
    "tests/test_lir_transformed_schedule.py", "test_proof_gate_refuses_refuted_schedule_on_lir_path"),
  newreader: ("A changed loop bound in the default C text is refused",
    "src/loopty/verify/c_readback.py", "def verify_c_readback",
    "tests/test_proof_l3_c_readback.py", "test_tamper_02_altered_loop_upper_bound_refused"),
  lirsteps: ("A fission on the imperative form is refused for two kinds of conflict",
    "src/loopty/ir/lir_schedule.py", "def fission",
    "tests/test_lir_schedule.py", "test_fission_refuses_backward_and_waw_dependences"),
  halfwindow: ("The half precision template takes its window from the kernel",
    "src/loopty/backends/c_isa_simd.py", "def compile_c_bf16_flash_attention",
    "tests/test_c_bf16_flash_attention.py", "test_bf16_flash_attention_sliding_window_infers_window_size"),
  halfother: ("The same template refuses loops without the parts of attention",
    "src/loopty/verify/tcb_gate.py", "flash_attention",
    "tests/test_c_bf16_flash_attention.py", "test_bf16_flash_attention_refuses_non_attention_matching_loops"),
  wasmterm: ("WebAssembly: some patterns are recognized from the kernel, not from C text",
    "src/loopty/backends/wasm/recognize.py", "def ",
    "tests/test_wasm_zero_glue_kernels.py", "test_structured_wasm_lowering_invariant_to_operand_order_and_casts"),
  unrolled: ("An unrolled loop whose guard names only the outer loop is built",
    "src/loopty/schedule/_loop_passes.py", "def unroll",
    "tests/test_unrolled_loops.py", "test_unroll_with_outer_only_guard_on_inner_loop"),
)

#for (key, (claim, file, symbol, test-file, test)) in evidence {
  assert(read("/" + file).contains(symbol), message: key + ": " + symbol + " is not in " + file)
  assert(read("/" + test-file).contains("def " + test + "("), message: key + ": no " + test)
}

#let ev(..keys) = {
  let one(key) = {
    let n = evidence.keys().position(k => k == key) + 1
    link(label("ev-" + key), "E" + str(n))
  }
  [#h(0.15em)\[#keys.pos().map(one).join(", ")\]]
}

// The lines of a file from the one that holds `first` up to the one that holds `last`.
#let listing(path, first, last, lang: "python", keep-last: false) = {
  let lines = read(path).split("\n")
  let a = lines.position(line => line.contains(first))
  assert(a != none, message: first + " is not in " + path)
  let rest = lines.slice(a)
  let b = rest.position(line => line.contains(last))
  assert(b != none, message: last + " is not in " + path)
  raw(rest.slice(0, if keep-last { b + 1 } else { b }).join("\n").trim(at: end), lang: lang, block: true)
}

// }}}

#let issue(n) = link("https://github.com/xywei/loopty/issues/" + str(n), "#" + str(n))
#let Dep = math.op("Dep")
#let Upd = math.op("Upd")

#align(center)[
  #v(4mm)
  #text(size: 17pt, weight: "bold")[Checked schedules in Loopty]
  #v(1mm)
  #text(size: 11pt)[The Loopty maintainers]
  #v(0.5mm)
  #text(size: 9pt)[Technical report, draft. Loopty #version, commit #raw(commit)]
  #v(3mm)
]

#block(inset: (x: 8mm))[
  #set par(justify: true)
  #set text(size: 9.3pt)
  *Abstract.* Loopty is a Python library for numerical kernels. A kernel says what to
  compute. A separate schedule says in which order, on which hardware and in which memory.
  A schedule can be wrong without looking wrong: the program still runs, and returns other
  numbers. Loopty therefore checks the steps of a schedule before it generates code. A step
  that moves statement instances becomes a question about sets of integers, with the array
  sizes left open. The Integer Set Library, or a shortcut for simple cases, answers it. A step
  that fails is refused, usually
  with a counterexample: two statement instances, with numbers, that would run in the wrong
  order. Steps that rebuild expressions are checked less completely, and some of them rest on
  a reason that the caller gives. A checked schedule still has to become a program. Release
  0.18.0 does this for C with a new code generator of its own. We found legal schedules for which
  that program computes other numbers or writes outside its arrays, and it does not check the
  arrays it is called with. A newer group of steps works on the lowered code with weaker rules, and
  two of these steps accept wrong programs.
  This report says which steps are checked and by what, and gives each obligation as a
  formula. It says what has to be trusted, and lists the gaps we know. It does not discuss
  speed.
]

= The problem <sec-problem>

A fast version of a simple loop nest is often a different program. Loops are split, tiled,
skewed, exchanged and fused. Some run on threads, some in vector lanes, some on the axes of
a GPU. Arrays shrink to small windows. Each change can alter the result, and nothing in the
new program says so. A test at one size may pass, because the error needs a tile boundary,
an odd size, or two threads that meet.

Two old ideas help. The first is to keep the computation and the schedule apart, as Halide
does @halide. Then the author of a schedule cannot edit the formula by accident. The second
is to ask whether a new order is legal as a question about integer points @omega
@feautrier. An exact answer is possible when loop bounds and subscripts are affine.

Loopty joins the two in Python. This report covers one part of it, the checks on schedules.
We use four words with care.

- *Checked* means that a program looked at this instance: this kernel, this step.
- *Decided* means that a decision procedure answered the question for all sizes that the
  kernel allows. The answer is as good as that procedure and the code that asked it.
- *Tested* means that both versions ran on some inputs and agreed.
- *Proved* and *certified* mean that Lean accepted a proof @lean4.

No part of the Python code is proved. A checked step is evidence about one schedule. It is
not a theorem about Loopty.

*Before you rely on this.* The checks in @sec-casts to @sec-storage are about the schedule. They say
nothing about the code that is made from it. In release 0.18.0 the default C build, `compile()`, has
faults that these checks cannot see. After the legal steps `substitute` and `fuse(..., shift=k)` it can
make a wrong program. The older build, `compiled()`, gave the right program for the same schedules,
and checks its arguments at each call. @sec-builds compares the builds, and @sec-gaps lists the faults we
know. The steps on the lowered code have other, weaker checks (@sec-lirsteps).

*Evidence.* A mark such as#ev("example") points to a row of @tab-evidence. The row names a
file with the code and a test. The build of this document fails if one of them no longer
exists. @sec-how says which tests we ran for this draft.

= Kernel and schedule <sec-split>

A kernel is a Python function with typed arrays. It runs on NumPy as it is#ev("native").
Loopty also traces it into a list of statements. Each has its loops, a domain, a guard,
the cells it reads and the cell it writes. This is the kernel of our worked example:

#listing("/examples/stencil_skew.py", "@kernel", "def spike")

The type `Arr[Fin[nt], Fin[nx], Real]` says that `u` has `nt` rows of `nx` real numbers.
Both sizes are symbols. The type `Real` is approximate: a sum over it may be regrouped where
the author's step says so. A kernel can also ask for exact sums, and then such a step is
refused (@sec-exact).

A schedule is a value. `Schedule(jacobi, target="c")` runs the source order. Each method
returns a new schedule, or raises an error and leaves the old one as it was#ev("intact"). For
a failed check the error is usually an `IllegalCast`. So a schedule is a list of steps, and
each step had its check when it was added. @tab-steps says which check.

Most steps are of two kinds, and they are checked in two ways.

+ A *cast* keeps the statements and moves their instances. It splits, tiles, skews, reorders
  or fuses loops, or puts them on hardware. @sec-casts has its obligations.
+ A *rewrite* makes another kernel: a sum written out as a loop, a batch, a new layout. It
  has to hand in a record of where each new statement comes from. @sec-rewrites says what is
  checked of it.

Steps that only change where values are stored are in @sec-storage. A third, newer kind works on
the code after lowering and has weaker checks. @sec-lirsteps is about it.

= Instances, time and dependences <sec-model>

Let $p$ be the vector of sizes. A kernel has statements $S_1, dots, S_m$. Statement $S_s$ has
a domain $D_s (p) subset ZZ^(d_s)$, the points of its loops where it runs. An *instance* is a
pair $(s, x)$ with $x in D_s (p)$. The set of all instances is $I(p)$. A sum inside a
statement is part of one instance, and the cells of its terms count as reads of it.

An instance $a$ reads the cells $R(a)$ and writes the cells $W(a)$. In the source order,
$a prec b$ says that $a$ runs before $b$. Loopty writes this order in the usual way, as the
lexicographic order of time vectors that alternate statement positions and loop
counters @feautrier.

Two instances conflict when they touch one cell and one of them writes it:
$ "conflict"(a, b) <==> (W(a) inter W(b)) union (W(a) inter R(b)) union (R(a) inter W(b)) != emptyset. $
The *dependences* are the conflicting pairs in source order, without pairs of updates:
$ Dep(p) = {(a, b) in I(p)^2 : a prec b, "conflict"(a, b)} without Upd(p). $ <eq-dep>
Here $Upd(p)$ holds the pairs of commuting updates of one cell. Both updates must use the same
operator#ev("mixedops"). They are two sums (`+=` or `-=`), where the numbers are integers or the
sum may be regrouped, two updates by `min`, two by `max`, or two by `|=`. Such updates may change
places. A sum and a `max` on one cell may not, and form a dependence. @sec-exact treats the
updates apart.

Each step of a schedule adds a map $M_k$ from old loop coordinates to new ones. After $k$
steps an instance of the source stands at
$ rho_k = M_k compose dots.c compose M_1. $
A time map $Theta_k$ sends the new coordinates to time vectors. It contains the loops in
their new nesting. *A loop that runs in parallel is left out of
$Theta_k$*#ev("unordered"). Two instances that differ only in a parallel loop then have equal
times. That is what makes parallel loops part of the same check.

Some arrays have a private copy for each thread, lane, work item or work group. Two instances
that use different copies do not touch the same memory. So a pair that conflicts only because
a slot is used again is dropped where the two instances have different copies. A pair in which
a value is stored and then read always stays: the read has to be on the copy that holds the
value.

*Where the sets come from.* The domains and subscripts come from the trace of the Python
function. Loopty computes the dependences in two modules and compares the results#ev("deps"). Where
they differ, it checks against the union. If the second module cannot answer, the first one
is used alone, and the fact says so. A subscript that is not affine, such as
`x[col[i]]`, has no exact set. It is then taken to touch any cell of the array. This adds
dependences, so it can refuse a legal step. It does not accept an illegal one for that
reason. Sizes may occur in subscripts#ev("sizedep").

*Values and storage.* A dependence can be there for one of two reasons. A *value dependence* goes
from the write of a value to a read of that value. A *storage dependence* is only there because a
cell is used again. The casts check both, since the program uses the storage as it is written. When
only storage dependences forbid a step, the message says so and names the array. The step `rename`
gives the array new cells, and the refused step can then be tried again#ev("storageonly").
`minimal_order()` prints the two kinds apart. A test compares the value dependences with a brute
force count on random kernels#ev("minimal").

If the kernel declares that the entries of `col` are distinct, isl may use that.

Two assumptions are built in. Different array arguments are taken not to overlap. Whoever
calls the kernel has to see to that. And both computations of the dependences read the same
trace, so a fault in the trace is not seen by comparing them.

= Checks on casts <sec-casts>

Every cast passes through one function, `_commit` in `src/loopty/schedule/_commit_passes.py`. It
asks the questions below: first the bijection, then the order, then work items, host loops and
updates. The first two answers become *facts* with a status, and the schedule keeps them. So do
a barrier that was found and a change of the exactness class. The other checks leave a fact
only when they refuse.

== Nothing is lost, nothing runs twice

The step map must be a bijection on the instances. It is defined everywhere, single valued,
and injective:
$ forall p, forall a in I_k (p): |M_(k+1)(a)| = 1, quad
  forall a != b in I_k (p): M_(k+1)(a) inter M_(k+1)(b) = emptyset. $ <eq-bij>
Here $M(a)$ is the set of images of $a$, and $I_k$ is the image of $I$ after $k$ steps. Isl
answers with the sizes as parameters. For a step that moves nothing, such as a change of the nesting
of loops, the question is skipped. A map that sends two instances to one place is refused
with the two instances#ev("collapse"). A map that misses one is refused as
well#ev("misses").

For most steps Loopty builds the map itself. A split by $f$ is
$i |-> (floor(i \/ f), i mod f)$, and a skew is $(t, i) |-> (t, i + c t)$. The user can also
give a map, as text for `affine` or as expressions for `tile_image`. All are asked the same
question. The check does not trust the step that made the map.

== Every dependence runs forward

$ forall p, forall (a, b) in Dep(p), a != b: quad
  Theta_(k+1)(rho_(k+1)(a)) <_"lex" Theta_(k+1)(rho_(k+1)(b)). $ <eq-mono>
The order must be strict. If the two times are equal, the pair would run at the same time, and
the step is refused. Isl computes the pairs in @eq-dep that violate @eq-mono. If there are
none, the step is decided. If there are some, it samples one pair with its sizes. This is the
witness#ev("monotone"). For an array with private copies, $Dep(p)$ is reduced as described in
@sec-model.

Two points matter in practice. The dependences are always those of the source kernel, and
$rho_(k+1)$ is the composed map. So the last step is compared with the kernel the author
wrote, not with the step before it. And a map that differs from statement to statement is one
relation on all instances, so statements are checked against each other#ev("permap"). A
fusion is such a map: each statement gets its own shift. If a fusion is refused, Loopty
searches for the smallest shift that passes and names it in the message#ev("fuse").

*Why these two are enough.* This is about the schedule, not about the generated code. Suppose @eq-bij and
@eq-mono hold. The new program runs the same
finite list of instances in another order, and each conflicting pair outside $Upd(p)$ keeps its
order. Assume that $Upd(p)$ is empty; @sec-exact treats updates. Then
each read sees the same write, so each instance computes the same value, and the memory ends
up the same. This holds bit by bit in floating point, as long as the compiler evaluates each
expression in the same way. The argument is classical. It is proved in Lean for lists of
events, as `same_memory` in `verified/Reorder.lean`. The step from Loopty's isl sets to those
events is not proved (@sec-lean).

== Threads and vector lanes on the host

For a loop $ell$ on threads or in lanes, @eq-mono already excludes a dependence between two
iterations. A second check looks at the loop itself:
$ forall (a, b) in Dep(p) union Upd(p): quad
  "same entry of" ell ==> ell(rho(a)) = ell(rho(b)). $ <eq-host>
Here "same entry" means that the outer loops around $ell$ have the same values. An array that
lives inside the loop body gets a copy for each thread. For it only the pairs that carry a
value from a write to a read are asked. An
update may cross iterations if its array is marked `atomic` and the loop is on threads. The
loop of a sum is not a loop of the statement, and running it on threads is
refused#ev("threads").

== Work items on a device

OpenCL and CUDA launch a grid. Global memory gives no order between two work items inside one
kernel launch, unless the code synchronizes. So time order alone is not enough. For each axis
$g$ of the grid, let $w_g$ be the position on it. Then
$ forall (a, b) in Dep(p), forall g: quad w_g (rho(a)) = w_g (rho(b)). $ <eq-item>
Dependent instances must be on one work item#ev("items"). The position is counted from where
the code generator starts the loop, not from zero.

There are two exceptions. The first is an array with a copy for each work item, where reuse of a
slot by different items is harmless. The second is a scratch array in the local memory of a
work group. Two items of one group may exchange data through it if they do so in different
statements, and if there is a barrier between the write and the read that all items of the
group reach. Isl
cannot say that. A separate check walks through the instruction order that Loopy produces,
finds the barrier for each such pair, and refuses if there is none#ev("fence"). This is a
check on Loopy's order of instructions. It is not a check of the OpenCL text, and not of the
driver.

== Updates and exact sums <sec-exact>

The pairs in $Upd(p)$ may run in either order, but not at the same time unless the update is
atomic:
$ forall (a, b) in Upd(p): quad "concurrent"(rho(a), rho(b)) ==> "the array is atomic". $
Two updates of one cell that would meet are refused with the pair, and accepted once the
array is marked#ev("atomic"). If updates of floating
point numbers change places, the result may round differently. Loopty then lowers the
*exactness class* of the array to `reassoc`, and later comparisons with the native run use
that class.

An author can declare a sum exact. A step that would regroup it is refused. This covers a
tree sum#ev("tree") and a parallel piece of a sum#ev("exact"). Splitting the loop of a sum and
keeping the pieces in order changes nothing, and is accepted#ev("splitsum").

The class `reassoc` says that the result may differ by rounding. It does not say by how much. For some
sums `certify()` gives a bound (@sec-lean).

= Checks on rewrites <sec-rewrites>

A rewrite builds a new kernel, so it can go wrong in more ways. In version 0.15.0 four faults
of this kind returned wrong numbers without a message (#issue(729) to #issue(732)). One moved
a sum past a statement that overwrote its input. One took the new real part of a complex
number to compute the imaginary part. Casts had a dependence check, but nothing forced a
rewrite to use one.

Now one module makes kernels from kernels, `src/loopty/schedule/rewrites.py`. It has two
functions. `derived` is for a kernel that computes something else, see the end of this
section. All other rewrites use `rewritten`, which needs a record. For each new statement the record names
one or more *origins*: an old statement, an affine map $o$ from new loops to old ones, and a
*law* that says why the expression is the same. The record also names what was added, removed
or stored elsewhere. Without evidence no kernel is made#ev("noevidence"). A test reads the
source of the packages `loopty.schedule` and `loopty.derive` and fails if another module
builds one#ev("onlyway").

Let $I'$ be the new instances and $o: I' -> I$ the origin map. Four things are checked.

*Coverage.* Every old instance that is not justified as removed runs exactly once, for all sizes
that the kernel takes:
$ o "is injective on each part", quad
  union.sq.big_j o(I'_j) = I without "Removed". $ <eq-cover>
Here $j$ counts the new statements. A lost instance is refused#ev("lost"), and so is one that
runs twice#ev("twice"). A batch runs each instance once for each member of the batch. When a
sum is written out as a loop, each of its terms has to be added exactly once. An old statement
may be removed only if its array belongs to the kernel itself and the new kernel no longer has
it.

*Order.* A conflict in the new kernel must be one that the old kernel had, in the same
direction:
$ forall (a', b') in Dep': quad o(a') prec o(b') "or" o(a') = o(b'). $ <eq-order>
The conflicts $Dep'$ are those through arrays that both kernels have. In the second case one old
instance became several. Then all its reads must come before its write, and it may write a cell
only once.
Two statements that share a cell cannot be swapped#ev("swap"). Values that are added by the
rewrite must be stored before they are read.

*Value flow.* Where an array was contracted to fewer cells, each read must see the write it
saw before:
$ forall r': quad o("last write before" r' "in the new kernel")
  = "last write before" o(r') "in the old kernel". $ <eq-flow>
Two values that are both still needed may not share a cell#ev("share"). The same is asked of an array
that was renamed. An array of the caller must also end with the same final values#ev("finals").

*Law.* An expression that changed needs a reason#ev("law"). The laws are:

#table(
  columns: (auto, 1fr, 1fr),
  table.hline(),
  table.header([*Law*], [*Meaning*], [*What the record check does*]),
  table.hline(stroke: 0.4pt),
  [`same`], [the old expression in the new loops], [compares the two expressions],
  [`integer`], [steps of an integer sum in another order], [compares the terms, allows the order],
  [`reassociated`], [steps of a sum that may be regrouped], [compares the terms, refuses an exact sum],
  [`decided`], [another expression, shown equal by a named method], [*trusts the caller for the equality*],
  [`bounded`], [another value within a named bound], [*trusts the caller for the bound*],
  table.hline(),
)

The last two rows are the weak point. For `decided` and `bounded` the function `lawful`
checks only that the new expression reads no contracted array. If the changed statement is a
step of a written-out sum, the check that every term is there is skipped too. The equality itself comes from
somewhere else: a polynomial identity decided by Lanky, or a comparison on drawn inputs. The
record keeps its name and status. A caller that gives a false reason is not caught here.

At the end Loopty checks that the new kernel is well formed and that none of its facts is
refuted.

*Kernels that compute something else.* Quantization, sparsification and some derivation steps do
not keep the values, so @eq-cover to @eq-flow do not apply. They use `derived`. It
does only the final check, and the new kernel says what it was derived from. That is a label,
not a check of the result. A step may add checks of its own, see `quantize` in @tab-steps.

= Checks on storage <sec-storage>

A *window* keeps only the cells of an array that are still needed. The step `contract` maps
each cell $c$ to a slot $sigma(c)$, for example $j |-> j mod 3$. Two things must hold.

*Definedness.* Each read sees a value that the program stored, not the zeros the array
started with#ev("zeros").

*No clobber.* Let $r$ read the value that $w$ stored, and let $c_w$ be the cell that $w$ writes. No write to the same slot may come
between them:
$ forall (w, r), exists.not w': quad sigma(c_(w')) = sigma(c_w), quad c_(w') != c_w, quad
  w "before" w' "before" r "in the new order". $ <eq-clobber>
If a cell is written more than once, $w$ is the last write before $r$ in the source order, and
another write of the same cell between the two counts as an overwrite too.
The witness has three instances: the reader, the writer and the instance that overwrote the
value. The test for a window that is too small gives this message, with file positions left
out#ev("window"):

#block(inset: (left: 6mm, right: 6mm))[
  _`rhs[i] = -(f[i + 1] - f[i - 1]) / 2` at i=14 reads f[13], which
  `f[j] = 0.5 * u[j] * u[j]` at j=13 stored in slot 1, after the same statement at j=15
  stored f[15] there (at n=16, as hinted)_
]

It then names the smallest window that works. After a window, later casts must also keep the
order of its slots. Those pairs are added to $Dep$#ev("slots").

The step `substitute` stores nothing and computes the value where it is read. Its producer
must reach the read unchanged, so nothing may write an input of the producer in
between#ev("subst"). The step `alias_scratchpads` lets two scratch arrays share memory when
they are never live together.

= Which step has which check <sec-table>

@tab-steps lists the main steps, and `docs/lean-meaning.md` lists all but
`distribute_mpi`, which wraps a finished schedule. The last column says what Lean can do with a schedule that
has such a step. It is from the table on that page, which a test compares with
the code#ev("table"). *Certified* there means that a rule exists. Lean has to be installed and
asked. *Tested* means that no rule exists, and that the step is compared by running. For most
steps these are random kernels, before and after the step. Steps that change the values have
their own comparisons within a bound.

#figure(
  caption: [Steps, obligations and Lean support. All steps also check exactness where they
    reorder a sum.],
  text(size: 8.4pt, table(
    columns: (1.55fr, 1.6fr, 0.75fr),
    align: left,
    table.hline(),
    table.header([*Step*], [*Obligation*], [*Lean*]),
    table.hline(stroke: 0.4pt),
    [`split`, `tile`, `skew`, `affine`, `tile_image`], [@eq-bij, @eq-mono], [certified],
    [`interchange`, `reorder`, `prioritize`], [@eq-mono], [certified],
    [`fuse`], [@eq-bij, @eq-mono, one map for each statement], [certified],
    [`parallel`, `simd`], [@eq-mono, @eq-host], [certified],
    [`vectorize`], [@eq-bij, @eq-mono, @eq-host], [certified],
    [`unroll`], [@eq-bij, @eq-mono; the order stays], [certified],
    [`on_groups`, `on_items`], [@eq-mono, @eq-item, fences for scratch], [certified, without barriers],
    [`parallel_for`], [@eq-bij, @eq-mono, @eq-item], [certified, unless the launch chooses the size],
    [`tag`], [@eq-mono, and @eq-host or @eq-item by the tag], [certified],
    [`fuse_stages`], [those of `fuse` and `contract`], [certified, with exceptions],
    [`auto_tile`], [those of the steps it takes], [certified, unless it packs],
    [`with_host_isa`, `retarget`], [no instance moves; the steps are replayed], [certified],
    [`assume`], [none; the condition is checked at each call], [a premise],
    [`atomic`], [exactness, concurrent updates], [certified, exact arithmetic],
    [`realize`, `split_reduce`, `parallel_reduce`], [exactness, concurrent updates], [tested],
    [`batch`], [@eq-cover, @eq-order, for each member of the batch], [certified],
    [`rename`], [@eq-cover, @eq-order, @eq-flow, final values], [certified],
    [`expand_reduction`], [@eq-cover, @eq-order], [certified; exact arithmetic if regrouped],
    [`tile_waterfall`], [@eq-cover, @eq-order, @eq-flow, law `same`], [tested],
    [`fold_symmetric`, `split_complex`], [@eq-cover, @eq-order; the values rest on the law `decided`], [tested],
    [`ring_buffer`], [as above for its copy step, then those of `contract`], [tested],
    [`quantize_storage`], [@eq-cover, @eq-order; the values rest on the law `bounded`], [tested],
    [`cache_private`, `cache_local`], [@eq-cover, @eq-order, @eq-flow for the copy], [tested],
    [`contract`], [definedness, @eq-clobber], [certified],
    [`alias_scratchpads`, `substitute`], [live ranges; unchanged inputs], [tested],
    [`rewrite`], [record check with the law `decided`; with `into=` only `derived`], [tested],
    [`quantize`], [`derived`; dense domains, no overflow of the integer sum, an error bound], [tested],
    [`sparsify_table`], [`derived`; compared within a bound], [tested],
    [`fission`, `stage_gather`, `hoist_invariant`, `chunk_ragged`, `parallelize_disjoint`],
      [rules on the code, without isl (@sec-lirsteps)], [tested],
    [`mma_tile`, `swizzle_local`, `warp_specialize`], [the gate of @sec-gate for `mma_tile`; needs a CUDA device to run], [not covered],
    table.hline(),
  )),
) <tab-steps>

== Steps on the lowered code <sec-lirsteps>

Loopty has a second form of a program, an imperative one with loops, conditions, loads and stores. The
source calls it LIR. The default C build goes through it (@sec-builds). Kernels that the affine model
cannot describe, for example with a `while` loop or with rows of different lengths, start there.

Some steps work on this form: `fission`, `stage_gather`, `hoist_invariant`, `chunk_ragged`,
`parallelize_disjoint` and `optimize_lir`. They do not pass through `_commit` or `rewritten`, and isl is
not asked. Each has its own rule in `src/loopty/ir/lir_schedule.py`, which compares names and
subscripts in the code. `fission`, for example, looks for a value that the second part stores and the
first part reads, and for an array that both store in#ev("lirsteps"). The record of such a step says
`structural-checked`. `parallelize_disjoint` refuses an indirect store, unless the caller hands in a
contract or a waiver. The contract says that no two iterations store in one cell. Nothing checks that.

These rules are weaker than the checks on casts, and two of them accept wrong programs. We give the cases
in @sec-gaps. After `optimize_lir` or another of these steps, a schedule stays in this form. Its later
steps, `fuse` among them, then use these rules too, under the same name. The build of such a schedule
does not look at the facts of the kernel, and it ignores a request for a certificate or for reading back.

== Code around the schedule <sec-around>

Some parts of the repository are near this path and not on it.

- *MPI.* `distribute_mpi` wraps a finished schedule, and runs its kernel on the part of the data that
  each rank has. When it is called, isl compares the reads and writes of the kernel with the
  declared halo, for all sizes. A read beyond the halo is refused with the instance and the
  cell#ev("narrowhalo"). A dependence along the divided axis is refused for any
  halo#ev("mpicarried"). If a subscript is not affine, the answer is undecided and gives a warning, or a
  refusal in strict mode#ev("mpiunknown"). Before a run, isl also checks for the given sizes that the
  ranks share the index range without gaps and overlaps, and that the halo is sent and received. One
  thing is not looked at. Each rank runs the kernel with its own loop counter and its own size. A kernel
  that uses the counter or the size as a number then computes something else (@sec-gaps).
- *Search.* `loopty.perf.evolve` proposes steps, and takes them through the methods of @tab-steps.
  `loopty.perf.rsi_loop` proposes other expressions. It checks them by running, and with a proof of
  equality from an e-graph. `loopty.derive.egraph_opt` makes a kernel from such expressions. It hands in
  a record with the law `decided` or falls back to `derived`, so @sec-rewrites says what that is worth.
- *Libraries.* `Schedule` can also be built into a library of C or WebAssembly code ahead of time. The
  steps before that are checked as here. We did not look at what such a library checks when it is
  called.

= A worked example <sec-example>

The kernel of @sec-split averages neighbours in space and steps forward in time. Everything
below is in `examples/stencil_skew.py`, which the tests run.

*Dependences.* Instance $(t, i)$ writes `u[t+1, i]`. Instances $(t+1, i-1)$ and $(t+1, i+1)$
read it. So the distance vectors are $(1, 1)$ and $(1, -1)$.

*A tiling that is wrong.* We ask for tiles of eight by eight in $(t, i)$:

#listing("/examples/stencil_skew.py", "schedule = Schedule(jacobi", "except IllegalCast")

Without the constant statement positions, the new time vector is
$ Theta(rho(t, i)) = (floor(t \/ 8), floor(i \/ 8), t mod 8, i mod 8). $
Take the writer $(0, 8)$ and the reader $(1, 7)$. Their distance is $(1, -1)$. The times are
$(0, 1, 0, 0)$ and $(0, 0, 1, 7)$. The second entry of the reader is smaller, so the reader
runs first, and @eq-mono fails. This is the pair that isl returns. The transcript is copied
from `examples/README.md`, which CI compares with a new run:

#listing("/examples/README.md", "Schedule(jacobi).tile(jacobi.t, jacobi.i, 8, 8) ->", "  witness: u[t + 1, i]", lang: none)

The message has five parts: the step, the two instances by their text and line, the cell they
share, the sizes, and a hint. The sizes 16 are hints from the call. The question itself was
asked for all sizes. Without the hint isl returns the same pair at `nt=3, nx=10`, the sizes
of its choice. The same data is there for programs, as `witness` and `fact` on the
exception#ev("example").

*The repair.* A skew replaces $i$ by $i' = i + t$. The distances become $(1, 2)$ and $(1, 0)$.
No entry is negative, so rectangular tiles are legal:

#listing("/examples/stencil_skew.py", "def skewed()", "#: What ``loopty run``")

For the pair above, the writer moves to $(0, 8)$ and the reader to $(1, 8)$. Both are in tile
$(0, 1)$, and the writer runs first. @fig-tiles shows both tilings. Loopty prints four decided
facts, two for each step#ev("skewed"):

#listing("/examples/README.md", "accepted: Schedule(jacobi, target='c')", "  u: difference", lang: none)

#let grid-panel(skew, caption) = {
  let c = 5.2mm
  let nt = 4
  let ni = 14
  // points (t, i) near the tile boundary, i from 2 to 13; tiles are 8 wide in i
  box(width: ni * c, height: (nt + 1.8) * c, {
    let px(t, i) = (// time grows upwards, and the labels are above the points
      (i - 1 + (if skew { t } else { 0 })) * c - 0.5 * c, (nt - t) * c + 0.1 * c)
    // tile boundary between 7 and 8 of the new coordinate
    let x = (7.5 - 1) * c - 0.5 * c
    place(rect(width: x, height: (nt + 0.5) * c, fill: rgb("#eef3f8"), stroke: none))
    place(dx: x, rect(width: ni * c - x, height: (nt + 0.5) * c, fill: rgb("#fbf3e6"), stroke: none))
    place(line(start: (x, 0mm), end: (x, (nt + 0.5) * c), stroke: 0.7pt))
    for t in range(nt) {
      for i in range(2, 11) {
        let (a, b) = px(t, i)
        place(dx: a - 0.7mm, dy: b - 0.7mm, circle(radius: 0.7mm, fill: luma(150), stroke: none))
      }
    }
    let (ax, ay) = px(0, 8)
    let (bx, by) = px(1, 7)
    let color = if skew { rgb("#1d6b3a") } else { rgb("#a32121") }
    place(line(start: (ax, ay), end: (bx, by), stroke: 1.1pt + color))
    place(dx: ax - 1.1mm, dy: ay - 1.1mm, circle(radius: 1.1mm, fill: color, stroke: none))
    place(dx: bx - 1.1mm, dy: by - 1.1mm, circle(radius: 1.1mm, fill: white, stroke: 1.1pt + color))
    place(dx: 0.8mm, dy: 0.6mm, text(size: 7.5pt)[tile 0])
    place(dx: x + 0.8mm, dy: 0.6mm, text(size: 7.5pt)[tile 1])
    place(dy: (nt + 0.5) * c + 1.2mm, box(width: ni * c, align(center, text(size: 8pt, caption))))
  })
}

#figure(
  stack(dir: ltr, spacing: 8mm,
    grid-panel(false, [tiles in $i$: the pair crosses back]),
    grid-panel(true, [tiles in $i + t$: the pair stays in tile 1])),
  caption: [The writer $(0, 8)$, filled, and the reader $(1, 7)$, open. Time goes up. Tile 0
    runs before tile 1. Left: the reader is in the tile that runs first. Right: after the
    skew both are in one tile, and time orders them.],
) <fig-tiles>

*After the check.* The schedule is lowered to C, compiled and run. The result is compared with
the native run of the kernel, and the difference is zero here#ev("native"). That line has the
status `tested`. The C text can also be read back (@sec-readback). For this schedule both readers
accepted their text when we ran them for this report, and Lean certified the two steps.

Other steps on the same kernel go both ways. `parallel(jacobi.t)` fails, since time carries the
dependences. `parallel(jacobi.i)` on host threads is accepted, since both distances have
$1$ in $t$. On a device the same loop is refused inside one launch, by @eq-item: a work item
would read what its neighbour wrote, with nothing to order them#ev("items").

= When the answer is "I do not know" <sec-undecided>

A check has three outcomes: it holds, it fails, or it was not settled. There are three common
reasons for the last one. The question is not affine. The solver ran out of its budget. Or
nobody was asked.

Isl can need exponential time. The two questions of a cast, @eq-bij and @eq-mono, therefore have
a quota of operations, 1,500,000 by default. The oracle returns "unproved" when the quota runs
out, and does not call the statement false#ev("quota"). For a step of a schedule, anything but a
clear yes is a refusal. A step is never accepted because the solver gave up. The fact of such a
refusal is `undecided`, with the time limit as its cause.
The message names the quota and how to raise it#ev("quotacast", "quotaorder"). The record check of
a rewrite asks isl directly, without this quota.

A kernel also has facts of its own, for example that its reads are in bounds. In the code a *claim*,
which anyone can write down, has another type than a *decided fact*, which only an oracle can make. The
places that rest on a fact take the second and refuse the first#ev("claims"). An undecided fact keeps
its reason: not affine, a time limit, an exception, or no solver.

If a fact is undecided, the build goes on and warns once, with the line and the cause#ev("warn"). In
strict mode, `LOOPTY_STRICT=1` or `strict_soundness=True`, such a build is refused until the author waives
the fact by name and gives a reason#ev("strict"). The schedule keeps the waiver with its
reason#ev("waiver"). *Strict mode is off by default.* An access that the call itself checks is an
exception: `compiled()` neither warns of it nor refuses it. In strict mode `compile()` falls back to
`compiled()` for such a kernel, so that the call has the check. The warning of release 0.18.0 still says
that "loopty 0.17 refuses such a build". It does not.

What a *refuted* fact does depends on the build. Take `y[i] = x[i]` for $i < n$, where $x$ has $n$ cells
and $y$ has $m$. Isl refutes that the store is in bounds, since $m$ can be smaller than $n$. `compile()`
refuses this kernel. `compiled()` builds it, in strict mode too, and checks the access at each call.
`compile_c()`, which also returns a function to call, only warns. With $n = 6$ and $m = 3$ that call wrote
three cells behind $y$.
In strict mode `compile_c()` refuses. All three refused `y[i] = x[i + 3]` with $n$ cells in both arrays.

A waiver is stronger than its name suggests. It is meant for undecided facts, but the author can also
waive one that isl has refuted. We waived an access that isl had shown to be out of bounds. The default
C build then compiled the kernel, and the call read behind the array. `compiled()` still refused it.

What happens to an undecided access when the kernel is called depends on how it was built. A kernel from
`compiled()` checks it at each call, for the arrays it gets#ev("callchecks"). The default C build does
not (@sec-builds).

A refused step has a witness when isl gave one, or when a native run on the example inputs
found one#ev("witness"). A refusal without numbers is possible. It then says why. For a
subscript that is not affine, the pair from isl may only be a possible conflict: the two
instances could share a cell, and with the real data they may not.

= What has to be trusted <sec-trust>

"Checked" is only as good as the code between the question and the machine. @tab-trust lists
that code. The first two rows and the row on compilers matter for every schedule. Of the two rows on
code generation, one applies (@sec-builds).

#figure(
  caption: [The trusted base, and what guards each part.],
  text(size: 8.6pt, table(
    columns: (1fr, 1.45fr, 1.45fr),
    align: left,
    table.hline(),
    table.header([*Part*], [*What a fault would do*], [*What guards it*]),
    table.hline(stroke: 0.4pt),
    [Trace and access sets], [a missed read or write hides a dependence, from isl and from Lean],
      [two computations that share the trace; random kernels; definitions of library kernels],
    [isl, Loopty's fast paths, the verdict cache on disk], [a wrong "yes" for a step],
      [tests; Lean for the steps it certifies, if asked],
    [Loopty's own C path: lowering, optimizer, printer, the library cache on disk],
      [code that does something else than the checked schedule],
      [comparison with the native run in some tests; the new reader guards the printer only],
    [Loopy: lowering and instruction order, for `compiled()`, OpenCL and CUDA],
      [code that runs another order than the checked one],
      [comparison with the native run; for plain C the older reader, if asked],
    [C, OpenCL, CUDA compilers, drivers, hardware], [a miscompiled kernel],
      [some known faults are listed in `docs/compiler-faults.md`; tests],
    [Rules for steps on the lowered code (@sec-lirsteps)], [a wrong step is accepted], [tests],
    [Contracts and waivers], [a false reason is believed], [nothing; the record keeps the reason],
    [Templates], [code for another kernel than the given one], [the gate of @sec-gate],
    [Laws `decided` and `bounded`], [a wrong expression in a rewrite], [the named method; random kernels],
    [Lean's kernel, the C reader, the certificate writer], [a wrong certificate or acceptance],
      [only for what uses them; tests with planted changes],
    table.hline(),
  )),
) <tab-trust>

*Isl and its shortcuts.* Isl is the decision procedure @isl. Many questions never reach it.
Loopty has fast paths for simple shapes in `src/loopty/verify/isl_fastpaths.py`, and it keeps
isl's verdicts on disk between runs. Both are part of the trusted base. A wrong entry in the
cache would be believed.

*Loopy.* Where Loopy lowers the scheduled kernel @loopy, that the code has this schedule is a separate
claim. Loopy has its own dependence rules and barrier insertion. Loopty reads the instruction order it
produces for the fences of @sec-casts, but does not prove that the text matches. In one place Loopty
edits the generated loops itself. A `while_bounded` loop runs to a fixed bound in the schedule, with a
flag that turns the later steps off. The code generator adds an early exit, and finds the place by the
name of that flag.

*The compiler.* Compilers have faults, and Loopty has met some. For one, a GCC pass that
splits loops returned wrong numbers for a correct C program (#issue(777)). The builds through Loopy
look for the known cases and pass a flag that avoids them. The default C build of 0.18.0 does not pass
that flag. We did not hit the fault there with three kernels of the kind that had it. Nobody can know
the other faults.

== Two ways to a C program <sec-builds>

Release 0.18.0 has two paths from a checked schedule to C, and they do not guard the same things.

- `compiled()` lowers the schedule with Loopy, as before. OpenCL and CUDA always go this way. So does
  `compile_c()` by default, but its call checks less than that of `compiled()`: shapes, element types and
  read-only outputs, not overlap, and no access that isl refuted or could not decide.
- `compile()` is the new default. It lowers the schedule to Loopty's own LIR, simplifies that, prints C
  and keeps the built library on disk. Loopy is not used. If the lowering cannot take the kernel, the
  build falls back to `compiled()`#ev("defaultc").

Both refuse a schedule that has a refuted fact about its steps#ev("lirrefuted"). For refuted bounds see
@sec-undecided. @tab-builds has the differences.

#figure(
  caption: [The two C builds in release 0.18.0. We tried the rows on calls with small kernels.],
  text(size: 8.6pt, table(
    columns: (1.5fr, 1fr, 1.2fr),
    align: left,
    table.hline(),
    table.header([], [*`compiled()`*], [*`compile()`, default path*]),
    table.hline(stroke: 0.4pt),
    [Shapes of the arguments], [checked at each call], [*not checked*],
    [Overlap of an output with another array], [refused at the call], [*not checked*],
    [An output that is read-only], [refused at the call], [*written*],
    [Input numbers of another type], [refused at the call],
      [converted in silence; `Int` cuts off fractions],
    [Large scratch arrays], [work], [*on the stack*; $10^7$ numbers crashed the program],
    [Index arrays declared as `Fin[m]`], [checked at the call], [checked at the call],
    [An access that isl could not decide], [checked at the call], [*not checked*; the build warns, or falls back in strict mode],
    [`assume(...)`], [checked at each call], [the build is refused],
    [C text compared, if asked], [with the schedule], [with the LIR],
    [Flag against the known GCC fault], [passed], [*not passed*],
    [Random kernels in the test suite], [with and without steps], [without steps only],
    [Library kernels in the test suite], [yes], [no],
    table.hline(),
  )),
) <tab-builds>

The rows on arguments matter. A kernel from `compile()` takes an array that is too short without a
word, and then reads or writes outside it. In our trial it wrote into the memory behind the array.

The fallback gives no message either. The type of the result shows it: `CachedLIRCKernel` is the new
path, `Compiled` and `PolymorphicCompiled` are Loopy. Requests are lost on the way. We called
`compile(verify_readback="strict", certify=True)` on a kernel with a generic number type. It fell back,
and nothing was read back or certified, and nothing said so. Compiler flags are dropped in the same way.
With `backend="lir"` there is no fallback,
and the build raises an error.

== Templates and the default-deny gate <sec-gate>

Some targets use code that no generator writes: a hand-written template for attention, for a
matrix product on tensor cores, or for integer dot products. The template computes one thing.
If a user passes a kernel with another mask or guard, the template would drop it without a
word.

The function `verify_template_domain_contract` in `src/loopty/verify/tcb_gate.py` stands in
front of such templates. It denies by default. It looks at the domain $D$ of each statement,
sum and array, and accepts only if isl shows that $D$ is equal to one of three shapes, and
that the template supports this shape:
$ D = product_k [0, n_k), quad
  D = {j <= i}, quad
  D = {i - W < j <= i}, $ <eq-gate>
each inside its box#ev("gatetakes"). A strict triangle, an even-odd mask, a guard, a condition
inside a sum, or a union of domains is refused with the constraint that was not
recognized#ev("gatedenies"). There is no "close enough".

The gate has a clear limit: *it compares domains, and only for some templates arithmetic*. A kernel with
a box domain passes the domain check, whatever it computes. The CUDA emitters for attention also match
the statements of the kernel against the formula of the template, and refuse another
one#ev("cudamatch"). The C template for half-precision attention, `compile_c_bf16_flash_attention`,
now looks for the parts of attention: a dot product, an exponential, a normalization and a weighted sum.
A kernel without them is refused#ev("halfother"). But it does not compare the formula. It accepted four
kernels that have all the parts and compute something else than the template. We give them in @sec-gaps.

The certificate object that the gate returns has a field `verified`, which is always true, and a newer
field `body_verified`. It was true for those four kernels. What protects the caller is the exception, not
the fields.

= Lean, and reading the code back <sec-lean>

Lean is optional. Without it, everything above works, and nothing is certified#ev("nolean").

*Certificates.* `schedule.certify()` asks Lean about a finished schedule. Loopty writes the
old and the new program, the map between their instances and its inverse, and for each pair of
statements that share an array the loops that keep their order. Isl proposes these. Lean's
`omega` tactic then proves linear statements about integers, with the sizes left open. The
theorem `Certificate.same_memory` in `verified/Certificate.lean` says that they are enough:

#listing("/docs/lean-meaning.md", "theorem same_memory {e : Env}", "```", lang: none)

In words: for all sizes that the assumptions allow, any run that respects the new order leaves
the same memory as the source program. A skew followed by a tile is among the tested
cases#ev("certified"). If one number of the map is changed after isl is done, Lean refuses
it#ev("leanrefuses"). When a sum is regrouped the theorem is weaker. It holds for exact
arithmetic, and the report says so at the step.

Four steps that change storage or updates have rules since this release: `contract`#ev("l2contract"),
`rename`#ev("l2rename"), `batch`#ev("l2batch") and `atomic`#ev("l2atomic"). For the first two Lean proves
that each read sees the same write as before (`verified/Remap.lean`). For a batch it proves that each
member has the result of the single kernel, and that other cells are untouched (`verified/Batch.lean`).
The result for `atomic` is in exact arithmetic. Certificates of these kinds with a planted error are
refused#ev("l2refuses"). Steps on the lowered code have no rule.

*Rounding.* For a regrouped sum or dot product, `certify()` also gives a bound on the difference between
the two results#ev("rounding"). With unit roundoff $u$ and $n$ terms $t_i$ it is
$ |r_"new" - r_"old"| <= 2 ((1 + u)^(n - 1) - 1) sum_i |t_i|, $
and for a dot product the exponent is $n$. Lean proves the inequality for the standard model of
rounding. That the compiled loop follows this model is assumed: no overflow or underflow, one precision,
and no flags such as `-ffast-math`. Loopty checks the flags it is told about, and then says that the
bound does not apply.

A certificate moves isl out of the trusted base for the order of that schedule. The loop
bounds in the generated code still come from isl. It does not move the trace
out. The program Lean sees is written by Loopty from the same trace, and that is tested, not
proved. Outside its reach are subscripts read from data, bounds and overflow,
barriers, and everything after the schedule. That two threads which never conflict give the
result of one order is an argument, not a proof.

== Reading the C back <sec-readback>

For plain C the generated text can be checked. This happens only when somebody asks. There are two
readers, one for each path of @sec-builds. Neither shares code with the printer that it checks.

*The older reader*, `loopty.verify.read_back`, takes the C text from Loopy. It compares loops, order,
subscripts, operations and types with the *schedule*, for all sizes, with isl. Acceptance also has
conditions: the integers that the C program computes, such as products of sizes, must fit their types.
The result lists them as `needs`. Planted changes in the text, such as a loop bound that is off by one,
a transposed access or a narrower counter, are refused#ev("readback").

*The new reader*, `loopty.verify.c_readback`, takes the text of the default build, with
`compile(verify_readback=True)`. It refuses planted changes too#ev("newreader"). But it compares the
text with the *LIR* from which the text was printed, and not with the schedule. So it guards the printer.
It does not see a fault in the lowering or in the optimizer. We planted one in each, a loop that ends
one iteration early. Both builds were accepted with `verify_readback="strict"` and computed other numbers.
The first two faults in @sec-gaps, which are not planted, pass this reader as well.

The older reader cannot read the text of the default build. So *for the default build nothing compares
the text with the schedule*.

Three more limits. Neither reader reads OpenMP pragmas or vector intrinsics. If the text has pragmas, the
new one says `not read back`, and reads a second text that is printed without them. With `"strict"` the
build is then refused. `certify()` also attaches a result of reading back. For a schedule with steps it
reads the text from Loopy by default, which is not the text that `compile()` runs. And OpenCL, CUDA and
WebAssembly are not read back#ev("readtarget"). For those targets nothing compares the text with the
schedule. All of this is Python and isl, not a proof.

== Tests that look for wrong answers

The checks themselves are tested in three ways. Random kernels are compiled before and after
random steps, and compared#ev("random"). These tests build with `compiled()`. They also try `compile()`,
but only
on a kernel without steps, so they do not see a fault that needs a step. For each public step there is a
pair of inputs that
differ in one place. The good one must be accepted, and the one with the planted bug
refused#ev("planted"). A step without such a pair needs a written reason#ev("allplanted").
Library kernels are compared with definitions written separately#ev("library"). The soundness
programme (@sec-gaps) found real faults with such tests and models, among them two in memory
plans (#issue(762), #issue(772)), now closed. For
some memory plans there are also small models, in Python and TLA+, at listed
sizes#ev("models").

Such tests can show faults. They cannot show that none are left.

= Loopty and Lanky <sec-lanky>

Loopty depends on Lanky, a library for mathematics written as Python#footnote[
  #link("https://github.com/xywei/lanky")]. The rule for what goes where is short.

- *Facts are in Lanky.* A fact is a statement about numbers or functions. It is true whether or
  not a kernel runs. Softmax does not change when one number is subtracted from all scores.
- *Methods are in Loopty.* A method uses facts to turn a kernel into a better one. Walk the
  scores in blocks and subtract the largest one so far.

Lanky provides the ledger of facts and its statuses: `assumed`, `tested`,
`runtime-checked`, `decided`, `proved`, `certified` and `refuted`. It also provides the way to ask Lean. Loopty
registers itself with Lanky through entry points in `pyproject.toml`, as the theory of kernels
and as an oracle that answers with isl. Then `lanky check` on a file with kernels also lists
their facts.

The dependency goes one way. Lanky never imports Loopty and works without it. For a user of
Lanky, Loopty is an optional accelerator: it makes a formula run fast, and does not change what
is true about it. Some older facts are still in Loopty, in `loopty.stdlib`.

A user of a schedule sees the difference in the ledger. "This tiling keeps every dependence" is
decided by isl for one schedule. "These two formulas are equal" is a fact of Lanky with its own
status. A rewrite with the law `decided` rests on both.

= Related work <sec-related>

*Languages with separate schedules.* Halide made the split popular @halide. It is designed so
that a schedule cannot change the result. This was later proved for a core of the language, and
that work found and fixed faults in the system @halide-sem. Its term rewriting system was checked and extended with program synthesis
@newcomb. TVM brings schedules to tensor programs for many devices @tvm. Tiramisu has a
scheduling language on a polyhedral representation, and checks schedules with exact dependence
analysis @tiramisu. The MLIR Transform dialect expresses such steps as operations of a
compiler, with conditions before and after each @transform-dialect. Loopy, on which Loopty is
built, introduced this style in Python for GPUs and CPUs @loopy. Its dependences are given by
the user or found by a heuristic. Loopty adds exact dependences to it, a question at each step,
and a witness when the answer is no.

Exo is the closest in spirit. A schedule there is a sequence of rewrites, and each one keeps the
program equivalent @exo. Its questions are also asked for all sizes: the effects of the code
become formulas in linear integer arithmetic for an SMT solver, and an answer "unknown" is a
refusal. Users can also describe the instructions of an accelerator, and use them in a schedule.
Exo 2 lets users build new scheduling operations from trusted ones @exo2. Loopty has the same
aim, and it is not more exact. It differs in the representation: a cast in Loopty is an affine
map on instances, compared with the source kernel as a whole, and not a local rewrite of a
syntax tree. It also covers threads and device work items, which the Exo paper leaves out, and
a refused cast comes with a pair of instances when isl finds one.

*Polyhedral legality.* The condition @eq-mono is classical @feautrier. The Omega test made
exact answers practical @omega. Pluto finds legal tilings by itself @pluto, and isl has a
scheduler too @isl. Loopty does not use that scheduler. We search for little and check what the
author asks for.

*Checking one run of a compiler.* Translation validation checks each result and not the
compiler @pnueli @necula. Alive2 validates optimizations of LLVM within bounds @alive2. The
validator can itself be proved @tristan. A cast in Loopty is a small case of this idea, with a validator
that is not proved, and a certificate is one with a checker that is. PolyCheck puts checks into the
transformed program and runs them. The verdict holds for one size and for any data
@polycheck. It covers tiles whose size is a parameter, which Loopty does not have. Loopty asks
before it generates code and for all sizes, but it says less about the final code than a check
that runs there. Static equivalence checking of affine programs is a harder question than ours, because
no map between the two programs is given @verdoolaege-eq.

*Verified compilers.* CompCert is proved once for all inputs @compcert. Verified code
generation for the polyhedral model covers sequential code @courant. A verified validator for
affine schedules followed @li-affine. PolCert joins such validators with verified extraction
and code generation, and covers tiling and parallel loops, with Pluto as an untrusted
source @polcert. The proof holds for all sizes, and the tool found 13 miscompilations by Pluto. That is a stronger result than ours for affine loop nests on a CPU. Loopty
covers more kinds of steps, among them storage, sums and devices, and proves much less about
them. Liu and others prove scheduling rewrites for tensor programs in Coq @liu-popl, and a
compiler for such a language @liu-pldi. HaliVer connects Halide with a deductive verifier. It
checks the algorithm against annotations, and also the generated C code @haliver.

*Recent tools for tensor compilers.* HEC checks code transformations with e-graphs and found
faults in `mlir-opt` @hec. A hybrid of concrete and symbolic interpretation checks pairs of
MLIR programs at fixed sizes @peqc. CIVIC checks index maps in compilers with Presburger sets and returns
integer counterexamples @civic, close to our use of isl. Two recent systems use
Lean for kernels on accelerators. LePallas works on TPU kernels in a compiler representation,
before code generation @lepallas. TensorLean checks compiled GPU kernels with an SMT solver, on
a semantics written in Lean @tensorlean. It reaches the device code, which our checks do not.

We read the papers on Exo, Exo 2, PolCert, PolyCheck, Halide's semantics, HaliVer, Tiramisu,
the Transform dialect, CIVIC, HEC, LePallas and TensorLean in full or in the parts that matter
here. For most of the others we read the abstract or the introduction.

= Limits and known gaps <sec-gaps>

== What is not checked

- Whether the kernel is the formula its author meant.
- Speed. A legal schedule can be slow.
- OpenCL, CUDA and WebAssembly text against the schedule.
- The size of rounding differences after a sum is regrouped, unless `certify()` is asked and the sum has
  one of the forms it knows (@sec-lean).
- Subscripts that depend on data, beyond the safe assumption that they touch any cell. A kernel from
  `compiled()` checks their bounds at each call.
- Shapes and overlap of the arrays of one call, if the kernel is from the default C build. `compile_c()`
  does not check overlap either (@sec-builds).
- The code of the default C build against the schedule (@sec-readback).

== Where the code is not yet what it should be

We found the first eleven while working on this report, with short scripts on release 0.18.0. The
tests of the release do not show them. We repeated most of the trials with a second set of scripts, written
separately, and with the two releases before. Items 1 to 6, 9 and 10 can give wrong numbers, an access outside
an array, or a crash, from a program that Loopty accepted. Item 11 can too, if what the caller says is false.
Items 7 and 8 are about evidence that is missing.

+ *After `substitute` the default C build reads memory that nothing stored.* Take `t[i] = 2 * x[i]` and then
  `y[k] = t[k] + 1`. The step `substitute` puts `2 * x[k]` in place of `t[k]`, which is legal. The C from
  `compile()` leaves out the loop that stores $t$, and still reads $t$. So $y$ is computed from whatever was in
  memory. The strict reader of @sec-readback accepts it. `compiled()` gives the right numbers. The lowering
  has this fault since release 0.17.0, where one had to ask for it with `compile_c(backend="lir")`. In 0.18.0 it
  is the default.
+ *A legal fusion with a shift is lowered wrongly by the default C build.* Take two loop nests, each over
  $n$ rows and $m$ columns. One stores in $y$, the other in $z$. `fuse` of the row loops with `shift=1` is
  legal, and isl decides it. The fused loop has $n + 1$ iterations, and in the first and the last only
  one of the two bodies may run. The C from `compile()` has no such condition when the bodies are
  loops themselves. It writes one row before $z$ and one row behind $y$, and reads outside the input too.
  AddressSanitizer reports it. The strict reader accepts it, since the LIR has the same error. `compiled()`
  gives the right
  program for the same schedule. The releases are those of item 1.
+ *Two steps on the lowered code accept wrong programs* (@sec-lirsteps). `fission` does not ask whether
  the second part reads a cell that the first overwrites in a later iteration. A loop with
  `a[i] = 10 * x[i]` and then `y[i] = a[i + 1]` was split, and $y$ changed. `fuse` on this form does not
  ask whether the second loop overwrites what the first still has to read, or whether both store in one
  array. We saw this with sizes that are numbers. The same fusion is refused with a pair before
  `optimize_lir()`, and accepted after it. These steps are new in 0.18.0.
+ *After a step on the lowered code the gate on facts is gone.* A kernel with an access that isl has
  refuted is refused by `compile()`. After `optimize_lir()` it is built, also in strict mode, and the call
  read outside the array. Requests for a certificate and for strict reading back are dropped without a word.
+ *The call of the default C build does not check its arrays* (@sec-builds). Shapes, overlap and undecided
  accesses are left to the caller. Up to 0.17.0 `compile()` was the same as `compiled()`, and checked them.
+ *The default C build puts scratch arrays on the stack.* A correct kernel with a scratch array of $10^7$
  numbers ended in a segmentation fault. In 0.17.0 the same call worked.
+ *The fallback to Loopy is silent* and drops the requests for a certificate and for reading back
  (@sec-builds). A schedule with `assume(...)` is refused by the default build where `compiled()` takes it.
+ *Reading back the default C compares it with the LIR*, and not with the schedule (@sec-readback).
+ *MPI: the local counter is not the global one.* `distribute_mpi` accepts a kernel that uses the index or
  the size as a number, with a decided fact. On two simulated ranks `y[i] = x[i] * i`, `x[i] / n` and a
  guard `i == 0` gave other numbers than one rank did. This is so since `distribute_mpi` was added in 0.16.2.
+ *The half-precision attention template checks for parts, not for the formula* (@sec-gate). It accepted a
  kernel that adds a table of offsets to the scores, one with the scores negated, one with the scores times
  three, and one whose result was doubled and shifted. It returned plain attention for all four. Called with
  neither a kernel nor a schedule, it runs without the gate. The template accepts such kernels since 0.16.2; the
  field `body_verified`, which is true for them, is new in 0.17.0.
+ *Laws, contracts, waivers and labels taken on trust.* `decided` and `bounded` rest on what the caller says
  (@sec-rewrites). So does a contract for `parallelize_disjoint`: one that we typed by hand, with the word
  `Lean-proved`, was recorded as such. `compile(certify=True)` also writes `Lean-proved` for a schedule without
  steps, even on a machine without Lean. There was nothing to prove, but the label does not say so.
  `compile_c()` only warns of a refuted bound (@sec-undecided).
+ *WebAssembly.* Several patterns are now recognized from the kernel and not from C
  text#ev("wasmterm"). Integer dot products and one kind of quantized matrix product still use
  regular expressions on C text. The gate runs only if the original kernel is still at hand, and compares
  domains only.
+ *Smaller things.* The default C build does not rename arguments. A kernel with an argument called `double`
  or `restrict` ends in an error of the C compiler, while `compiled()` builds it. Some checks still take
  long: three tests of `split_reduce` on a sliding window took 160 seconds. The fix for this (#issue(805))
  bounds the slow question, but does not remove it.

== Faults fixed since version 0.16.2

*A reorder that changed the result was accepted.* Version 0.16.2 and earlier releases took a
`+=` and an `atomic_max` on one cell to commute, and accepted an interchange that returned other
numbers (#issue(966)). The code asked of each update only whether it commutes with itself. The
second computation of the dependences had the same fault, so comparing the two did not show it.
Since 0.16.3 both ask for the same operator, and so does the statement that is given to Lean about
concurrent updates. The tests refuse the interchange, and also mixes of `min`, `max`, `|=` and
sums#ev("mixedops"). Results from a schedule of such a kernel made with an older version should be
computed again.

*A quota refusal looked like a counterexample.* When isl ran out of its quota during a cast, the
step was refused, which is safe. But the fact said `refuted`, and the message said that the map is
not a bijection (#issue(958)). Since 0.16.3 the fact is undecided, for both questions of a
cast#ev("quotacast", "quotaorder").

*The width of an MPI halo was taken on trust* (#issue(992)). An earlier draft of this report showed that a
stencil that reads two cells to each side ran with a halo of one, with a decided fact and other numbers.
Now this is refused, and so is a running sum along the divided axis (@sec-around). We repeated both
trials.

*The half-precision attention template* failed on a sliding window (#issue(959)), and accepted a matrix
addition as attention (#issue(960)). Now it takes the window from the kernel#ev("halfwindow"), refuses
another window from the caller, and refuses the matrix addition. What is left is in the list above.

*Other issues that are closed.* A refusal that comes only from the reuse of storage says so, and `rename`
helps (#issue(828)). An unrolling that ended in an error inside Loopy is built (#issue(924))#ev("unrolled").
Part of the pattern matching on C text is gone (#issue(921)).

== The soundness programme

After the faults of 0.15.0 the maintainers opened a plan (#issue(756)). Its parts are the issues
#issue(747) to #issue(755). All of them are closed now. The plan itself is open. @tab-programme says
what we found of each part in release 0.18.0.

#figure(
  caption: [The soundness programme, December 2026. All nine issues are closed.],
  text(size: 8.8pt, table(
    columns: (auto, 1fr, 1.25fr),
    align: left,
    table.hline(),
    table.header([*Issue*], [*Goal*], [*In release 0.18.0*]),
    table.hline(stroke: 0.4pt),
    [#issue(747)], [no transformed kernel without evidence], [holds for rewrites; steps on the lowered code are outside],
    [#issue(748)], [claims and decided facts are different types; undecided is said aloud], [done; an undecided fact warns, and refuses only in strict mode],
    [#issue(749)], [well-formed kernels and safe names], [done for Loopy; the default C build does not rename],
    [#issue(750)], [random kernels, planted bugs, independent definitions], [done for `compiled()`; the default C build is hardly covered],
    [#issue(751)], [the meaning of a kernel in Lean, and equal memory after reordering], [done],
    [#issue(752)], [certificates for all sizes], [the steps marked in @tab-steps],
    [#issue(753)], [reading the generated C back], [done for Loopy's C against the schedule; the default C only against the LIR],
    [#issue(754)], [barriers, buffers and streaming], [done, with models at small sizes],
    [#issue(755)], [bounds for steps that change rounding], [regrouped sums and dot products],
    table.hline(),
  )),
) <tab-programme>

"Closed" means that the planned work was merged. It does not mean that the area has no faults. Much of
the programme was built for the path through Loopy. The default C build came later, and most of the
faults in our list are there.

= How to repeat this <sec-how>

The example runs from a checkout:

```sh
uv sync
uv run python examples/stencil_skew.py
uv run pytest tests/test_examples.py tests/test_schedule.py tests/soundness
```

For this draft we ran all 33 test files named in @tab-evidence, on one Linux machine. The files under
`src`, `tests` and `verified` were those of release 0.18.0. The machine had Python 3.13, GCC 16.2, Loopy
2025.2, islpy 2026.1, Lanky 0.13.0, Lean 4.29.1, TLC 1.7.4 and PoCL 7.2, an OpenCL implementation on the
CPU. In all, 1929 tests passed, 11 were skipped and none failed. @tab-runs has the groups.

#figure(
  caption: [Test groups run for this draft, with release #version.],
  text(size: 8.8pt, table(
    columns: (auto, 1fr, auto, auto),
    align: (left, left, right, right),
    table.hline(),
    table.header([*Group*], [*File*], [*Passed*], [*Skipped*]),
    table.hline(stroke: 0.4pt),
    [Lean certificates and bounds], [`test_certificate.py`, `test_proof_l2_certificates.py`, `test_certify_rounding_bounds.py`], [85], [0],
    [Scatter], [`test_scatter.py`], [51], [0],
    [Random kernels], [`soundness/test_random_kernels.py`], [185], [4],
    [Planted bugs], [`soundness/test_planted_bugs.py`], [428], [0],
    [Library kernels], [`soundness/test_library_kernels.py`], [80], [1],
    [Plan models, with TLC], [`test_plan_models.py`], [43], [0],
    [New in this draft], [`test_soundness_s2.py`, `test_mpi_halo_soundness_992.py`, `test_proof_l3_c_readback.py`,
      `test_value_vs_storage_deps.py`, `test_presets_and_c_cache.py`, `test_lir_transformed_schedule.py`,
      `test_lir_schedule.py`, `test_c_bf16_flash_attention.py`, `test_wasm_zero_glue_kernels.py`,
      `test_unrolled_loops.py`], [187], [1],
    [The 15 other files], [see @tab-evidence], [870], [5],
    table.hline(),
  )),
) <tab-runs>

One test of the disk cache first failed, because new files on the machine were writable for the group, and
Loopty does not use such a cache. With the usual file permissions it passed, and the count is from that
run.

*OpenCL.* There is no separate file for it. The device tests are inside the groups. Of the random
kernels, 74 of the passed tests ran on the OpenCL device, with its optimizer switched off because of a
known fault (#issue(764)). A few tests of scatters, windows and work-group exchanges ran
there too. We used no GPU, so nothing here ran on CUDA hardware.

*Skipped.* Three tests are placeholders for lists of known errors, and those lists are empty. In
two, one random kernel each has a guard that Loopy cannot compile. Three ask for a causal mask from
a template that has none. Two need a type checker that was not installed. One is about a tiling
that this version of Loopy refuses.

*Our own trials.* The trials of release 0.18.0 in @sec-undecided, @sec-builds, @sec-gate, @sec-readback and
@sec-gaps were
short scripts on the same machine. One of them built
192 of the random kernels of the test suite with `compile()`, and then 1152 cases of such a kernel with
one more step or a few. Without a step none computed something wrong, and 7 ended in an error of the C compiler. With steps, 511 cases agreed, 623 were refused,
12 ended in an error, and 6 were wrong: five with `substitute`, one with a shifted `fuse`. The scripts are not in the repository.

= Evidence <sec-evidence>

#show figure: set block(breakable: true)

#figure(
  caption: [Claims of this report, the code, and a test. Source files are below `src/loopty/`
    unless a folder is given.],
  text(size: 7.3pt, {
    show raw: set text(size: 6.4pt)
    set par(justify: false)
    let wrap(s) = raw(s.replace("_", "_\u{200b}").replace("/", "/\u{200b}"))
    table(
      columns: (auto, 1.25fr, 0.95fr, 1.9fr),
      align: left,
      inset: (x: 3pt, y: 2.3pt),
      table.hline(),
      table.header([], [*Claim*], [*Code*], [*Test*]),
      table.hline(stroke: 0.4pt),
      ..evidence.pairs().enumerate().map(((n, (key, row))) => {
        let (claim, file, symbol, test-file, test) = row
        (
          [E#(n + 1)#label("ev-" + key)],
          claim,
          wrap(file.replace("src/loopty/", "")),
          [#wrap(test-file.replace("tests/", "")) \ #wrap(test)],
        )
      }).flatten(),
      table.hline(),
    )
  }),
) <tab-evidence>

#bibliography("references.bib", title: "References", style: "association-for-computing-machinery")
