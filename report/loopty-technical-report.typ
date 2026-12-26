// The Loopty technical report: checked schedules.
//
// Build from the root of the repository with Typst 0.14:
//
//   typst compile --root . report/loopty-technical-report.typ
//
// Listings are read from files that the tests run. Each entry of `evidence` below
// names a file and a test, and the build fails when one of them is gone.

#let version = "0.16.3"
#let commit = "5a63e519"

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
    "tests/test_mixed_op_commutativity.py", "test_mixmax_reproducer_refuses_illegal_interchange"),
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
    "src/loopty/schedule/schedule.py", "def _moved",
    "tests/test_schedule.py", "test_maps_per_statement_are_checked_together_across_the_statements"),
  intact: ("A refused step leaves its schedule as it was",
    "src/loopty/schedule/schedule.py", "def _commit",
    "tests/test_schedule.py", "test_a_rejected_step_leaves_the_schedule_it_came_from_intact"),
  fuse: ("A fusion that runs a dependence backwards is refused, with the least shift that is accepted",
    "src/loopty/schedule/storage_ops.py", "def _fuse",
    "tests/test_fusion.py", "test_a_fusion_that_runs_a_dependence_backwards_is_refused_with_the_pair"),
  threads: ("Host threads: a dependence between two iterations is refused",
    "src/loopty/schedule/schedule.py", "def _check_host_iterations",
    "tests/test_host_parallel.py", "test_a_dependence_between_iterations_is_refused_with_the_pair"),
  items: ("Device axes: a dependence between two work items is refused",
    "src/loopty/schedule/schedule.py", "def _first_crossing",
    "tests/test_work_items.py", "test_a_stencil_step_on_two_work_items_is_refused"),
  fence: ("A work-group exchange without its fence is refused",
    "src/loopty/verify/cooperative.py", "def verify_local_barriers",
    "tests/test_cooperative.py", "test_later_steps_reject_missing_backend_fence"),
  atomic: ("Updates in no order are refused until the array is atomic",
    "src/loopty/schedule/schedule.py", "def _concurrent_updates",
    "tests/test_scatter.py", "test_updates_in_no_order_are_refused_until_atomic_on_c"),
  exact: ("An exact sum is not run in parallel pieces",
    "src/loopty/schedule/schedule.py", "def _tag(",
    "tests/test_schedule.py", "test_tagging_a_piece_of_an_exact_reduction_in_parallel_is_rejected"),
  tree: ("An exact sum is not summed in a tree",
    "src/loopty/schedule/schedule.py", "def realize",
    "tests/test_schedule.py", "test_a_tree_over_an_exact_accumulation_is_rejected"),
  splitsum: ("A split sum adds its terms in the old order",
    "src/loopty/schedule/schedule.py", "def _split_reduction",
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
    "src/loopty/schedule/schedule.py", "bijective_unproved",
    "tests/test_isl_quota.py", "test_schedule_bijective_quota_exceeded_is_undecided_not_refuted"),
  quotaorder: ("The same for the order question of a cast",
    "src/loopty/schedule/schedule.py", "monotone_unproved",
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
  readback: ("A changed C text is refused",
    "src/loopty/verify/read_back.py", "def read_back",
    "tests/test_read_back.py", "test_a_changed_c_is_refused"),
  readtarget: ("Other targets are not read back",
    "src/loopty/verify/read_back.py", "def read_back",
    "tests/test_read_back.py", "test_another_target_is_not_read_back"),
  certified: ("Lean certifies a skew followed by a tile, for all sizes",
    "src/loopty/schedule/certificate.py", "RULES",
    "tests/test_certificate.py", "test_lean_certifies_for_all_sizes"),
  leanrefuses: ("Lean refuses a certificate that was changed after isl",
    "verified/Certificate.lean", "theorem reorders_sound",
    "tests/test_certificate.py", "test_lean_refuses_a_changed_map"),
  nolean: ("Without Lean nothing is certified",
    "src/loopty/schedule/schedule.py", "def certify",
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
  sizes left open. The Integer Set Library answers it. A step that fails is refused, usually
  with a counterexample: two statement instances, with numbers, that would run in the wrong
  order. Steps that rebuild expressions are checked less completely, and some of them rest on
  a reason that the caller gives.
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

There are two kinds of steps, and they are checked in two ways.

+ A *cast* keeps the statements and moves their instances. It splits, tiles, skews, reorders
  or fuses loops, or puts them on hardware. @sec-casts has its obligations.
+ A *rewrite* makes another kernel: a sum written out as a loop, a batch, a new layout. It
  has to hand in a record of where each new statement comes from. @sec-rewrites says what is
  checked of it.

Steps that only change where values are stored are in @sec-storage.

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

If the kernel declares that the entries of `col` are distinct, isl may use that.

Two assumptions are built in. Different array arguments are taken not to overlap. Whoever
calls the kernel has to see to that. And both computations of the dependences read the same
trace, so a fault in the trace is not seen by comparing them.

= Checks on casts <sec-casts>

Every cast passes through one function, `_commit` in `src/loopty/schedule/schedule.py`. It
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
answers with the sizes as parameters. A map that sends two instances to one place is refused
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

*Why these two are enough.* Suppose @eq-bij and @eq-mono hold. The new program runs the same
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

No error bound comes with `reassoc`. It says that the result may differ by rounding. It does
not say by how much. Work on such bounds (#issue(755)) is on the main branch. It is not in this
release.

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
Two values that are both still needed may not share a cell#ev("share").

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
    [`auto_tile`], [those of the steps it takes], [certified, unless it packs],
    [`with_host_isa`, `retarget`], [no instance moves; the steps are replayed], [certified],
    [`assume`], [none; the condition is checked at each call], [a premise],
    [`atomic`, `realize`, `split_reduce`, `parallel_reduce`], [exactness, concurrent updates], [tested],
    [`expand_reduction`], [@eq-cover, @eq-order], [certified; exact arithmetic if regrouped],
    [`tile_waterfall`], [@eq-cover, @eq-order, @eq-flow, law `same`], [tested],
    [`fold_symmetric`, `split_complex`], [@eq-cover, @eq-order; the values rest on the law `decided`], [tested],
    [`ring_buffer`], [as above for its copy step, then those of `contract`], [tested],
    [`quantize_storage`], [@eq-cover, @eq-order; the values rest on the law `bounded`], [tested],
    [`cache_private`, `cache_local`], [@eq-cover, @eq-order, @eq-flow for the copy], [tested],
    [`contract`], [definedness, @eq-clobber], [tested],
    [`alias_scratchpads`, `substitute`], [live ranges; unchanged inputs], [tested],
    [`rewrite`], [record check with the law `decided`; with `into=` only `derived`], [tested],
    [`quantize`], [`derived`; dense domains, no overflow of the integer sum, an error bound], [tested],
    [`sparsify_table`], [`derived`; compared within a bound], [tested],
    [`mma_tile`, `swizzle_local`, `warp_specialize`], [the gate of @sec-gate for `mma_tile`; needs a CUDA device to run], [not covered],
    table.hline(),
  )),
) <tab-steps>

== Code around the schedule <sec-around>

Some parts of the repository are near this path and not on it. A plain `compiled()` uses none of
them.

- *MPI.* `distribute_mpi` wraps a finished schedule, and runs its kernel on the part of the data that
  each rank has. It acts only when it is called. Isl checks, for the given sizes, that the ranks share the index range
  without gaps and overlaps, and that the declared halo is sent and received. By default these checks
  are made at each run. They do not look at the subscripts of the kernel. Whether the halo is wide
  enough, and whether the kernel can be cut along this axis at all, is the caller's claim.
- *Search.* `loopty.perf.evolve` proposes steps, and takes them through the methods of @tab-steps.
  The search with e-graphs is an experiment in `benchmarks/experiments`. It is not part of the
  installed package, and needs a separate library.
- *Not in this release.* The main branch has newer parts: an intermediate representation with
  emitters that do not use Loopy, an e-graph optimizer inside the package, and an optimizer loop on
  top of them. Version 0.16.3 has none of them, and this report says nothing about them.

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
status `tested`. The C text can also be read back and compared with the schedule
(@sec-readback). It was accepted for this schedule when we ran it for this report.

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
refusal has the status `assumed` and the outcome `undecided`, with the time limit as its cause.
The message names the quota and how to raise it#ev("quotacast", "quotaorder"). The record check of
a rewrite asks isl directly, without this quota.

A kernel also has facts of its own, for example that its reads are in bounds. If one of them
is undecided, the build goes on and warns once, with the line and the cause#ev("warn"). An
access that isl could not decide is checked by the compiled call when it runs, for the arrays
it gets#ev("callchecks"). In strict mode, `LOOPTY_STRICT=1`, a build on an undecided fact is
refused until the author waives it by name and gives a reason#ev("strict"). Strict mode is off
by default in the version described here.

A refused step has a witness when isl gave one, or when a native run on the example inputs
found one#ev("witness"). A refusal without numbers is possible. It then says why. For a
subscript that is not affine, the pair from isl may only be a possible conflict: the two
instances could share a cell, and with the real data they may not.

= What has to be trusted <sec-trust>

"Checked" is only as good as the code between the question and the machine. @tab-trust lists
that code. The first four rows matter for every schedule.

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
    [Loopy: lowering and instruction order], [code that runs another order than the checked one],
      [comparison with the native run; for plain C the read-back],
    [C, OpenCL, CUDA compilers, drivers, hardware], [a miscompiled kernel],
      [some known faults are listed in `docs/compiler-faults.md`; tests],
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

*The code generator.* Loopy lowers the scheduled kernel @loopy. Our checks are about the
schedule. That the code has this schedule is a separate claim. Loopy has its own dependence
rules and barrier insertion. Loopty reads the instruction order it produces for the fences of
@sec-casts, but does not prove that the text matches. In one place Loopty edits the generated
loops itself. A `while_bounded` loop runs to a fixed bound in the schedule, with a flag that turns
the later steps off. The code generator adds an early exit, and finds the place by the name of
that flag.

*The compiler.* Compilers have faults, and Loopty has met some. For one, a GCC pass that
splits loops returned wrong numbers for a correct C program (#issue(777)). Loopty now builds
around the known cases. It cannot know the others.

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

The gate has a clear limit: *it compares domains, not arithmetic*. A kernel with a box domain
passes, whatever it computes. The CUDA emitters for attention therefore also match the
statements of the kernel against the formula of the template, and refuse another
one#ev("cudamatch"). Not every
template does that. We tried it for this report. The C template for half-precision attention,
`compile_c_bf16_flash_attention`, accepted a quantized dot-product kernel and a matrix addition,
and returned its attention routine for both. It is one of the gaps in @sec-gaps.

The certificate object that the gate returns has a field `verified`. It is always true. What
protects the caller is the exception, not the field.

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

A certificate moves isl out of the trusted base for the order of that schedule. The loop
bounds in the generated code still come from isl. It does not move the trace
out. The program Lean sees is written by Loopty from the same trace, and that is tested, not
proved. Outside its reach are subscripts read from data, renamed storage, bounds and overflow,
barriers, and everything after the schedule. That two threads which never conflict give the
result of one order is an argument, not a proof.

== Reading the C back <sec-readback>

For plain C there is a check on the generated text. `read_back` parses the C with a reader that
shares no code with the printer. It compares loops, order, subscripts, operations and types
with the scheduled kernel, for all sizes. Acceptance also has conditions: the integers that
the C program computes, such as products of sizes, must fit their types. The result lists
them as `needs`. Planted changes in the text, such as a loop bound
that is off by one, a transposed access or a narrower counter, are refused#ev("readback").
This is Python and isl, not a proof. It does not read OpenMP pragmas or vector intrinsics. It
does not take OpenCL, CUDA or WebAssembly#ev("readtarget"). For those targets nothing compares
the text with the schedule.

== Tests that look for wrong answers

The checks themselves are tested in three ways. Random kernels are compiled before and after
random steps, and compared#ev("random"). For each public step there is a pair of inputs that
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
- The size of rounding differences after a sum is regrouped.
- Subscripts that depend on data, beyond the safe assumption that they touch any cell. The
  compiled call checks their bounds for the arrays it gets.
- Whether the arrays of one call overlap in memory.

== Where the code is not yet what it should be

We found the first three while working on this report. No test in this release covers them.

+ *The width of an MPI halo is taken on trust.* `distribute_mpi` does not compare the halo that the
  caller gives with the reads of the kernel (@sec-around). We tried it on two simulated ranks. A
  stencil that reads two cells to each side ran with a halo of one, and returned other numbers. A
  running sum along the divided axis did too. In both cases `verify` returned a decided fact.
  That fact covers the partition, and that no fact of the kernel is refuted. It does not cover the
  width of the halo (#issue(992)).
+ *A sliding window fails in one C template.* `compile_c_bf16_flash_attention` with a kernel that
  has a sliding window ends in an `AttributeError`, unless the caller also passes `window_size`. It
  reads a field that the certificate does not have. Dense and causal kernels are accepted
  (#issue(959)). A `window_size` from the caller is used as it is, and not compared with the window
  of the kernel.
+ *The same template checks domains only.* It accepts kernels that are not attention
  (@sec-gate). Called with neither a kernel nor a schedule, it runs without the gate
  (#issue(960)).
+ *Laws taken on trust.* `decided` and `bounded` rest on what the caller says (@sec-rewrites).
+ *WebAssembly.* That backend recognizes kernels with regular expressions on C text
  (#issue(921)). For one path the gate runs only if the original kernel is still at hand.
+ *Too many dependences.* An order that only serves the reuse of a cell is kept as if it carried
  a value (#issue(828)). It is needed for the storage as written. But steps that would be legal
  with other storage are refused.
+ *Limits of the tools.* Some checks take minutes (#issue(805)). One unrolling ends in an error
  inside Loopy instead of a refusal (#issue(924)).

Version 0.16.3 is a small release cut from 0.16.2. The issues #issue(959), #issue(960),
#issue(828), #issue(921), #issue(805) and #issue(924) are closed, because the main branch has
changes for them. Those changes are not in 0.16.3. We did not check them for this report.

== Two faults fixed in this release

*A reorder that changed the result was accepted.* Version 0.16.2 and earlier releases took a
`+=` and an `atomic_max` on one cell to commute, and accepted an interchange that returned other
numbers (#issue(966)). The code asked of each update only whether it commutes with itself. The
second computation of the dependences had the same fault, so comparing the two did not show it.
Now both ask for the same operator, and so does the statement that is given to Lean about
concurrent updates. The tests refuse the interchange, and also mixes of `min`, `max`, `|=` and
sums#ev("mixedops"). Results from a schedule of such a kernel made with an older version should be
computed again.

*A quota refusal looked like a counterexample.* When isl ran out of its quota during a cast, the
step was refused, which is safe. But the fact said `refuted`, and the message said that the map is
not a bijection (#issue(958)). Now the fact is undecided, for both questions of a
cast#ev("quotacast", "quotaorder"). We saw both on the tiling of @sec-example. With a quota of 40
operations the bijection is undecided. With 1000 it is decided, and the order is undecided.

== The soundness programme

After the faults of 0.15.0 the maintainers opened a plan (#issue(756)). Its parts are the issues
#issue(747) to #issue(755). @tab-programme gives their state at the time of this draft.

#figure(
  caption: [The soundness programme, December 2026.],
  text(size: 8.8pt, table(
    columns: (auto, 1fr, auto),
    align: left,
    table.hline(),
    table.header([*Issue*], [*Goal*], [*State*]),
    table.hline(stroke: 0.4pt),
    [#issue(747)], [no transformed kernel without evidence], [closed],
    [#issue(748)], [claims and decided facts are different types; undecided is said aloud], [open],
    [#issue(749)], [well-formed kernels and safe names], [closed],
    [#issue(750)], [random kernels, planted bugs, independent definitions], [closed],
    [#issue(751)], [the meaning of a kernel in Lean, and equal memory after reordering], [closed],
    [#issue(752)], [certificates for all sizes], [open],
    [#issue(753)], [reading the generated C back], [closed],
    [#issue(754)], [barriers, buffers and streaming], [closed],
    [#issue(755)], [bounds for steps that change rounding], [closed, not in 0.16.3],
    table.hline(),
  )),
) <tab-programme>

Issue #issue(748) is open because an undecided fact still only warns. The warning says that
version 0.17 will refuse. The code has not made that change yet. Issue #issue(752) is open
because many steps have no rule (@tab-steps). "Closed" means that the planned work was merged to
the main branch. The work for #issue(755) is there and not in 0.16.3. "Closed" does not mean that
the area has no faults.

= How to repeat this <sec-how>

The example runs from a checkout:

```sh
uv sync
uv run python examples/stencil_skew.py
uv run pytest tests/test_examples.py tests/test_schedule.py tests/soundness
```

For this draft we ran all 21 test files named in @tab-evidence, at the commit on the title page,
on one Linux machine. It had Python 3.13, GCC 16.2, Loopy 2025.2, islpy 2026.1, Lanky 0.12.0, Lean
4.29.1, TLC 1.7.4 and PoCL 7.2, an OpenCL implementation on the CPU. In all, 1691 tests passed, 10
were skipped and none failed. @tab-runs has the groups.

#figure(
  caption: [Test groups run for this draft, at commit #raw(commit).],
  text(size: 8.8pt, table(
    columns: (auto, 1fr, auto, auto),
    align: (left, left, right, right),
    table.hline(),
    table.header([*Group*], [*File*], [*Passed*], [*Skipped*]),
    table.hline(stroke: 0.4pt),
    [Lean certificates], [`test_certificate.py`], [64], [0],
    [Scatter], [`test_scatter.py`], [51], [0],
    [Random kernels], [`soundness/test_random_kernels.py`], [184], [4],
    [Library kernels], [`soundness/test_library_kernels.py`], [68], [1],
    [Plan models, with TLC], [`test_plan_models.py`], [43], [0],
    [The 16 other files], [see @tab-evidence], [1281], [5],
    table.hline(),
  )),
) <tab-runs>

*OpenCL.* There is no separate file for it. The device tests are inside the groups. Of the random
kernels, 74 of the passed tests ran on the OpenCL device, with its optimizer switched off because
of a known fault (#issue(764)). A few tests of scatters, windows and work-group exchanges ran there
too. We used no GPU, so nothing here ran on CUDA hardware.

*Skipped.* Three tests are placeholders for lists of known errors, and those lists are empty. In
two, one random kernel each has a guard that Loopy cannot compile. Three ask for a causal mask from
a template that has none. One needs a type checker that was not installed. One is about a tiling
that this version of Loopy refuses.

The trials in @sec-gaps with the MPI halo, the C template and small quotas were short scripts of our
own on the same machine. They are not in the repository.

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
