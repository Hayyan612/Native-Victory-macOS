# FEX instruction tests against victory-recomp (PR #115)

Runner: `tools/fex-asm/run.py <FEX>/unittests/ASM -j8` (about 2.5 min on an M4 Air). Every test that did not
pass or skip is written to `failures.txt`; `--from failures.txt` runs only those again (about 25 s).
FEX tests: https://github.com/FEX-Emu/FEX `unittests/ASM` (MIT), checked out outside the repo. Run
2026-11-28 at FEX `a92baf0`, PR #115 at `4aae3061` plus the cmpxchg fix below, plain build (no `-DRT_TSO`).
Each test is laid out as FEX builds it (page-aligned, `ret` and zeros after it): some tests load 32 bytes
from 16 bytes of data, so what follows the test matters.

| Result | Tests |
|---|---|
| pass | 1,211 |
| not lifted (instruction missing) | 424 |
| crash | 44 |
| mismatch | 39 |
| skipped (x87/MMX, unmovable fixed addresses) | 175 |

x87, MMX and 3DNow! tests are left out: the title has none. Most "not lifted" forms are ones the title may not
use; `victory-recomp forms <pe>` lists the title's forms, so cross-check before fixing any of them.

## Fixed here

- **32-bit `cmpxchg` wrote EAX (zero-extending RAX) when the compare succeeded, and a failed register form
  rewrote (zero-extended) its destination.** x86 writes the accumulator only on a miss and leaves a register
  destination alone then. Rosetta 2 does both writes, so `diff_bits`/`diff_forms` (Rosetta oracle) had copied it:
  they now compare the operand-size values and waive `Cmpxchg_rm32_r32`, and `kat.rs`
  `cmpxchg32_writes_eax_only_when_the_compare_fails` checks the x86 behaviour (fails without the fix).
  FEX `FEX_bugs/cmpxchg`, `TwoByte/0F_B0_2`, `0F_B0_11` now pass.
- Test code: `entries` missing from the `FuncIn` literals in `tests/common/difftest.rs` and `tests/diff_forms.rs`
  (the tests did not compile), and `diff_forms`' NaN canonicalisation computed `32 - w` for 64-bit lanes
  (debug overflow panic when two double NaNs met).

- **SSE4a `insertq`/`extrq` kept the destination's high qword.** AMD documents it as undefined; FEX's SSE4a
  tests (run on AMD hosts) expect it cleared, so it is cleared now. `kat.rs`
  `sse4a_insertq_extrq_clear_the_high_qword` (fails without the fix); the 8 FEX SSE4a tests pass. The title has
  19 `insertq`.

- **MXCSR was not modelled** (`ldmxcsr` ignored, `stmxcsr` always 0x1f80). Now per thread: RC and FTZ/DAZ go
  to FPCR; `cvt*` (not `cvtt*`), `vround*` with immediate bit 2 and `vcvtps2ph` with bit 2 round in that mode
  through an `frintx` asm clang cannot fold; a function that contains `ldmxcsr` gets
  `#pragma STDC FENV_ACCESS ON` (without it clang moved the FP work of the test across the `rt_ldmxcsr` call).
  `kat.rs` `ldmxcsr_sets_the_rounding_mode_and_flush_to_zero` (all four modes, FTZ/DAZ, read back; fails without
  the change). Limits: FZ stands for FTZ and DAZ together; plain arithmetic elsewhere follows FPCR at run time
  but clang may reorder it as if the mode were nearest (exact only with -frounding-math); exception flags are
  not kept. The title sets MXCSR once (one `vldmxcsr`).

Not a bug: 256-bit `vfmsub*pd`/`vfnmadd*pd`/`vfnmsub*pd` looked wrong in the first run only because the runner
put its own bytes after the test; with FEX's layout all 20 FMA tests pass.

## Real lifter bugs left, by importance for the title

1. **Locked read-modify-write across a 16-byte boundary: SIGBUS.** `lock add/or/adc/sbb/and/sub/xor/not/neg/xchg/
   cmpxchg` on an address whose access crosses 16 bytes. Misaligned inside 16 bytes works (LSE2). x86 allows a
   split lock (slow there too), so compiled code rarely does it, but it is a crash, not a wrong value.
   33 `*Atomic*` tests, `PrimaryGroup/3_F7_02_3`, `3_F7_03_2`, `TwoByte/0F_B0_3`..`7`.
2. **AF (auxiliary carry) not computed.** Seen through `lahf`/`pushf`: `Primary/Primary_9E`, `Primary_A7_*`,
   `Primary_AE`, `PrimaryGroup/5_FF_00_3`, `5_FF_01_3`, `TwoByte/0F_B0_8`..`10`. Only BCD and flag dumps read AF.
3. **`loope`/`loopne` never end** (`Primary/Primary_E0`, `E1`, timeout). Compilers do not emit LOOP.
4. **16-bit operand-size stack ops** (`66 push imm`, `66 enter`, `66 push [mem]`): pushed as 8 bytes.
   `Primary_68`, `Primary_6A_2`, `Primary_C8_o16`, `PrimaryGroup/5_FF_06`. Not in compiled 64-bit code.
5. **`shld`/`shrd` 16-bit with count above 16** (`TwoByte/0F_A4`, `A5`, `AC`, `AD`): undefined in the manuals;
   PR #115 already waives it against Rosetta.

## What the title uses (counts from `victory-recomp forms`/`unsupported` on the title, no code)

984 instruction forms; one instruction is not lifted (an x87 `ficomp`, in one function). Of the findings above:
32-bit `cmpxchg` 9,665 (fixed), `insertq` 19 (fixed), `vldmxcsr`/`vstmxcsr` one each (MXCSR set once:
worth knowing to what), `vround*` 6,127. None of `lahf`/`pushf` (AF), `loop*`, gathers, SSE4.2 string compares,
`stc`/`clc`/`std`. Split locks depend on data alignment at run time.

## Not lifted, most frequent

`stc` 53, `clc` 41, `std` 34, AVX2 gathers (`vpgather*`, `vgather*`) about 100, `cmpxchg8b` 13, `retf` 7,
`vpcmp[ei]str[im]` 18, `rdfsbase`/`wrgsbase` 9, `lock adc`/`lock sbb` 8, legacy `movhpd`/`movlps`/`movlpd`/
`movhps`/`movsldup`/`movddup` (VEX forms lifted), `vdppd`, `bt` with a lock prefix. Gathers and the SSE4.2
string compares are the ones worth checking against the title first.

## Runner limits, not lifter bugs

- `Primary/Primary_C2`, `C3` (`ret` to an address the test pushed), `Primary_E8`: control flow the harness does
  not model (it calls the test as a C function). `FEX_bugs/32bit_syscall`: `int 0x80`.
- `TwoByte/0F_8B_16` (16-bit `jcc` truncating RIP), `Flags/Shift`, `FEX_bugs/cmpxchg16b`: not looked at yet;
  marked `[moved addresses]` ones may still be the address move.
- FEX's fixed addresses (0xe000_0000, 4 GiB up) cannot be mapped by an arm64 macOS process, so they are moved
  up by 0x71_0000_0000; numbers in the 4 GiB range are only moved for tests that map memory there.
