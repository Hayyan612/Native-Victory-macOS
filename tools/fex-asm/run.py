#!/usr/bin/env python3
"""Runs FEX-Emu's x86-64 instruction tests (unittests/ASM, MIT) through victory-recomp.

Each test is assembled with nasm, lifted with the `fex_lift` example, built for arm64 with the
runtime, run, and its registers compared with the RegData FEX expects. No Rosetta is involved: the
expected values come from the tests. FEX maps its scratch memory at 0xe000_0000 and 4 GiB, which an
arm64 macOS (or iOS) process cannot map (the 4 GiB page zero), so those addresses are moved up by
RELOC in the source, the memory map and the expected values; a test that cannot be moved is skipped.

    tools/fex-asm/run.py <FEX checkout>/unittests/ASM [-j N] [--only SUBSTR] [--tso] > report.txt
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

# 0x70_0000_0000 up is the first free range on macOS 27 arm64 (4 to 448 GiB is page zero, the shared cache
# and a reservation); it held at least 12 GiB in every layout sampled.
RELOC = 0x71_0000_0000
# Tried in turn when a process already holds the range (macOS places some reservations at random).
RELOCS = [RELOC, 0x72_8000_0000, 0x70_4000_0000]
MOVED = [(0xE000_0000, 0xF000_0000), (0x1_0000_0000, 0x3_0000_1000)]
# What FEX maps for every 64-bit test (HarnessHelpers.h, LimitedSize: ten pages of scratch, two around the SIB8
# base); 16 KiB pages as on the Apple host.
DEFAULT_MAPS = [(0xE000_0000, 10 * 0x4000), (0xE800_0000 - 0x4000, 2 * 0x4000)]
# GTA VI has no x87 code and uses no MMX: tests of those are left out before anything is built.
X87_MMX = re.compile(r"(?im)^\s*(?:[.\w]+:)?\s*(f[a-z0-9]+|emms|femms)\b(?<!fs)(?<!fence)|\bmm[0-7]\b")
NOT_X87 = {"fs", "fence"}
SKIP_DIRS = {"X87", "X87_F64", "3DNow", "MMX", "SelfModifyingCode", "Includes"}
GPRS = ["RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI"] + [f"R{i}" for i in range(8, 16)]
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(REPO, "crates", "victory-recomp", "src")


def moved(v, reloc=RELOC, high=True):
    """`v` moved up when it points into a region FEX maps at a fixed address. The range from 4 GiB only counts
    (`high`) for tests that map memory there: elsewhere such numbers are data (0x1_0000_0001 is not an address)."""
    ranges = MOVED if high else MOVED[:1]
    return any(lo <= v < hi for lo, hi in ranges) and v + reloc or None


def relocate_source(text, reloc, high):
    """Moves numeric literals that point into FEX's fixed regions; returns (text, changed)."""
    changed = False

    def sub(m):
        nonlocal changed
        raw = m.group(0)
        digits = (m.group(1) or m.group(2)).replace("_", "")
        n = moved(int(digits, 16), reloc, high)
        if n is None:
            return raw
        changed = True
        return hex(n)

    out = re.sub(r"\b0[xX]([0-9a-fA-F_]+)\b|\b([0-9][0-9a-fA-F_]*)[hH]\b", sub, text)
    return out, changed


def config_of(text):
    m = re.search(r"%ifdef CONFIG\s*(\{.*?\})\s*%endif", text, re.S)
    return (json.loads(m.group(1)), text[: m.start()] + text[m.end():]) if m else (None, text)


def driver_c(entry, maps, memdata):
    lines = [
        "#include <setjmp.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#include <sys/mman.h>",
        "#include <mach/mach.h>",
        "#define IMAGE_BASE 0x140000000ull",
        '#include "rt.h"',
        "static jmp_buf done; static Cpu out;",
        "void __fex_end(Cpu *c) { out = *c; longjmp(done, 1); }",
        f"void {entry}(Cpu *c);",
        "#include <mach/mach_vm.h>",
        "/* MAP_FIXED replaces what is there: check first that nothing is. */",
        "static void map(u64 a, u64 n) {",
        "  mach_vm_address_t r = a; mach_vm_size_t rs = 0; vm_region_basic_info_data_64_t info;",
        "  mach_msg_type_number_t cnt = VM_REGION_BASIC_INFO_COUNT_64; mach_port_t obj;",
        "  if (mach_vm_region(mach_task_self(), &r, &rs, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &cnt, &obj) == KERN_SUCCESS",
        "      && r < a + n) { fprintf(stderr, \"map %llx: in use at %llx\\n\", (unsigned long long)a, (unsigned long long)r); exit(3); }",
        "  void *p = mmap((void *)a, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);",
        "  if (p != (void *)a) { fprintf(stderr, \"map %llx failed\\n\", (unsigned long long)a); exit(3); }",
        "}",
        "int main(int argc, char **argv) {",
        "  (void)argc;",
    ]
    lines += [f"  map({a:#x}ull, {n:#x}ull);" for a, n in maps]
    for addr, data in memdata:
        lines.append(f"  memcpy((void *){addr:#x}ull, \"{''.join(f'\\x{b:02x}' for b in data)}\", {len(data)});")
    lines += [
        '  FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);',
        "  size_t sz = ((size_t)n + 0x4000) & ~(size_t)0x3fff;",
        "  IMG = mmap(0, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);",
        "  if (fread(IMG, 1, (size_t)n, f) != (size_t)n) return 2; fclose(f);",
        "  rt_init(IMG, sz);",
        "  static Cpu c; memset(&c, 0, sizeof c);",
        f"  if (!setjmp(done)) {{ {entry}(&c); out = c; }} /* ran into the appended ret: done too */",
        "  for (int i = 0; i < 16; i++) printf(\"R %d %llx\\n\", i, (unsigned long long)out.r[i]);",
        "  for (int i = 0; i < 16; i++) printf(\"X %d %llx %llx %llx %llx\\n\", i,",
        "    (unsigned long long)out.x[i].q[0], (unsigned long long)out.x[i].q[1],",
        "    (unsigned long long)out.xh[i].q[0], (unsigned long long)out.xh[i].q[1]);",
        "  return 0;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def parse_map(path, name="__fex_end"):
    for line in open(path, errors="replace"):
        t = line.split()
        if len(t) == 3 and t[2] == name:
            return int(t[0], 16)
    return None


def wrap(body, map_path):
    """The test as FEX builds it: at the start of a page, with `ret` appended and zeros after it (FEX's
    CMakeLists appends `ret`; the rest of the page is zero), since some tests load 32 bytes from 16 bytes of
    data and read what follows. The stop function `__fex_end` (where `hlt` jumps) sits a page before it."""
    return (f"BITS 64\n[map symbols {map_path}]\n__fex_end: ret\nalign 4096, db 0\n__fex_entry:\n"
            f"{body}\nret\nalign 4096, db 0\n")


def num(text):
    """A RegData value as FEX reads it: hex with 0x, else decimal (`"127"` is 127)."""
    t = text.strip().lower()
    return int(t, 16) if t.startswith("0x") else int(t, 10)


def expected(cfg, reloc):
    want = {}
    for k, v in cfg.get("RegData", {}).items():
        k = k.upper()
        if k in GPRS:
            n = num(v[0] if isinstance(v, list) else v)
            want[("R", GPRS.index(k))] = [n]
        elif k.startswith("XMM"):
            want[("X", int(k[3:]))] = [num(q) for q in v]
        else:
            return None, f"register {k}"
    return want, None


def run_one(path, args, rt_obj, work):
    for reloc in RELOCS:
        try:
            result = run_at(path, args, rt_obj, work, reloc)
        except Exception as e:  # a runner bug is this test's result, not the end of the run
            result = (os.path.relpath(path, args.asm), "runner", f"{type(e).__name__}: {e}")
        result = (result[0], result[1], " ".join(result[2].split()))
        if not result[2].startswith("address range taken"):
            return result
    return result


def run_at(path, args, rt_obj, work, reloc):
    rel = os.path.relpath(path, args.asm)
    text = open(path, errors="replace").read()
    cfg, body = config_of(text)
    if cfg is None:
        return rel, "skip", "no config"
    for m in X87_MMX.finditer(body.split("%endif")[-1] if "%endif" in body else body):
        word = (m.group(1) or m.group(0)).lower()
        if not word.startswith(("fs:", "fence")) and word not in NOT_X87 and not word.endswith("fence"):
            return rel, "skip", f"x87/MMX ({word})"
    high = any(int(a, 16) >= 0x1_0000_0000 for a in cfg.get("MemoryRegions", {}))
    want, why = expected(cfg, reloc)
    if want is None:
        return rel, "skip", why
    maps = list(DEFAULT_MAPS)
    for a, n in cfg.get("MemoryRegions", {}).items():
        a, n = int(a, 16), int(n, 0)
        if not any(lo <= a < hi for lo, hi in MOVED) and not any(m <= a < m + s for m, s in DEFAULT_MAPS):
            return rel, "skip", f"region {a:#x}"
        maps.append((a, n))
    memdata = []
    for a, data in cfg.get("MemoryData", {}).items():
        memdata.append((int(a, 16), bytes(int(b, 16) for b in data.split())))
    # Merge the regions, then move them up.
    maps = sorted(set((a + reloc if moved(a) else a, n) for a, n in maps))
    merged = []
    for a, n in maps:
        if merged and a < merged[-1][0] + merged[-1][1]:
            pa, pn = merged[-1]
            merged[-1] = (pa, max(pn, a + n - pa))
        else:
            merged.append((a, n))
    if any(not moved(a, reloc) for a, _ in memdata):
        return rel, "skip", "memory data outside the moved regions"
    memdata = [(moved(a, reloc), d) for a, d in memdata]

    d = os.path.join(work, re.sub(r"[^A-Za-z0-9]+", "_", rel))
    os.makedirs(d, exist_ok=True)
    body, was_moved = relocate_source(body, reloc, high)
    body = re.sub(r"(?im)^(\s*(?:[.\w]+:)?\s*)hlt\b", r"\1jmp __fex_end", body)
    src = wrap(body, f"{d}/t.map")
    open(os.path.join(d, "t.asm"), "w").write(src)
    r = subprocess.run(["nasm", "-i", os.path.join(args.asm, "Includes") + "/", "-i", os.path.dirname(path) + "/",
                        "-f", "bin", "t.asm", "-o", "t.bin"], cwd=d, capture_output=True, text=True)
    if r.returncode != 0:
        return rel, "skip" if was_moved else "nasm", ("moved address: " if was_moved else "") + r.stderr.strip()[:200]
    if was_moved and re.search(r"exceeds bounds|out of range|overflow", r.stderr):
        return rel, "skip", "moved address does not fit: " + r.stderr.strip()[:160]
    end = parse_map(os.path.join(d, "t.map"))
    start = parse_map(os.path.join(d, "t.map"), "__fex_entry")
    try:
        r = subprocess.run([args.lifter, "t.bin", f"{start:x}", f"{end:x}", "unit.c"], cwd=d, capture_output=True, text=True,
                           timeout=60)
    except subprocess.TimeoutExpired:
        return rel, "unlifted", "lifter timeout"
    if r.returncode != 0:
        return rel, "unlifted", r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else "?"
    entry = r.stdout.strip()
    unit = open(os.path.join(d, "unit.c")).read()
    unit = unit.replace(f"f_{end:x}(", "__fex_end(")
    first = re.search(r"(?m)^void f_[0-9a-f]+\(Cpu \*c\);", unit)
    if first is None:
        return rel, "build", "no function declarations in the unit"
    unit = unit[: first.start()] + "void __fex_end(Cpu *c);\n" + unit[first.start():]
    open(os.path.join(d, "unit.c"), "w").write(unit)
    open(os.path.join(d, "driver.c"), "w").write(driver_c(entry, merged, memdata))
    flags = ["-arch", "arm64", "-O1", "-ffp-contract=off", "-w", "-I", args.rt] + (["-DRT_TSO"] if args.tso else [])
    try:
        r = subprocess.run(["clang", *flags, "driver.c", "unit.c", rt_obj, "-o", "t"], cwd=d, capture_output=True,
                           text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return rel, "build", "clang timeout"
    if r.returncode != 0:
        err = [l for l in r.stderr.splitlines() if "error" in l]
        return rel, "build", (err[0] if err else r.stderr)[:200]
    try:
        r = subprocess.run(["./t", "t.bin"], cwd=d, capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return rel, "crash", "timeout"
    if r.returncode != 0:
        tail = (r.stderr.strip().splitlines() or [""])[-1]
        tail = re.sub(r" \(in f_[0-9a-f]+, [^)]*\)", "", tail)[:160]  # no local temporary paths in the report
        if r.returncode == 3 and "in use" in tail:
            return rel, "skip", "address range taken in this process: " + tail
        return rel, "crash", f"exit {r.returncode} {tail}"
    got = {}
    for line in r.stdout.splitlines():
        t = line.split()
        if t[0] == "R":
            got[("R", int(t[1]))] = [int(t[2], 16)]
        elif t[0] == "X":
            got[("X", int(t[1]))] = [int(x, 16) for x in t[2:]]
    bad = []
    for key, v in want.items():
        g = got.get(key, [])[: len(v)]
        if key[0] == "R" and g and moved(v[0], reloc, high) == g[0]:
            continue  # an address FEX expects, moved up as the test's memory was
        if g != v:
            name = GPRS[key[1]] if key[0] == "R" else f"XMM{key[1]}"
            bad.append(f"{name} want {' '.join(hex(x) for x in v)} got {' '.join(hex(x) for x in g)}")
    if not args.keep:
        shutil.rmtree(d, ignore_errors=True)
    tag = "[moved addresses] " if was_moved else ""
    return (rel, "pass", "") if not bad else (rel, "mismatch", tag + "; ".join(bad)[:400])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asm")
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--only", default="")
    ap.add_argument("--tso", action="store_true", help="build with -DRT_TSO")
    ap.add_argument("--keep", action="store_true", help="keep each test's folder")
    ap.add_argument("--from", dest="from_file", help="only the tests named in a failures file (column 2)")
    ap.add_argument("--failures", default=os.path.join(HERE, "failures.txt"),
                    help="where to write every test that did not pass or skip (default: next to this script)")
    ap.add_argument("--lifter", default=os.environ.get("FEX_LIFT", "fex_lift"))
    args = ap.parse_args()
    work = tempfile.mkdtemp(prefix="fex-asm-")
    args.rt = work
    for h in ("rt.h", "rt_vec.h"):
        if os.path.exists(os.path.join(SRC, h)):
            shutil.copy(os.path.join(SRC, h), work)
    rt_obj = os.path.join(work, "rt_host.o")
    subprocess.run(["clang", "-arch", "arm64", "-O2", "-ffp-contract=off", "-w", "-DIMAGE_BASE=0x140000000ull",
                    "-I", work, "-c", os.path.join(SRC, "rt_host.c"), "-o", rt_obj], check=True)
    tests = []
    for root, dirs, files in os.walk(args.asm):
        top = os.path.relpath(root, args.asm).split(os.sep)[0]
        if top in SKIP_DIRS or top.startswith(("Disabled", "Known_Failures")):
            continue
        tests += [os.path.join(root, f) for f in files if f.endswith(".asm") and args.only in os.path.join(root, f)]
    if args.from_file:
        wanted = {l.split("\t")[1] for l in open(args.from_file) if l.count("\t") >= 1 and not l.startswith("#")}
        tests = [t for t in tests if os.path.relpath(t, args.asm) in wanted]
    tests.sort()
    counts, failed = {}, []
    with cf.ThreadPoolExecutor(args.j) as ex:
        for rel, status, why in ex.map(lambda p: run_one(p, args, rt_obj, work), tests):
            counts[status] = counts.get(status, 0) + 1
            print(f"{status}\t{rel}\t{why}", flush=True)
            if status not in ("pass", "skip"):
                failed.append(f"{status}\t{rel}\t{why}")
    if not args.from_file or failed:
        with open(args.failures, "w") as f:
            f.write("# status\ttest\treason. Re-run only these: run.py <ASM dir> --from failures.txt\n")
            f.write("\n".join(sorted(failed)) + "\n")
    print("TOTAL " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())), file=sys.stderr)
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
