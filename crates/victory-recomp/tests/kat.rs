//! Known-answer tests for instructions Rosetta 2 cannot run (so `diff*.rs` cannot compare them):
//! the 256-bit VAES and VPCLMULQDQ forms, SSE4a `insertq`/`extrq`, and `adcx`/`adox` (SIGILL under
//! Rosetta). Only the lifted arm64 build runs. Oracles: FIPS-197 appendix C.1 for AES-128 (key
//! schedule with `aeskeygenassist`, encrypt, `aesimc` decrypt), a bitwise carry-less multiply and the
//! SDM/AMD definitions written out in Rust, and, for the ymm forms, the already differentially tested
//! xmm forms applied to each half.
#![cfg(target_os = "macos")]
#![allow(unused_variables)]

#[macro_use]
mod common;

use common::*;
use iced_x86::code_asm::*;

fn clmul(a: u64, b: u64) -> u128 {
    (0..64)
        .filter(|i| b >> i & 1 == 1)
        .fold(0u128, |r, i| r ^ (a as u128) << i)
}

fn store_u64s(a: &mut CodeAssembler, off: i32, q: [u64; 2]) -> Result<(), IcedError> {
    for (k, v) in q.iter().enumerate() {
        a.mov(rax, *v)?;
        a.mov(qword_ptr(r8 + off + 8 * k as i32), rax)?;
    }
    Ok(())
}

/// AES-128 as in Intel's AES-NI white paper: expand the key into xmm4..xmm14, encrypt xmm0, store the
/// ciphertext at out+64, decrypt it back with `aesimc` + `aesdec` and store the result at out+96.
fn aes128(a: &mut CodeAssembler, vex: bool) -> Result<(), IcedError> {
    store_u64s(a, 128, [0x0706050403020100, 0x0f0e0d0c0b0a0908])?;
    store_u64s(a, 144, [0x7766554433221100, 0xffeeddccbbaa9988])?;
    a.movdqu(xmm1, xmmword_ptr(r8 + 128))?;
    a.movdqu(xmm0, xmmword_ptr(r8 + 144))?;
    let rk = [
        xmm4, xmm5, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14,
    ];
    a.movdqa(rk[0], xmm1)?;
    macro_rules! step {
        ($rcon:expr) => {
            if vex {
                a.vaeskeygenassist(xmm2, xmm1, $rcon)?;
                a.vpshufd(xmm2, xmm2, 0xff)?;
                a.vpslldq(xmm3, xmm1, 4)?;
                a.vpxor(xmm1, xmm1, xmm3)?;
                a.vpslldq(xmm3, xmm3, 4)?;
                a.vpxor(xmm1, xmm1, xmm3)?;
                a.vpslldq(xmm3, xmm3, 4)?;
                a.vpxor(xmm1, xmm1, xmm3)?;
                a.vpxor(xmm1, xmm1, xmm2)?;
            } else {
                a.aeskeygenassist(xmm2, xmm1, $rcon)?;
                a.pshufd(xmm2, xmm2, 0xff)?;
                a.movdqa(xmm3, xmm1)?;
                a.pslldq(xmm3, 4)?;
                a.pxor(xmm1, xmm3)?;
                a.pslldq(xmm3, 4)?;
                a.pxor(xmm1, xmm3)?;
                a.pslldq(xmm3, 4)?;
                a.pxor(xmm1, xmm3)?;
                a.pxor(xmm1, xmm2)?;
            }
        };
    }
    for (r, rc) in [1, 2, 4, 8, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36]
        .into_iter()
        .enumerate()
    {
        step!(rc);
        a.movdqa(rk[r + 1], xmm1)?;
    }
    a.pxor(xmm0, rk[0])?;
    for k in &rk[1..10] {
        if vex {
            a.vaesenc(xmm0, xmm0, *k)?
        } else {
            a.aesenc(xmm0, *k)?
        }
    }
    if vex {
        a.vaesenclast(xmm0, xmm0, rk[10])?
    } else {
        a.aesenclast(xmm0, rk[10])?
    }
    a.movdqu(xmmword_ptr(r8 + 64), xmm0)?;
    a.pxor(xmm0, rk[10])?;
    for k in rk[1..10].iter().rev() {
        if vex {
            a.vaesimc(xmm1, *k)?;
            a.vaesdec(xmm0, xmm0, xmm1)?;
        } else {
            a.aesimc(xmm1, *k)?;
            a.aesdec(xmm0, xmm1)?;
        }
    }
    if vex {
        a.vaesdeclast(xmm0, xmm0, rk[0])?
    } else {
        a.aesdeclast(xmm0, rk[0])?
    }
    a.movdqu(xmmword_ptr(r8 + 96), xmm0)?;
    a.ret()
}

#[test]
fn aes128_fips197_known_answer() {
    if !have_tools() {
        return;
    }
    let cases = vec![
        case("kat", "aes_legacy", Kind::Int, |a, _| aes128(a, false)),
        case("kat", "aes_vex", Kind::Int, |a, _| aes128(a, true)),
    ];
    let lines = run_arm_only("kat_aes", cases);
    assert_eq!(lines.len(), 600);
    for l in &lines {
        assert_eq!(
            [l.w[8], l.w[9]],
            [0x30047b6ad8e0c469, 0x5ac5b47080b7cdd8],
            "{} ciphertext",
            l.name
        );
        assert_eq!(
            [l.w[12], l.w[13]],
            [0x7766554433221100, 0xffeeddccbbaa9988],
            "{} decrypted",
            l.name
        );
    }
}

/// A ymm instruction against the same xmm instruction on each half.
#[test]
fn vaes_and_vpclmulqdq_ymm_equal_two_xmm() {
    if !have_tools() {
        return;
    }
    let mut v = vec![];
    macro_rules! y {
        ($($op:ident),*) => { $(
            vcase(&mut v, "kat", stringify!($op).to_string(), Pre::Int, |a| {
                a.$op(ymm0, ymm1, ymm2)?;
                a.$op(xmm6, xmm1, xmm2)?;
                a.vextracti128(xmm7, ymm1, 1)?;
                a.vextracti128(xmm8, ymm2, 1)?;
                a.$op(xmm7, xmm7, xmm8)?;
                a.vinserti128(ymm4, ymm6, xmm7, 1)
            });
        )* };
    }
    y!(vaesenc, vaesenclast, vaesdec, vaesdeclast);
    for imm in [0x00, 0x01, 0x10, 0x11] {
        vcase(
            &mut v,
            "kat",
            format!("vpclmulqdq{imm}"),
            Pre::Int,
            move |a| {
                a.vpclmulqdq(ymm0, ymm1, ymm2, imm)?;
                a.vpclmulqdq(xmm6, xmm1, xmm2, imm)?;
                a.vextracti128(xmm7, ymm1, 1)?;
                a.vextracti128(xmm8, ymm2, 1)?;
                a.vpclmulqdq(xmm7, xmm7, xmm8, imm)?;
                a.vinserti128(ymm4, ymm6, xmm7, 1)
            },
        );
    }
    let mut nonzero = 0;
    for l in run_arm_only("kat_ymm", v) {
        // ymm0 is stored at out+64 (w[8..12]), the two-xmm composition (ymm4) at out+96 (w[12..16]).
        assert_eq!(
            l.w[8..12],
            l.w[12..16],
            "{} (inputs {:#x} {:#x})",
            l.name,
            l.a,
            l.b
        );
        nonzero += l.w[8..12].iter().any(|&x| x != 0) as usize;
    }
    assert!(nonzero > 2000);
}

#[test]
fn pclmulqdq_matches_bitwise_reference() {
    if !have_tools() {
        return;
    }
    let case_for = |name: &'static str, imm: i32| {
        case("kat", name, Kind::Int, move |a, _| {
            a.movq(xmm0, rcx)?;
            a.pinsrq(xmm0, rdx, 1)?;
            a.movq(xmm1, rdx)?;
            a.pinsrq(xmm1, rcx, 1)?;
            a.pclmulqdq(xmm0, xmm1, imm)?;
            a.movdqu(xmmword_ptr(r8 + 64), xmm0)?;
            a.ret()
        })
    };
    let cases = vec![
        case_for("c00", 0x00),
        case_for("c01", 0x01),
        case_for("c10", 0x10),
        case_for("c11", 0x11),
    ];
    for l in run_arm_only("kat_clmul", cases) {
        // xmm0 = (a, b), xmm1 = (b, a): imm bit 0 picks xmm0's qword, bit 4 xmm1's.
        let (x, y) = match l.name.as_str() {
            "c00" => (l.a, l.b),
            "c01" => (l.b, l.b),
            "c10" => (l.a, l.a),
            _ => (l.b, l.a),
        };
        let want = clmul(x, y);
        assert_eq!(
            [l.w[8], l.w[9]],
            [want as u64, (want >> 64) as u64],
            "{} {:#x} {:#x}",
            l.name,
            l.a,
            l.b
        );
    }
}

#[test]
fn sse4a_insertq_extrq_known_answers() {
    if !have_tools() {
        return;
    }
    let mut cases = vec![];
    // (len, idx) immediates; len 0 means 64.
    let shapes = [
        (8u8, 4u8),
        (16, 8),
        (1, 63),
        (32, 0),
        (0, 0),
        (63, 1),
        (5, 17),
    ];
    for (k, &(len, idx)) in shapes.iter().enumerate() {
        cases.push(case(
            "kat",
            format!("insq_imm{k}"),
            Kind::Int,
            move |a, _| {
                a.movq(xmm0, rcx)?;
                a.movq(xmm1, rdx)?;
                a.insertq_4(xmm0, xmm1, len as i32, idx as i32)?;
                a.movq(qword_ptr(r8 + 64), xmm0)?;
                a.ret()
            },
        ));
        cases.push(case(
            "kat",
            format!("insq_reg{k}"),
            Kind::Int,
            move |a, _| {
                a.movq(xmm0, rcx)?;
                a.movq(xmm1, rdx)?;
                a.mov(rax, (len as u64) | (idx as u64) << 8)?;
                a.pinsrq(xmm1, rax, 1)?;
                a.insertq(xmm0, xmm1)?;
                a.movq(qword_ptr(r8 + 64), xmm0)?;
                a.ret()
            },
        ));
        cases.push(case(
            "kat",
            format!("extq_imm{k}"),
            Kind::Int,
            move |a, _| {
                a.movq(xmm0, rcx)?;
                a.extrq_3(xmm0, len as i32, idx as i32)?;
                a.movq(qword_ptr(r8 + 64), xmm0)?;
                a.ret()
            },
        ));
        cases.push(case(
            "kat",
            format!("extq_reg{k}"),
            Kind::Int,
            move |a, _| {
                a.movq(xmm0, rcx)?;
                a.mov(rax, (len as u64) | (idx as u64) << 8)?;
                a.movq(xmm1, rax)?;
                a.extrq(xmm0, xmm1)?;
                a.movq(qword_ptr(r8 + 64), xmm0)?;
                a.ret()
            },
        ));
    }
    for l in run_arm_only("kat_sse4a", cases) {
        let k: usize = l.name[l.name.len() - 1..].parse().unwrap();
        let (len, idx) = shapes[k];
        let width = if len == 0 { 64 } else { len as u32 };
        let low = |n: u32| if n >= 64 { !0u64 } else { (1u64 << n) - 1 };
        let want = if l.name.starts_with("insq") {
            let m = low(width) << idx;
            (l.a & !m) | ((l.b << idx) & m)
        } else {
            (l.a >> idx) & low(width)
        };
        assert_eq!(l.w[8], want, "{} {:#x} {:#x}", l.name, l.a, l.b);
    }
    // Two hand-checked vectors, independent of the formula above.
    let insert = |dst: u64, src: u64, len: u32, idx: u32| {
        let m = ((1u64 << len) - 1) << idx;
        (dst & !m) | ((src << idx) & m)
    };
    assert_eq!(insert(!0, 0, 8, 4), 0xffff_ffff_ffff_f00f);
    assert_eq!((0x1234_5678_9abc_def0u64 >> 8) & 0xffff, 0xbcde);
}

#[test]
fn adcx_adox_known_answers() {
    if !have_tools() {
        return;
    }
    // cf/of input chosen by the snippet name: cmp sets CF=1 (0 < 1) or CF=0; `mov r9, -1; add r9, r9` sets CF.
    let mut cases = vec![];
    for (name, adox) in [("adcx", false), ("adox", true)] {
        for cin in [0, 1] {
            for bits in [32, 64] {
                cases.push(case(
                    "kat",
                    format!("{name}_{cin}_{bits}"),
                    Kind::Int,
                    move |a, _| {
                        // Put `cin` in CF (adcx) or OF (adox) without disturbing the other flag:
                        // CF: cmp eax,ebx; OF: add of two large positives.
                        a.xor(eax, eax)?;
                        if adox {
                            a.mov(r9, 0x7fff_ffff_ffff_ffffu64)?;
                            if cin == 1 {
                                a.add(r9, r9)?
                            } else {
                                a.add(r9, 0)?
                            }
                        } else if cin == 1 {
                            a.cmp(eax, 1)?;
                        } else {
                            a.cmp(eax, 0)?;
                        }
                        a.mov(rax, rcx)?;
                        match (adox, bits) {
                            (false, 64) => a.adcx(rax, rdx)?,
                            (false, _) => a.adcx(eax, edx)?,
                            (true, 64) => a.adox(rax, rdx)?,
                            (true, _) => a.adox(eax, edx)?,
                        }
                        fl(a, "co")?;
                        done(a)
                    },
                ));
            }
        }
    }
    for l in run_arm_only("kat_adx", cases) {
        let p: Vec<&str> = l.name.split('_').collect();
        let (adox, cin, bits): (bool, u64, u32) =
            (p[0] == "adox", p[1].parse().unwrap(), p[2].parse().unwrap());
        let (a, b) = if bits == 64 {
            (l.a as u128, l.b as u128)
        } else {
            (l.a as u32 as u128, l.b as u32 as u128)
        };
        let s = a + b + cin as u128;
        let (res, cout) = if bits == 64 {
            (s as u64, (s >> 64) as u8)
        } else {
            (s as u32 as u64, (s >> 32) as u8)
        };
        assert_eq!(l.w[1], res, "{} {:#x} {:#x}", l.name, l.a, l.b);
        let flags = l.w[0].to_le_bytes();
        // adcx writes CF only, adox OF only: the other flag keeps its setup value.
        let (cf, of) = (flags[0], flags[3]);
        if adox {
            assert_eq!(of, cout, "{} OF", l.name);
        } else {
            assert_eq!(cf, cout, "{} CF", l.name);
        }
    }
}

/// A 32-bit `cmpxchg` writes the accumulator only when the compare fails: one that succeeds leaves the top of RAX
/// (SDM/APM; FEX's `FEX_bugs/cmpxchg` on hardware). Rosetta 2 zero-extends RAX either way, so `diff_bits.rs`
/// cannot check this. A failed compare does not write a register destination either (FEX's `TwoByte/0F_B0_11`).
/// Memory and register forms, hit and miss.
#[test]
fn cmpxchg32_writes_eax_only_when_the_compare_fails() {
    const TOP: u64 = 0x4142_4344_0000_0000;
    let mut v = vec![];
    for (n, hit) in [("hit", true), ("miss", false)] {
        v.push(case("cmpxchg32", format!("mem_{n}"), Kind::Int, move |a, _| {
            a.mov(dword_ptr(r8 + 64), 0x1234_5678)?;
            a.mov(rax, TOP | if hit { 0x1234_5678 } else { 0x9abc })?;
            a.mov(ecx, 0x5555_5555)?;
            a.lock().cmpxchg(dword_ptr(r8 + 64), ecx)?;
            a.mov(qword_ptr(r8 + 16), rax)?;
            a.mov(eax, dword_ptr(r8 + 64))?;
            done(a)
        }));
        v.push(case("cmpxchg32", format!("reg_{n}"), Kind::Int, move |a, _| {
            a.mov(rdx, TOP | 0x1234_5678)?;
            a.mov(rax, TOP | if hit { 0x1234_5678 } else { 0x9abc })?;
            a.mov(ecx, 0x5555_5555)?;
            a.cmpxchg(edx, ecx)?;
            a.mov(qword_ptr(r8 + 16), rax)?;
            a.mov(rax, rdx)?;
            done(a)
        }));
    }
    for l in run_arm_only("kat_cmpxchg32", v) {
        // w[1]: the destination after (done stores rax at +8), w[2]: RAX after the cmpxchg.
        // A register destination keeps its top on a miss (not written); the memory one is a dword.
        let (dest, acc) = (l.w[1], l.w[2]);
        let reg = l.name.starts_with("reg");
        if l.name.ends_with("hit") {
            assert_eq!(acc, TOP | 0x1234_5678, "{}: a compare that succeeds keeps RAX", l.name);
            assert_eq!(dest, 0x5555_5555, "{}: the source is stored (zero-extended)", l.name);
        } else {
            assert_eq!(acc, 0x1234_5678, "{}: a failed compare loads EAX, zero-extended", l.name);
            let kept = if reg { TOP | 0x1234_5678 } else { 0x1234_5678 };
            assert_eq!(dest, kept, "{}: the destination is not written", l.name);
        }
    }
}

/// SSE4a `insertq`/`extrq` clear the high qword of the destination (AMD: undefined; hardware, per FEX's SSE4a tests
/// on AMD hosts: zero). The other SSE4a test checks only the low qword. Immediate and register forms.
#[test]
fn sse4a_insertq_extrq_clear_the_high_qword() {
    const HIGH: u64 = 0x2b57_7431_3a97_4886;
    let mut v = vec![];
    for form in ["insq_imm", "insq_reg", "extq_imm", "extq_reg"] {
        v.push(case("sse4a", form, Kind::Int, move |a, _| {
            a.mov(rax, 0x4142_4344_4546_4748u64)?;
            a.movq(xmm0, rax)?;
            a.mov(rax, HIGH)?;
            a.pinsrq(xmm0, rax, 1)?;
            a.mov(rax, 0x1111_2222_3333_4444u64)?;
            a.movq(xmm1, rax)?;
            match form {
                "insq_imm" => a.insertq_4(xmm0, xmm1, 16, 8)?,
                "insq_reg" => {
                    a.mov(rax, 16u64 | 8 << 8)?;
                    a.pinsrq(xmm1, rax, 1)?;
                    a.insertq(xmm0, xmm1)?
                }
                "extq_imm" => a.extrq_3(xmm0, 16, 8)?,
                _ => {
                    a.mov(rax, 16u64 | 8 << 8)?;
                    a.movq(xmm1, rax)?;
                    a.extrq(xmm0, xmm1)?
                }
            }
            a.movdqu(xmmword_ptr(r8 + 64), xmm0)?;
            a.ret()
        }));
    }
    for l in run_arm_only("kat_sse4a_high", v) {
        assert_eq!(l.w[9], 0, "{}: the high qword is cleared", l.name);
    }
}

/// MXCSR: `ldmxcsr` sets the rounding control and FTZ/DAZ for what follows (`cvtss2si`, `vroundss` with immediate
/// bit 2, a product that would be a denormal), `stmxcsr` reads the value back. The inputs come from the run-time
/// argument (k = a & 0xff, then k + 0.5 and -(k + 0.5)): clang folds constants with the default rounding mode
/// (no -frounding-math), so constant inputs would not show it. Rosetta 2 has MXCSR, but `diff_forms` skips these
/// as they change state for the rest of a run; each case here restores 0x1f80.
#[test]
fn ldmxcsr_sets_the_rounding_mode_and_flush_to_zero() {
    const CASES: [(&str, u32); 5] =
        [("nearest", 0x1f80), ("down", 0x3f80), ("up", 0x5f80), ("zero", 0x7f80), ("ftz_daz", 0x9fc0)];
    let mut v = vec![];
    for &(name, mxcsr) in &CASES {
        v.push(case("mxcsr", name, Kind::Int, move |a, _| {
            a.mov(dword_ptr(r8 + 128), mxcsr)?;
            a.vldmxcsr(dword_ptr(r8 + 128))?;
            a.movzx(ecx, cl)?; // k = a & 0xff, at run time
            a.vcvtsi2ss(xmm0, xmm0, ecx)?;
            a.mov(eax, 0x3f00_0000u32)?; // 0.5
            a.vmovd(xmm5, eax)?;
            a.vaddss(xmm0, xmm0, xmm5)?; // k + 0.5, exact
            a.vcvtss2si(rax, xmm0)?;
            a.mov(qword_ptr(r8 + 16), rax)?;
            a.vxorps(xmm2, xmm2, xmm2)?;
            a.vsubss(xmm2, xmm2, xmm0)?; // -(k + 0.5)
            a.vcvtss2si(rax, xmm2)?;
            a.mov(qword_ptr(r8 + 24), rax)?;
            a.vroundss(xmm1, xmm1, xmm0, 4)?;
            a.vmovd(eax, xmm1)?;
            a.mov(qword_ptr(r8 + 32), rax)?;
            a.add(ecx, 1)?;
            a.vcvtsi2ss(xmm3, xmm3, ecx)?; // k + 1, 1..256
            a.mov(eax, 0x0080_0000u32)?; // 2^-126, the smallest normal
            a.vmovd(xmm4, eax)?;
            a.mov(eax, 0x3b80_0000u32)?; // 2^-8
            a.vmovd(xmm6, eax)?;
            a.vmulss(xmm3, xmm3, xmm4)?; // (k + 1) * 2^-126: still normal
            a.vmulss(xmm3, xmm3, xmm6)?; // (k + 1) * 2^-134: a denormal at run time, 0 with FTZ
            a.vmovd(eax, xmm3)?;
            a.mov(qword_ptr(r8 + 40), rax)?;
            a.vstmxcsr(dword_ptr(r8 + 48))?;
            a.mov(dword_ptr(r8 + 128), 0x1f80)?;
            a.vldmxcsr(dword_ptr(r8 + 128))?;
            a.xor(eax, eax)?;
            a.ret()
        }));
    }
    for l in run_arm_only("kat_mxcsr", v) {
        let &(name, mxcsr) = CASES.iter().find(|c| c.0 == l.name).unwrap();
        let k = (l.a & 0xff) as i64;
        let even_up = k + (k & 1); // k + 0.5 to nearest even
        let (pos, neg, round) = match name {
            "down" => (k, -k - 1, k),
            "up" => (k + 1, -k, k + 1),
            "zero" => (k, -k, k),
            _ => (even_up, -even_up, even_up),
        };
        // (k + 1) * 2^-134 in units of 2^-149; a denormal (flushed with FTZ) unless k + 1 = 256, which is 2^-126.
        let exact = ((k + 1) as u32) << 15;
        let product = if name == "ftz_daz" && k + 1 < 256 { 0 } else { exact };
        assert_eq!(l.w[2] as i64, pos, "{name} k={k}: cvtss2si k + 0.5");
        assert_eq!(l.w[3] as i64, neg, "{name} k={k}: cvtss2si -(k + 0.5)");
        assert_eq!(f32::from_bits(l.w[4] as u32), round as f32, "{name} k={k}: vroundss with immediate bit 2");
        assert_eq!(l.w[5] as u32, product, "{name} k={k}: a denormal product");
        assert_eq!(l.w[6] as u32, mxcsr, "{name}: stmxcsr reads back what ldmxcsr wrote");
    }
}
