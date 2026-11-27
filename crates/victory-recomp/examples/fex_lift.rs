//! Lifts one flat x86-64 test image (a FEX `unittests/ASM` test assembled by `tools/fex-asm/run.py`)
//! into one C unit, for checking the lifter against FEX's expected register results.
//!
//! `cargo run -p victory-recomp --example fex_lift -- <image.bin> <entry rva> <end rva> <unit.c>`
//!
//! Functions are the entry, every direct call target and every RIP-relative `lea` target that decodes
//! as code up to a return or jump. Each holds the instructions reachable from its start (data placed
//! between them is never decoded). `end` (where the test's `hlt` jumps) is a function name the driver
//! defines itself, so it is not lifted. Prints the entry's C name; lift failures go to stderr, exit 1.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind};
use victory_recomp::lift::{Ctx, FuncIn, lift_unit};

const BASE: u64 = 0x1_4000_0000;

fn decode_at(blob: &[u8], va: u64) -> Option<Instruction> {
    let off = usize::try_from(va.checked_sub(BASE)?).ok()?;
    let bytes = blob.get(off..)?;
    let mut d = Decoder::with_ip(64, bytes, va, DecoderOptions::NONE);
    let i = d.decode();
    (!i.is_invalid()).then_some(i)
}

/// Instructions reachable from `start` without leaving through a call, return or jump to a function.
/// `None` when an invalid encoding is reachable. New direct call targets go to `found`.
fn reachable(blob: &[u8], start: u64, starts: &BTreeSet<u64>, found: &mut BTreeSet<u64>) -> Option<Vec<Instruction>> {
    let mut seen: BTreeMap<u64, Instruction> = BTreeMap::new();
    let mut work = VecDeque::from([start]);
    while let Some(va) = work.pop_front() {
        if seen.contains_key(&va) {
            continue;
        }
        let i = decode_at(blob, va)?;
        seen.insert(va, i);
        let near = matches!(i.op0_kind(), OpKind::NearBranch64);
        let to = |t: u64, work: &mut VecDeque<u64>| {
            if !starts.contains(&t) || t == start {
                work.push_back(t);
            }
        };
        match i.flow_control() {
            FlowControl::Next | FlowControl::IndirectCall => work.push_back(i.next_ip()),
            FlowControl::Call => {
                if near {
                    found.insert(i.near_branch_target());
                }
                work.push_back(i.next_ip());
            }
            FlowControl::ConditionalBranch => {
                if near {
                    to(i.near_branch_target(), &mut work);
                }
                work.push_back(i.next_ip());
            }
            FlowControl::UnconditionalBranch if near => to(i.near_branch_target(), &mut work),
            _ => {}
        }
        if i.is_ip_rel_memory_operand() && i.mnemonic() == Mnemonic::Lea {
            found.insert(i.ip_rel_memory_address());
        }
    }
    Some(seen.into_values().collect())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, image, entry, end, out] = args.as_slice() else {
        eprintln!("usage: fex_lift <image.bin> <entry rva> <end rva> <unit.c>");
        std::process::exit(2);
    };
    let parse = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex rva");
    let blob = std::fs::read(image).expect("read image");
    let (entry, end) = (BASE + parse(entry), BASE + parse(end));

    // Grow the function set until every call (and lea) target is a start.
    let mut starts = BTreeSet::from([entry, end]);
    // Targets that did not decode as code: never tried again, so the search ends.
    let mut rejected: BTreeSet<u64> = BTreeSet::new();
    let mut bodies: BTreeMap<u64, Vec<Instruction>> = BTreeMap::new();
    loop {
        let mut found = BTreeSet::new();
        bodies.clear();
        for &s in starts.iter().filter(|&&s| s != end) {
            match reachable(&blob, s, &starts, &mut found) {
                Some(ins) => {
                    bodies.insert(s, ins);
                }
                // A lea of data is not code: drop it. The entry must decode.
                None if s == entry => {
                    eprintln!("invalid instruction reachable from the entry");
                    std::process::exit(1);
                }
                None => {}
            }
        }
        let decodes = |&t: &u64| decode_at(&blob, t).is_some();
        let new: Vec<u64> =
            found.iter().filter(|t| !starts.contains(t) && !rejected.contains(t) && decodes(t)).copied().collect();
        let dropped: Vec<u64> = starts.iter().filter(|s| **s != end && !bodies.contains_key(s)).copied().collect();
        if new.is_empty() && dropped.is_empty() {
            break;
        }
        starts.extend(new);
        for d in dropped {
            starts.remove(&d);
            rejected.insert(d);
        }
    }

    let fins: Vec<FuncIn> = bodies
        .iter()
        .map(|(&b, ins)| FuncIn {
            begin_va: b,
            end_va: ins.last().map_or(b + 1, Instruction::next_ip),
            ins,
            tables: BTreeMap::new(),
            extra: vec![],
            landing_pads: vec![],
            entries: vec![],
        })
        .collect();
    let is_func = |va: u64| starts.contains(&va);
    let unit = lift_unit(&Ctx { image_base: BASE, is_func: &is_func }, &fins);
    std::fs::write(out, &unit.c).expect("write unit");
    if !unit.failed.is_empty() {
        for (va, e) in &unit.failed {
            eprintln!("lift {:#x}: {e}", va - BASE);
        }
        std::process::exit(1);
    }
    println!("f_{:x}", entry - BASE);
}
