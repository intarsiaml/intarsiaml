//! Lane ink-m-moe: µs per call and effective GB/s of the Inkling-2-Mini expert kernels at the real shape (H 2304, I 1152,
//! 128 experts, top-8): NVFP4 situ (`moe_experts_situ_bf16`) and MXFP8 situ (`moe_experts_mxfp8_bf16`), decode rows 1 / 4 /
//! 16 under each decode policy, and a 2048-row prefill chunk. Random routing (distinct top-8 per token, uniform over the
//! experts): the expected union is 8 / 29.1 / 82.4 experts at 1 / 4 / 16 rows; the bytes counted are the call's actual
//! union x the expert bytes (NVFP4 4.479 MB, MXFP8 8.211 MB). Several layer copies of the weights rotate (> SLC) and every
//! call has its own routing; wall time of a synced batch (host encoding overlaps the GPU).
//!
//!   cargo run --release -p intarsia-backend-metal --example inkmoe_bench [-- nv|mx] [rows ...]
//!
//! `INKMOE_ROUTES=<file>:<P1>,<P2>,...` (lane ink-mtp): real routing instead of the random one. The file is i16 expert ids
//! `[48 visits, P_i positions, 8]` per text, one after another (the oracle's `expert_ids`, tools/inkling2_dspark_ref.py); a
//! T-row call takes T consecutive positions of one visit of one text, as a verify pass does.
//! `INKMOE_POOL=<u>`: draw every token's experts from one random pool of u per call (smaller unions, more pairs per expert).
//!
//! `INKMOE_DNFORMS=base,dn3,g1,r2,s16,r2s,xc,r2x` (lane ink-metal-mdown, NVFP4, 2..=16 rows): the down forms in one process,
//! interleaved per round (`INKMOE_ROUNDS`, default 7) instead of the policy list: each bitwise form first checked against
//! `base` on the full call (output bytes), then down-only (`INKMOE_PROBE` 2) and full-call us per form per round.
//!
//! Run it inside a fleetq slot (`fleetq run --host endor --quiet gpu,cpu --mem 8 ...`).

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("inkmoe_bench needs macOS / Metal");
}

#[cfg(target_os = "macos")]
fn main() {
    use intarsia_backend_metal::bench::Rng;
    use intarsia_backend_metal::inkmoe::{set_dnf_threads, set_policy, set_probe, Policy};
    use intarsia_backend_metal::MetalBackend;
    use intarsia_core::backend::{Backend, Buffer, MemKind, TensorRef};
    use intarsia_core::{DType, HostTensor, Op, OpAttrs, OpCall, ShapeInfo};
    use std::time::Instant;

    const E: usize = 128;
    const K: usize = 8;
    const H: usize = 2304;
    const I: usize = 1152;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let fmts: Vec<&str> = if args.iter().any(|a| a == "nv" || a == "mx") {
        args.iter().filter(|a| *a == "nv" || *a == "mx").map(|s| s.as_str()).collect()
    } else {
        vec!["nv", "mx"]
    };
    let rows: Vec<usize> = {
        let r: Vec<usize> = args.iter().filter_map(|a| a.parse().ok()).collect();
        if r.is_empty() {
            vec![1, 4, 16, 2048]
        } else {
            r
        }
    };
    if let Some(n) = std::env::var("INKMOE_DNF_THREADS").ok().and_then(|v| v.parse().ok()) {
        set_dnf_threads(n);
    }
    // real routing: per text, ids [48][P][8]
    let routes: Option<Vec<(usize, Vec<i16>)>> = std::env::var("INKMOE_ROUTES").ok().map(|v| {
        let (f, ps) = v.split_once(':').expect("INKMOE_ROUTES=<file>:<P1>,<P2>,...");
        let raw = std::fs::read(f).expect("routes file");
        let all: Vec<i16> = raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let mut off = 0;
        ps.split(',')
            .map(|p| {
                let p: usize = p.parse().unwrap();
                let n = 48 * p * K;
                let seg = all[off..off + n].to_vec();
                off += n;
                (p, seg)
            })
            .collect()
    });
    let be = MetalBackend::new().expect("metal backend");
    let ks = be.kernels();
    let t = |b: &Buffer, dt: DType, shape: &[usize]| TensorRef {
        buf: b.clone(),
        offset: 0,
        dtype: dt,
        shape: shape.to_vec(),
    };
    let fill = |bytes: usize, seed: u64, f: &dyn Fn(u64) -> u8| -> Buffer {
        let mut r = Rng(seed | 1);
        let v: Vec<u8> = (0..bytes).map(|_| f(r.next_u64())).collect();
        let b = be.alloc(bytes, MemKind::Device).unwrap();
        be.upload(&b, 0, &v, 0).unwrap();
        b
    };
    // e2m1 nibbles (no NaN issue), e4m3 scales around 2^-4, e4m3 weights with exponents 4..=10, E8M0 scales 116..=119
    let nib = |r: u64| (r >> 40) as u8;
    let nvsc = |r: u64| 0x28 + ((r >> 40) % 8) as u8;
    let e4 = |r: u64| ((r >> 33) & 0x80) as u8 | ((4 + (r >> 41) % 7) as u8) << 3 | ((r >> 50) & 7) as u8;
    let e8 = |r: u64| 116 + ((r >> 40) % 4) as u8;
    for fmt in fmts {
        let mx = fmt == "mx";
        let layers = if mx { 3 } else { 5 };
        let ebytes = if mx { 8_211_456usize } else { 4_478_976 };
        println!(
            "== {} experts, {layers} layer copies of {:.0} MB",
            if mx { "MXFP8" } else { "NVFP4" },
            (E * ebytes) as f64 / 1e6
        );
        let w: Vec<Vec<TensorRef>> = (0..layers)
            .map(|l| {
                let s = 1000 * l as u64;
                if mx {
                    vec![
                        t(&fill(E * 2 * I * H, s + 1, &e4), DType::Fp8E4m3, &[E, 2 * I, H]),
                        t(&fill(E * 2 * I * H / 32, s + 2, &e8), DType::U8, &[E, 2 * I, H / 32]),
                        t(&fill(E * H * I, s + 3, &e4), DType::Fp8E4m3, &[E, H, I]),
                        t(&fill(E * H * I / 32, s + 4, &e8), DType::U8, &[E, H, I / 32]),
                    ]
                } else {
                    let gs = be.alloc(E * 12, MemKind::Device).unwrap();
                    be.upload(
                        &gs,
                        0,
                        &vec![0.05f32; E * 3].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                        0,
                    )
                    .unwrap();
                    vec![
                        t(&fill(E * 2 * I * H / 2, s + 1, &nib), DType::U8, &[E, 2 * I, H / 2]),
                        t(&fill(E * 2 * I * H / 16, s + 2, &nvsc), DType::Fp8E4m3, &[E, 2 * I, H / 16]),
                        t(&fill(E * H * I / 2, s + 3, &nib), DType::U8, &[E, H, I / 2]),
                        t(&fill(E * H * I / 16, s + 4, &nvsc), DType::Fp8E4m3, &[E, H, I / 16]),
                        t(&gs, DType::F32, &[E, 3]),
                    ]
                }
            })
            .collect();
        let kname = if mx { "moe_experts_mxfp8_bf16" } else { "moe_experts_situ_bf16" };
        let kern = ks.iter().find(|k| k.name == kname).unwrap().clone();
        for &tr in &rows {
            let ncalls = if tr > 64 { 6 } else { 48 };
            let mut rng = intarsia_core::rng::SplitMix64::new(0x1a4b ^ tr as u64);
            let xb = be.alloc(tr * H * 2, MemKind::Device).unwrap();
            let xv: Vec<f32> = rng.normal_vec(tr * H, 1.0);
            be.upload(&xb, 0, &HostTensor::from_f32_as(DType::Bf16, &[tr, H], &xv).data, 0).unwrap();
            let out = be.alloc(tr * H * 2, MemKind::Device).unwrap();
            let mut unions = Vec::new();
            let calls: Vec<OpCall> = (0..ncalls)
                .map(|c| {
                    // INKMOE_POOL=<u> (lane ink-batch): every token's top-K drawn from one random pool of u experts per
                    // call, so the union shrinks toward u (real text at 16 rows: ~62; the bench's random ids: ~23)
                    let pool = std::env::var("INKMOE_POOL")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .filter(|&u| u >= K && u < E);
                    let (mut ids, ws) = match pool {
                        None => intarsia_core::quant::cases::random_routing(&mut rng, tr, E, K),
                        Some(u) => {
                            let (sub, _) = intarsia_core::quant::cases::random_routing(&mut rng, 1, E, u);
                            let sub = sub.to_i32().unwrap();
                            let (ids, ws) = intarsia_core::quant::cases::random_routing(&mut rng, tr, u, K);
                            let mapped: Vec<i32> = ids.to_i32().unwrap().iter().map(|&j| sub[j as usize]).collect();
                            (HostTensor::from_i32(&[tr, K], &mapped), ws)
                        }
                    };
                    if let Some(rs) = &routes {
                        // T consecutive positions of one visit of one text
                        let (p, seg) = &rs[(rng.next_u64() as usize) % rs.len()];
                        let (v, s0) = ((rng.next_u64() as usize) % 48, (rng.next_u64() as usize) % (p - tr.min(*p) + 1));
                        let picked: Vec<i32> = (0..tr * K).map(|j| seg[(v * p + s0 + j / K) * K + j % K] as i32).collect();
                        ids = HostTensor::from_i32(&[tr, K], &picked);
                    }
                    let mut seen = [false; E];
                    for &id in &ids.to_i32().unwrap() {
                        seen[id as usize] = true;
                    }
                    unions.push(seen.iter().filter(|&&s| s).count());
                    let ib = be.alloc(tr * K * 4, MemKind::Device).unwrap();
                    be.upload(&ib, 0, &ids.data, 0).unwrap();
                    let wb = be.alloc(tr * K * 4, MemKind::Device).unwrap();
                    let w8: Vec<f32> = ws.to_f32().iter().map(|v| v * 8.0).collect();
                    be.upload(&wb, 0, &HostTensor::from_f32(&[tr, K], &w8).data, 0).unwrap();
                    let mut ins =
                        vec![t(&xb, DType::Bf16, &[tr, H]), t(&ib, DType::I32, &[tr, K]), t(&wb, DType::F32, &[tr, K])];
                    ins.extend(w[c % layers].iter().cloned());
                    let mut a = OpAttrs { top_k: K, ..OpAttrs::default() };
                    (a.ink.situ, a.ink.gate_cap, a.ink.up_cap) = (true, 4.0, 25.0);
                    let op = if mx { Op::MoeExpertsMxfp8 } else { Op::MoeExperts };
                    let mut call = OpCall::new(op, ins, vec![t(&out, DType::Bf16, &[tr, H])], a);
                    call.check().unwrap();
                    let need = kern.scratch_bytes(&ShapeInfo::from_call(&call));
                    call.scratch =
                        Some(TensorRef::new(be.alloc(need.max(16), MemKind::Device).unwrap(), DType::U8, &[need]));
                    call
                })
                .collect();
            let mean_union = unions.iter().sum::<usize>() as f64 / unions.len() as f64;
            let pols: &[Policy] = if tr == 1 {
                &[Policy::Auto, Policy::Union, Policy::Pair, Policy::Fused]
            } else if tr <= 16 {
                &[Policy::Auto, Policy::Union, Policy::Pair, Policy::Fused, Policy::UnionFused]
            } else {
                &[Policy::Auto]
            };
            let probes: &[u8] = if std::env::var("INKMOE_PROBE").is_ok() && tr <= 16 { &[0, 1, 2] } else { &[0] };
            if tr > 16 {
                // lane ink-prefill: the grouped prefill forms x timing probes (INKMOE_NAX2_FORMS, INKMOE_NAXSKIPS)
                use intarsia_backend_metal::inkprefill::set_form;
                #[cfg(feature = "ink-probe")]
                use intarsia_backend_metal::inkprefill::set_skip;
                let list = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
                let forms = list("INKMOE_NAX2_FORMS", "0");
                let skips = list("INKMOE_NAXSKIPS", "0");
                let flops = (tr * K) as f64 * 2.0 * (H * 2 * I + I * H) as f64;
                for form in forms.split(',') {
                    for skip in skips.split(',') {
                        set_form(Some(form));
                        #[cfg(feature = "ink-probe")]
                        set_skip(skip.parse().unwrap());
                        #[cfg(not(feature = "ink-probe"))]
                        assert!(skip == "0", "INKMOE_NAXSKIPS needs the ink-probe feature");
                        let run = |reps: usize| {
                            for r in 0..reps {
                                be.launch(kname, &calls[r % ncalls], 0).unwrap();
                            }
                            be.synchronize(0).unwrap();
                        };
                        run(ncalls.min(4));
                        let mut v = Vec::new();
                        for _ in 0..5 {
                            let t0 = Instant::now();
                            run(12);
                            v.push(t0.elapsed().as_secs_f64() / 12.0 * 1e6);
                        }
                        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        println!(
                            "{fmt} T={tr:5} form {form:14} skip {skip} {:9.1} us/call (min {:8.1})  {:5.1} TFLOP/s of the full call",
                            v[2],
                            v[0],
                            flops / (v[2] * 1e-6) / 1e12
                        );
                    }
                }
                set_form(None);
                #[cfg(feature = "ink-probe")]
                set_skip(0);
                continue;
            }
            if let (Ok(spec), false) = (std::env::var("INKMOE_DNFORMS"), mx || !(2..=16).contains(&tr)) {
                use intarsia_backend_metal::inkmoe::{set_dn_form, set_dnu3, DnForm};
                // (name, form, dnu3)
                let forms: Vec<(String, Option<DnForm>, bool)> = spec
                    .split(',')
                    .map(|f| match f.trim() {
                        "base" => ("base".to_string(), None, false),
                        "dn3" => ("dn3".to_string(), None, true),
                        o => (o.to_string(), Some(DnForm::parse(o).unwrap_or_else(|| panic!("INKMOE_DNFORMS: {o}"))), false),
                    })
                    .collect();
                let set = |f: &(String, Option<DnForm>, bool)| {
                    set_dn_form(f.1);
                    set_dnu3(Some(f.2));
                };
                set_policy(Policy::Auto);
                // bits: every bitwise form against the first form on the full call
                set_probe(0);
                let nchk = ncalls.min(8);
                let mut want: Vec<Vec<u8>> = Vec::new();
                for (fi, f) in forms.iter().enumerate() {
                    set(f);
                    let mut bad = 0usize;
                    for (ci, call) in calls.iter().take(nchk).enumerate() {
                        be.launch(kname, call, 0).unwrap();
                        be.synchronize(0).unwrap();
                        let mut got = vec![0u8; tr * H * 2];
                        be.download(&out, 0, &mut got, 0).unwrap();
                        if fi == 0 {
                            want.push(got);
                        } else {
                            bad += got.iter().zip(&want[ci]).filter(|(a, b)| a != b).count();
                        }
                    }
                    let probe_only = f.1.is_some_and(|g| g.probe_only());
                    println!(
                        "{fmt} T={tr:5} form {:5} bits vs {}: {}",
                        f.0,
                        forms[0].0,
                        if fi == 0 { "reference".to_string() } else if bad == 0 { "identical".to_string() } else if probe_only { format!("differ ({bad} bytes; timing probe)") } else { format!("DIFFER ({bad} bytes)") }
                    );
                }
                let rounds: usize = std::env::var("INKMOE_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
                for (probe, what) in [(2u8, "down"), (0u8, "all")] {
                    set_probe(probe);
                    let mut us = vec![Vec::new(); forms.len()];
                    for _ in 0..rounds {
                        for (fi, f) in forms.iter().enumerate() {
                            set(f);
                            let run = |reps: usize| {
                                for r in 0..reps {
                                    be.launch(kname, &calls[r % ncalls], 0).unwrap();
                                }
                                be.synchronize(0).unwrap();
                            };
                            run(ncalls.min(8));
                            let mut v = Vec::new();
                            for _ in 0..3 {
                                let t0 = Instant::now();
                                run(120);
                                v.push(t0.elapsed().as_secs_f64() / 120.0 * 1e6);
                            }
                            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            us[fi].push(v[1]);
                        }
                    }
                    let med = |v: &[f64]| {
                        let mut v = v.to_vec();
                        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        v[v.len() / 2]
                    };
                    for (fi, f) in forms.iter().enumerate() {
                        let ratios: Vec<f64> = us[fi].iter().zip(&us[0]).map(|(a, b)| b / a).collect();
                        let m = med(&us[fi]);
                        let share = if probe == 2 { 0.3333 } else { 1.0 };
                        println!(
                            "{fmt} T={tr:5} form {:5} {what:4} {m:8.1} us/call (min {:8.1}, max {:8.1})  x{:.3} vs {} (median of {rounds} rounds)  {:6.1} GB/s",
                            f.0,
                            us[fi].iter().cloned().fold(f64::MAX, f64::min),
                            us[fi].iter().cloned().fold(0.0, f64::max),
                            med(&ratios),
                            forms[0].0,
                            mean_union * ebytes as f64 * share / (m * 1e-6) / 1e9
                        );
                    }
                }
                set_dn_form(None);
                set_dnu3(None);
                set_probe(0);
                continue;
            }
            for &pol in pols {
                for &probe in probes {
                    set_policy(pol);
                    set_probe(probe);
                    let run = |reps: usize| {
                        for r in 0..reps {
                            be.launch(kname, &calls[r % ncalls], 0).unwrap();
                        }
                        be.synchronize(0).unwrap();
                    };
                    run(ncalls.min(8));
                    let reps = if tr > 64 { 12 } else { 240 };
                    let mut v = Vec::new();
                    for _ in 0..5 {
                        let t0 = Instant::now();
                        run(reps);
                        v.push(t0.elapsed().as_secs_f64() / reps as f64 * 1e6);
                    }
                    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let us = v[2];
                    let gbs = mean_union * ebytes as f64 / (us * 1e-6) / 1e9;
                    let what = ["all", "gate+up", "down"][probe as usize];
                    let gbs = gbs * [1.0, 0.6667, 0.3333][probe as usize];
                    println!(
                    "{fmt} T={tr:5} {:12} {what:8} {us:9.1} us/call (min {:8.1})  union {mean_union:5.1} experts  {gbs:6.1} GB/s",
                    format!("{pol:?}"),
                    v[0]
                );
                }
            }
            set_probe(0);
            set_policy(Policy::Auto);
        }
    }
}
