mod abstract_v29;
mod candidate;
mod color;
mod crystal_v36b;
mod fit;
mod grad_refit;
mod io_bin;
mod master_curve_v30;
mod material_v26;
mod optimize;
mod segment;
mod stroke;
mod svg_writer;
mod topology;
mod v42a_rag;
mod v49_object;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use optimize::OptimizeFlags;

fn print_help() {
    eprintln!(
        "SciVector Core v19.0 — Deterministic Forward-Render, Ribbon/Stroke, Sphere/Grad & Compact Engine\n\
         \n\
         Usage:\n\
           sci-vector-core [FLAGS] <input.svbin> <output.svg> [stats.json]\n\
         \n\
         Modular Optimization Flags (CLI overrides env var; values: on|off|1|0|true|false):\n\
           --micro-stub-bridge=<on|off>   [default: off] env: SCIVECTOR_MICRO_STUB_BRIDGE\n\
                                          Bridge grazing <1.35px micro-stubs across deg-3 junctions\n\
           --tjunc-pos-fair=<on|off>      [default: off] env: SCIVECTOR_TJUNC_POS_FAIR\n\
                                          Taubin position fairing on interior ribbon T-junctions\n\
           --ribbon-wall-fit=<on|off>     [default: on]  env: SCIVECTOR_RIBBON_WALL_FIT\n\
                                          V17-C tip-protected 4-way continuous ribbon wall competition\n\
           --tangent-align=<on|off>       [default: on]  env: SCIVECTOR_TANGENT_ALIGN\n\
                                          Handle-only cross-T-junction G1 tangent alignment\n\
           --handle-clamp=<on|off>        [default: off] env: SCIVECTOR_HANDLE_CLAMP\n\
                                          Clamp oversized Bezier handles on short kinked arcs\n\
           --curvature-opt=<on|off>       [default: off] env: SCIVECTOR_CURVATURE_OPT\n\
                                          Handle-only curvature regularization on open cubic chains\n\
           --candidate-compete=<on|off>   [default: on]  env: SCIVECTOR_CANDIDATE_COMPETE\n\
                                          V16 local 4x4 forward-render candidate competition & rollback\n\
           --all-opt=<on|off>             Toggle all 6 modular optimization flags at once\n\
           --v26-spike-suppress=<on|off>  [default: on]  V26-B poisoned-stop & AA-flare suppression\n\
           --v26-field-unify=<on|off>     [default: on]  V26-A 7-class color-field unification\n\
           --v26-curved-tubes=<on|off>    [default: on]  V26-C/D curved-tube layered organelles\n\
           --v26-all=<on|off>             Toggle all 3 V26 material flags at once\n\
           --v29-abstract=<off|a|b|c>     [default: off] env: SCIVECTOR_V29_ABSTRACT\n\
                                          V29 multi-scale perceptual shape abstraction\n\
           --v30-mode=<off|a|b|c|artisan2> [default: off] env: SCIVECTOR_V30_MODE\n\
                                          V30.2 high-tension watertight master curve engine\n\
           --v37a-mode=<off|1|2>          [default: off] env: SCIVECTOR_V37A_MODE\n\
                                          V37A broken glass rim ellipse completion & vascular wall fairing\n\
           --v42a-pass35-gate=<on|off>    [default: off] env: SCIVECTOR_V42A_PASS35_GATE\n\
                                          V42A shading-gated Pass 3.5 AA unmixing\n\
           --v42a-pal-exempt=<on|off>     [default: off] env: SCIVECTOR_V42A_PAL_EXEMPT\n\
                                          V42A shading-exempt tiered palette consolidation\n\
           --v42a-shade-rag=<on|off>      [default: off] env: SCIVECTOR_V42A_SHADE_RAG\n\
                                          V42A curvature & color-gradient hierarchical RAG + non-ink thin unlock\n\
           --v42a-anti-dip=<on|off>       [default: off] env: SCIVECTOR_V42A_ANTI_DIP\n\
                                          V42A2 anti-dip stop guard inside downstream grad_refit & G2\n\
           --v42a-all=<on|off>            [default: off] env: SCIVECTOR_V42A_ALL\n\
                                          Toggle all 4 V42A2 shading-aware RAG + anti-dip mechanisms\n\
           --v49-focal-clamp=<on|off>     [default: off] env: SCIVECTOR_V49_FOCAL_CLAMP\n\
                                          V49 upstream radial focal clamp <= 0.78*r\n\
           --v49-pass35-cleft=<on|off>    [default: off] env: SCIVECTOR_V49_PASS35_CLEFT\n\
                                          V49 Pass 3.5 AA vs shadow/cleft/pore-rim/capillary distinction\n\
           --v49-crossing-stroke=<on|off> [default: off] env: SCIVECTOR_V49_CROSSING_STROKE\n\
                                          V49 crossing thin stroke preservation + Pass 3.68 Lab-hue guard\n\
           --v49-all=<on|off>             [default: off] env: SCIVECTOR_V49_ALL\n\
                                          Toggle all 3 V49 source-level object reconstruction fixes\n\
           -h, --help                     Print this help message"
    );
}

fn parse_bool_val(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn env_bool(key: &str) -> Option<bool> {
    env::var(key).ok().and_then(|v| parse_bool_val(&v))
}

fn parse_cli(args: &[String]) -> Result<(PathBuf, PathBuf, Option<PathBuf>, OptimizeFlags, material_v26::MaterialV26Flags, abstract_v29::V29Mode, v42a_rag::V42aFlags, v49_object::V49Flags), String> {
    let mut flags = OptimizeFlags::v17_default();
    let mut mflags = material_v26::MaterialV26Flags::default();
    let mut v42a_flags = v42a_rag::V42aFlags::default();
    let mut v49_flags = v49_object::V49Flags::default();
    let mut v29_mode = env::var("SCIVECTOR_V29_ABSTRACT")
        .ok()
        .and_then(|v| abstract_v29::V29Mode::parse(&v))
        .unwrap_or(abstract_v29::V29Mode::Off);
    if let Some(v) = env::var("SCIVECTOR_V30_MODE").ok().and_then(|v| master_curve_v30::V30Mode::parse(&v)) {
        flags.v30_mode = v;
    }
    if let Some(v) = env::var("SCIVECTOR_V37A_MODE").ok().and_then(|v| stroke::V37aMode::parse(&v)) {
        flags.v37a_mode = v;
    }
    if let Some(v) = env_bool("SCIVECTOR_V42A_ALL") {
        v42a_flags.pass35_gate = v;
        v42a_flags.pal_exempt = v;
        v42a_flags.shade_rag = v;
        v42a_flags.anti_dip_guard = v;
    }
    if let Some(v) = env_bool("SCIVECTOR_V42A_PASS35_GATE") { v42a_flags.pass35_gate = v; }
    if let Some(v) = env_bool("SCIVECTOR_V42A_PAL_EXEMPT") { v42a_flags.pal_exempt = v; }
    if let Some(v) = env_bool("SCIVECTOR_V42A_SHADE_RAG") { v42a_flags.shade_rag = v; }
    if let Some(v) = env_bool("SCIVECTOR_V42A_ANTI_DIP") { v42a_flags.anti_dip_guard = v; }
    if let Some(v) = env_bool("SCIVECTOR_V49_ALL") {
        v49_flags.focal_clamp = v;
        v49_flags.pass35_cleft = v;
        v49_flags.crossing_stroke = v;
    }
    if let Some(v) = env_bool("SCIVECTOR_V49_FOCAL_CLAMP") { v49_flags.focal_clamp = v; }
    if let Some(v) = env_bool("SCIVECTOR_V49_PASS35_CLEFT") { v49_flags.pass35_cleft = v; }
    if let Some(v) = env_bool("SCIVECTOR_V49_CROSSING_STROKE") { v49_flags.crossing_stroke = v; }
    if let Some(v) = env_bool("SCIVECTOR_MICRO_STUB_BRIDGE") { flags.micro_stub_bridge = v; }
    if let Some(v) = env_bool("SCIVECTOR_TJUNC_POS_FAIR") { flags.tjunc_pos_fair = v; }
    if let Some(v) = env_bool("SCIVECTOR_RIBBON_WALL_FIT") { flags.ribbon_wall_fit = v; }
    if let Some(v) = env_bool("SCIVECTOR_TANGENT_ALIGN") { flags.tangent_align = v; }
    if let Some(v) = env_bool("SCIVECTOR_HANDLE_CLAMP") { flags.handle_clamp = v; }
    if let Some(v) = env_bool("SCIVECTOR_CURVATURE_OPT") { flags.curvature_opt = v; }
    if let Some(v) = env_bool("SCIVECTOR_CANDIDATE_COMPETE") { flags.candidate_compete = v; }
    if let Some(v) = env_bool("SCIVECTOR_V26_SPIKE_SUPPRESS") { mflags.spike_suppress = v; }
    if let Some(v) = env_bool("SCIVECTOR_V26_FIELD_UNIFY") { mflags.field_unify = v; }
    if let Some(v) = env_bool("SCIVECTOR_V26_CURVED_TUBES") { mflags.curved_tube_layers = v; }

    let mut pos: Vec<String> = Vec::new();
    for raw in args.iter().skip(1) {
        if raw == "-h" || raw == "--help" {
            return Err("HELP".to_string());
        }
        if let Some(rest) = raw.strip_prefix("--") {
            if let Some(v) = rest.strip_prefix("v29-abstract=").or_else(|| rest.strip_prefix("v29_abstract=")) {
                v29_mode = abstract_v29::V29Mode::parse(v)
                    .ok_or_else(|| format!("Invalid V29 mode '{}' (expected off|a|b|c)", v))?;
                continue;
            }
            if let Some(v) = rest.strip_prefix("v30-mode=").or_else(|| rest.strip_prefix("v30_mode=")) {
                flags.v30_mode = master_curve_v30::V30Mode::parse(v)
                    .ok_or_else(|| format!("Invalid V30 mode '{}' (expected off|a|b|c|artisan2)", v))?;
                continue;
            }
            if let Some(v) = rest.strip_prefix("v37a-mode=").or_else(|| rest.strip_prefix("v37a_mode=")) {
                flags.v37a_mode = stroke::V37aMode::parse(v)
                    .ok_or_else(|| format!("Invalid V37A mode '{}' (expected off|1|2)", v))?;
                continue;
            }
            let (name, val) = if let Some((k, v)) = rest.split_once('=') {
                let b = parse_bool_val(v)
                    .ok_or_else(|| format!("Invalid boolean value '{}' for --{}", v, k))?;
                (k, b)
            } else if let Some(k) = rest.strip_prefix("no-") {
                (k, false)
            } else {
                (rest, true)
            };
            match name {
                "micro-stub-bridge" | "micro_stub_bridge" => flags.micro_stub_bridge = val,
                "tjunc-pos-fair" | "tjunc_pos_fair" => flags.tjunc_pos_fair = val,
                "ribbon-wall-fit" | "ribbon_wall_fit" => flags.ribbon_wall_fit = val,
                "tangent-align" | "tangent_align" => flags.tangent_align = val,
                "handle-clamp" | "handle_clamp" => flags.handle_clamp = val,
                "curvature-opt" | "curvature_opt" => flags.curvature_opt = val,
                "candidate-compete" | "candidate_compete" => flags.candidate_compete = val,
                "all-opt" | "all_opt" => {
                    flags.micro_stub_bridge = val;
                    flags.tjunc_pos_fair = val;
                    flags.ribbon_wall_fit = val;
                    flags.tangent_align = val;
                    flags.handle_clamp = val;
                    flags.curvature_opt = val;
                }
                "v26-spike-suppress" | "v26_spike_suppress" => mflags.spike_suppress = val,
                "v26-field-unify" | "v26_field_unify" => mflags.field_unify = val,
                "v26-curved-tubes" | "v26_curved_tubes" => mflags.curved_tube_layers = val,
                "v20-dash-regularize" | "v20_dash_regularize" | "v20-repeat-templates" | "v20_repeat_templates" => { let _ = val; }
                "v21-bad-stop-suppress" | "v21_bad_stop_suppress" => { mflags.spike_suppress = val; }
                "v26-all" | "v26_all" => {
                    mflags.spike_suppress = val;
                    mflags.field_unify = val;
                    mflags.curved_tube_layers = val;
                }
                "v42a-pass35-gate" | "v42a_pass35_gate" => v42a_flags.pass35_gate = val,
                "v42a-pal-exempt" | "v42a_pal_exempt" => v42a_flags.pal_exempt = val,
                "v42a-shade-rag" | "v42a_shade_rag" => v42a_flags.shade_rag = val,
                "v42a-anti-dip" | "v42a_anti_dip" => v42a_flags.anti_dip_guard = val,
                "v42a-all" | "v42a_all" => {
                    v42a_flags.pass35_gate = val;
                    v42a_flags.pal_exempt = val;
                    v42a_flags.shade_rag = val;
                    v42a_flags.anti_dip_guard = val;
                }
                "v49-focal-clamp" | "v49_focal_clamp" => v49_flags.focal_clamp = val,
                "v49-pass35-cleft" | "v49_pass35_cleft" => v49_flags.pass35_cleft = val,
                "v49-crossing-stroke" | "v49_crossing_stroke" => v49_flags.crossing_stroke = val,
                "v49-all" | "v49_all" => {
                    v49_flags.focal_clamp = val;
                    v49_flags.pass35_cleft = val;
                    v49_flags.crossing_stroke = val;
                }
                _ => return Err(format!("Unknown option: --{}", name)),
            }
        } else {
            pos.push(raw.clone());
        }
    }
    if pos.len() < 2 {
        return Err("Missing required arguments: <input.svbin> <output.svg> [stats.json]".to_string());
    }
    Ok((PathBuf::from(&pos[0]), PathBuf::from(&pos[1]), pos.get(2).map(PathBuf::from), flags, mflags, v29_mode, v42a_flags, v49_flags))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let (in_path, out_svg, out_json, opt_flags, mat_flags, v29_mode, v42a_flags, v49_flags) = match parse_cli(&args) {
        Ok(v) => v,
        Err(msg) if msg == "HELP" => {
            print_help();
            std::process::exit(0);
        }
        Err(msg) => {
            eprintln!("Error: {}", msg);
            print_help();
            std::process::exit(2);
        }
    };

    let t0 = Instant::now();
    let pkt = io_bin::InputPacket::load(&in_path).unwrap_or_else(|e| {
        eprintln!("Failed to load {:?}: {}", in_path, e);
        std::process::exit(1);
    });
    let t_load = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut v49_stats = v49_object::V49Stats::default();
    let (mut seg, v42a_stats) = segment::segment_image_with_v49(&pkt, v42a_flags, v49_flags, &mut v49_stats);
    let lut_v29 = color::LabLut::new();
    let v29_stats = abstract_v29::perceptual_shape_abstract(&mut seg, &pkt, &lut_v29, v29_mode);
    let mut v36b_stats = crystal_v36b::CrystalV36bStats::default();
    v36b_stats.bitten_spheres_recovered = crystal_v36b::recover_bitten_3d_spheres_v36b(&mut seg, &pkt, &lut_v29);
    let t_seg = t1.elapsed().as_secs_f64();

    let t1b = Instant::now();
    let stroke_res = if pkt.config.enable_strokes {
        let lut = color::LabLut::new();
        stroke::extract_centerline_strokes_v49(
            &mut seg,
            &pkt,
            &lut,
            opt_flags.v37a_mode,
            v49_flags.crossing_stroke,
            &mut v49_stats.crossing_strokes_kept_planar,
        )
    } else {
        stroke::StrokeExtractionResult {
            strokes: Vec::new(),
            regions_converted: 0,
            v37a: stroke::V37aStrokeStats::default(),
        }
    };
    let t_stroke = t1b.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let graph = topology::build_boundary_graph(&seg.labels, seg.w2, seg.h2, seg.regions.len());
    let t_topo = t2.elapsed().as_secs_f64();

    let t3 = Instant::now();
    let subpix = fit::SubpixelRef {
        orig_rgb: &pkt.orig_rgb,
        boundary: &pkt.boundary,
        labels: &seg.labels,
        regions: &seg.regions,
        w2: seg.w2,
        h2: seg.h2,
    };
    let mut fitted: Vec<fit::FittedChain> = graph
        .chains
        .iter()
        .map(|c| {
            fit::fit_shared_chain_subpixel(
                c,
                pkt.scale as f64,
                pkt.config.curve_tol_px as f64,
                pkt.config.enable_circles,
                Some(&subpix),
            )
        })
        .collect();
    let t_fit = t3.elapsed().as_secs_f64();

    let t3b = Instant::now();
    let opt_stats = optimize::optimize_curve_graph_with_flags(&graph, &mut fitted, &mut seg, &pkt, opt_flags);
    let t_opt = t3b.elapsed().as_secs_f64();

    // V17-D: Post-optimization paint-only 1× gradient refit + rotated-elliptical shading +
    // missing-gradient recovery (geometry strictly locked -> zero contour drift!),
    // followed by V16 G2 exact 4×4 AA radial-gradient polish so pure-interior fits NEVER
    // overwrite better boundary-aware fits on glossy spheres.
    let t3c = Instant::now();
    let grad_stats = if opt_flags.candidate_compete {
        let gs = grad_refit::refit_gradients_and_materials_1x(
            &mut seg,
            &graph,
            &fitted,
            &pkt,
            grad_refit::GradRefitFlags {
                grad_refit: true,
                missing_grad_recover: true,
                solid_refit: false,
                anti_dip_guard: v42a_flags.anti_dip_guard,
                focal_clamp: v49_flags.focal_clamp,
            },
        );
        let _g2 = candidate::refit_radial_gradients_4x4_v49(
            &graph,
            &fitted,
            &mut seg,
            &pkt,
            v42a_flags.anti_dip_guard,
            v49_flags.focal_clamp,
        );
        gs
    } else {
        grad_refit::GradRefitStats::default()
    };
    let _ = (&grad_stats, t3c.elapsed().as_secs_f64());

    let t3d = Instant::now();
    let mat_out = material_v26::run_material_v26(&mut seg, &graph, &fitted, &pkt, mat_flags);
    let weak_ridges = crystal_v36b::detect_weak_straight_ridges_v36b(&seg, &pkt, &mut v36b_stats);
    let _t_mat = t3d.elapsed().as_secs_f64();

    let t4 = Instant::now();
    let (svg_str, stats) = svg_writer::write_svg_with_material_and_ridges_v49(
        pkt.w1x,
        pkt.h1x,
        &seg,
        &graph,
        &fitted,
        &stroke_res.strokes,
        pkt.config.stroke_bleed_px,
        &mat_out,
        &weak_ridges,
        v49_flags.focal_clamp,
        &mut v49_stats.radial_focals_clamped,
    );
    if let Some(parent) = out_svg.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(&out_svg, svg_str.as_bytes()).unwrap_or_else(|e| {
        eprintln!("Failed to write {:?}: {}", out_svg, e);
        std::process::exit(1);
    });
    let t_write = t4.elapsed().as_secs_f64();
    let t_total = t0.elapsed().as_secs_f64();

    let json = format!(
        "{{\n  \"engine_version\": \"v40.1-artisan-commercial\",\n  \"w1x\": {},\n  \"h1x\": {},\n  \"scale\": {},\n  \"initial_regions\": {},\n  \"after_rag_regions\": {},\n  \"final_regions\": {},\n  \"stroke_regions_converted\": {},\n  \"centerline_strokes\": {},\n  \"stroke_circles\": {},\n  \"shared_chains\": {},\n  \"paths\": {},\n  \"circles\": {},\n  \"ellipses\": {},\n  \"rects\": {},\n  \"linear_gradients\": {},\n  \"radial_gradients\": {},\n  \"line_segments\": {},\n  \"cubic_segments\": {},\n  \"opt_segs_before\": {},\n  \"opt_segs_after\": {},\n  \"opt_card_segs_saved\": {},\n  \"svg_bytes\": {},\n  \"v29_abstract\": {{\n    \"mode\": \"{}\",\n    \"regions_before\": {},\n    \"regions_after\": {},\n    \"micro_absorbed\": {},\n    \"rag_merged\": {},\n    \"radial_protected\": {},\n    \"pores_protected\": {},\n    \"vessels_protected\": {}\n  }},\n  \"v30_master_curve\": {{\n    \"mode\": \"{:?}\",\n    \"segs_before\": {},\n    \"segs_after\": {},\n    \"pairs_merged\": {},\n    \"chains_refit_ht\": {},\n    \"lines_promoted_to_cubic\": {},\n    \"g1_joins_aligned\": {},\n    \"t_junctions_faired\": {},\n    \"t_junctions_capped_hc\": {},\n    \"radial_chains_protected\": {},\n    \"curvature_energy_before\": {:.2},\n    \"curvature_energy_after\": {:.2}\n  }},\n  \"v26_material\": {{\n    \"spike_stops_fixed\": {},\n    \"flare_stops_fixed\": {},\n    \"ripple_stops_smoothed\": {},\n    \"bnd_true_partition\": {},\n    \"bnd_continuous_illum\": {},\n    \"bnd_quantized_band\": {},\n    \"bnd_aa_blend\": {},\n    \"bnd_transparent\": {},\n    \"bnd_highlight\": {},\n    \"bnd_shadow\": {},\n    \"field_groups_merged\": {},\n    \"field_regions_merged\": {},\n    \"field_merges_blocked_radial\": {},\n    \"field_merges_blocked_compact\": {},\n    \"field_merges_blocked_member_rmse\": {},\n    \"tube_bodies_accepted\": {},\n    \"tube_regions_replaced\": {},\n    \"tube_bodies_rejected\": {}\n  }},\n  \"v36b_crystal\": {{\n    \"bitten_spheres_recovered\": {},\n    \"weak_ridge_candidates\": {},\n    \"weak_ridges_emitted\": {}\n  }},\n  \"optimize_flags\": {{\n    \"micro_stub_bridge\": {},\n    \"tjunc_pos_fair\": {},\n    \"ribbon_wall_fit\": {},\n    \"tangent_align\": {},\n    \"handle_clamp\": {},\n    \"curvature_opt\": {},\n    \"candidate_compete\": {}\n  }},\n  \"v16_candidates\": {{\n    \"tested\": {},\n    \"accepted\": {},\n    \"rolled_back\": {},\n    \"b_coarsen_rollbacks\": {},\n    \"c_axis_snaps\": {},\n    \"c_hybrid_shifts\": {},\n    \"d_straight_collapses\": {},\n    \"d_corner_splits\": {},\n    \"f_walls_accepted\": {},\n    \"g_core_color_refits\": {},\n    \"g_radial_grad_refits\": {}\n  }},\n  \"v25_geometry\": {{\n    \"thin_border_g1_refits\": {},\n    \"plot_rect_markers\": {},\n    \"grazing_rim_bridges\": {},\n    \"elastic_curve_fairs\": {},\n    \"elastic_curv_tv_saved\": {:.4},\n    \"repeating_templates\": {}\n  }},\n  \"v37a\": {{\n    \"mode\": \"{}\",\n    \"rim_bridges_healed\": {},\n    \"ellipses_snapped\": {}\n  }},\n  \"v42a_rag\": {{\n    \"pass35_gate\": {},\n    \"pal_exempt\": {},\n    \"shade_rag\": {},\n    \"anti_dip_guard\": {},\n    \"pass35_protected\": {},\n    \"thin_unlocked\": {},\n    \"hier_single_grads\": {},\n    \"hier_pairs_merged\": {},\n    \"pal_exempt_regions\": {},\n    \"grad_refit_dips_blocked\": {},\n    \"grad_refit_dips_repaired\": {}\n  }},\n  \"v49_object\": {{\n    \"focal_clamp\": {},\n    \"pass35_cleft\": {},\n    \"crossing_stroke\": {},\n    \"pass35_clefts_protected\": {},\n    \"pass368_hue_blocked\": {},\n    \"crossing_strokes_kept_planar\": {},\n    \"radial_focals_clamped\": {}\n  }},\n  \"timings_sec\": {{\n    \"load\": {:.4},\n    \"segment_and_gradient\": {:.4},\n    \"centerline_strokes\": {:.4},\n    \"topology\": {:.4},\n    \"fit_curves\": {:.4},\n    \"optimize_graph\": {:.4},\n    \"write_svg\": {:.4},\n    \"total\": {:.4}\n  }}\n}}\n",
        pkt.w1x,
        pkt.h1x,
        pkt.scale,
        seg.stats_initial_regions,
        seg.stats_after_rag,
        seg.regions.len(),
        stroke_res.regions_converted,
        stats.num_centerline_strokes,
        stats.num_stroke_circles,
        graph.chains.len(),
        stats.num_paths,
        stats.num_circles,
        stats.num_ellipses,
        stats.num_rects,
        stats.num_linear_grads,
        stats.num_radial_grads,
        stats.num_line_segs,
        stats.num_cubic_segs,
        opt_stats.total_segs_before,
        opt_stats.total_segs_after,
        opt_stats.cards_regularized,
        svg_str.len(),
        v29_mode.as_str(),
        v29_stats.regions_before,
        v29_stats.regions_after,
        v29_stats.micro_absorbed,
        v29_stats.rag_merged,
        v29_stats.radial_protected,
        v29_stats.pores_protected,
        v29_stats.vessels_protected,
        opt_flags.v30_mode,
        opt_stats.v30.segs_before,
        opt_stats.v30.segs_after,
        opt_stats.v30.pairs_merged,
        opt_stats.v30.chains_refit_ht,
        opt_stats.v30.lines_promoted_to_cubic,
        opt_stats.v30.g1_joins_aligned,
        opt_stats.v30.t_junctions_faired,
        opt_stats.v30.t_junctions_capped_hc,
        opt_stats.v30.radial_chains_protected,
        opt_stats.v30.curvature_energy_before,
        opt_stats.v30.curvature_energy_after,
        mat_out.stats.spike_stops_fixed,
        mat_out.stats.flare_stops_fixed,
        mat_out.stats.ripple_stops_smoothed,
        mat_out.stats.bnd_true_partition,
        mat_out.stats.bnd_continuous_illum,
        mat_out.stats.bnd_quantized_band,
        mat_out.stats.bnd_aa_blend,
        mat_out.stats.bnd_transparent,
        mat_out.stats.bnd_highlight,
        mat_out.stats.bnd_shadow,
        mat_out.stats.field_groups_merged,
        mat_out.stats.field_regions_merged,
        mat_out.stats.field_merges_blocked_radial,
        mat_out.stats.field_merges_blocked_compact,
        mat_out.stats.field_merges_blocked_member_rmse,
        mat_out.stats.tube_bodies_accepted,
        mat_out.stats.tube_regions_replaced,
        mat_out.stats.tube_bodies_rejected,
        v36b_stats.bitten_spheres_recovered,
        v36b_stats.weak_ridge_candidates,
        v36b_stats.weak_ridges_emitted,
        opt_flags.micro_stub_bridge,
        opt_flags.tjunc_pos_fair,
        opt_flags.ribbon_wall_fit,
        opt_flags.tangent_align,
        opt_flags.handle_clamp,
        opt_flags.curvature_opt,
        opt_flags.candidate_compete,
        opt_stats.v16.tested,
        opt_stats.v16.accepted,
        opt_stats.v16.rolled_back,
        opt_stats.v16.b_coarsen_rollbacks,
        opt_stats.v16.c_axis_snaps,
        opt_stats.v16.c_hybrid_shifts,
        opt_stats.v16.d_straight_collapses,
        opt_stats.v16.d_corner_splits,
        opt_stats.v16.f_walls_accepted,
        opt_stats.v16.g_core_color_refits,
        opt_stats.v16.g_radial_grad_refits,
        opt_stats.v16.v25_thin_border_g1_refits,
        opt_stats.v16.v25_plot_rect_markers,
        opt_stats.v16.v25_grazing_rim_bridges,
        opt_stats.v16.v25_elastic_curve_fairs,
        opt_stats.v16.v25_elastic_curv_tv_saved,
        opt_stats.v16.v25_repeating_templates,
        opt_flags.v37a_mode.as_str(),
        stroke_res.v37a.rim_bridges_healed,
        stroke_res.v37a.ellipses_snapped,
        v42a_flags.pass35_gate,
        v42a_flags.pal_exempt,
        v42a_flags.shade_rag,
        v42a_flags.anti_dip_guard,
        v42a_stats.pass35_protected,
        v42a_stats.thin_unlocked,
        v42a_stats.hier_single_grads,
        v42a_stats.hier_pairs_merged,
        v42a_stats.pal_exempt_regions,
        grad_stats.dips_blocked,
        grad_stats.dips_repaired,
        v49_flags.focal_clamp,
        v49_flags.pass35_cleft,
        v49_flags.crossing_stroke,
        v49_stats.pass35_clefts_protected,
        v49_stats.pass368_hue_blocked,
        v49_stats.crossing_strokes_kept_planar,
        v49_stats.radial_focals_clamped,
        t_load,
        t_seg,
        t_stroke,
        t_topo,
        t_fit,
        t_opt,
        t_write,
        t_total,
    );
    if let Some(jp) = out_json {
        if let Some(parent) = jp.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&jp, json.as_bytes());
    }
    print!("{}", json);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_optimize_flags_v15_default_and_cli_parsing() {
        let base = vec![
            "sci-vector-core".to_string(),
            "in.svbin".to_string(),
            "out.svg".to_string(),
        ];
        let (_, _, _, f, _, _, v42a_def, v49_def) = parse_cli(&base).unwrap();
        assert!(!v42a_def.any());
        assert!(!v49_def.any());
        assert_eq!(f, OptimizeFlags::v17_default());
        assert!(!f.micro_stub_bridge);
        assert!(!f.tjunc_pos_fair);
        assert!(f.ribbon_wall_fit);
        assert!(f.tangent_align);
        assert!(!f.handle_clamp);
        assert!(!f.curvature_opt);
        assert!(f.candidate_compete);

        let custom = vec![
            "sci-vector-core".to_string(),
            "--micro-stub-bridge=on".to_string(),
            "--ribbon-wall-fit=1".to_string(),
            "--no-tangent-align".to_string(),
            "--curvature-opt=true".to_string(),
            "in.svbin".to_string(),
            "out.svg".to_string(),
            "stats.json".to_string(),
        ];
        let (inp, outp, jsonp, fc, _, _, _, _) = parse_cli(&custom).unwrap();
        assert_eq!(inp, PathBuf::from("in.svbin"));
        assert_eq!(outp, PathBuf::from("out.svg"));
        assert_eq!(jsonp, Some(PathBuf::from("stats.json")));
        assert!(fc.micro_stub_bridge);
        assert!(!fc.tjunc_pos_fair);
        assert!(fc.ribbon_wall_fit);
        assert!(!fc.tangent_align);
        assert!(!fc.handle_clamp);
        assert!(fc.curvature_opt);
    }
}
