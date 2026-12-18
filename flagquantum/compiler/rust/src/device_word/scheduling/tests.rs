use super::*;

#[test]
fn projection_preserves_spectators_and_stops_at_crossing_edges() {
    let slots = [2, 0, 3];
    let mut word = Vec::new();
    let mut scratch = Vec::new();
    for _ in 0..2 {
        push(&mut word, b'C', 2, 0, 0.);
        push(&mut word, b'Z', 1, 0, 0.31);
    }
    push(&mut word, b'C', 0, 3, 0.);
    let mut expected = Vec::new();
    push(&mut expected, b'Z', 1, 0, 0.31);
    push(&mut expected, b'Z', 1, 0, 0.31);
    push(&mut expected, b'C', 0, 3, 0.);
    assert_eq!(project_path(&word, &slots, &mut scratch), Some(expected));
    for (a, b) in [(0, 1), (1, 0)] {
        let mut blocked = word[..17].to_vec();
        push(&mut blocked, b'C', a, b, 0.);
        blocked.extend_from_slice(&word[34..]);
        assert!(project_path(&blocked, &slots, &mut scratch).is_none());
    }
}

#[test]
fn slide_x_tracks_swaps_and_rotation_sign_in_both_directions() {
    let mut word = Vec::new();
    push(&mut word, b'X', 0, 0, 0.);
    for (a, b) in [(0, 1), (1, 0), (0, 1)] {
        push(&mut word, b'C', a, b, 0.);
    }
    push(&mut word, b'Z', 1, 0, 0.375);
    push(&mut word, b'C', 2, 1, 0.);
    push(&mut word, b'X', 1, 0, 0.);
    let mut expected = word[17..4 * 17].to_vec();
    push(&mut expected, b'Z', 1, 0, -0.375);
    push(&mut expected, b'C', 2, 1, 0.);
    assert_eq!(slide_x(&word, 4, false).unwrap(), expected);
    reverse_gates(&mut word);
    reverse_gates(&mut expected);
    assert_eq!(slide_x(&word, 4, true).unwrap(), expected);
}

#[test]
fn slide_x_stops_at_control_without_a_complete_swap() {
    let mut word = Vec::new();
    push(&mut word, b'X', 0, 0, 0.);
    push(&mut word, b'C', 0, 1, 0.);
    push(&mut word, b'C', 1, 0, 0.);
    push(&mut word, b'C', 0, 2, 0.);
    assert!(slide_x(&word, 4, false).is_none());
}

#[test]
fn reverse_cx_absorbs_four_hadamards_with_scalar() {
    let mut word = Vec::new();
    for side in 0..2 {
        if side == 1 {
            push(&mut word, b'C', 0, 1, 0.);
        }
        for q in [0, 1] {
            push(&mut word, b'Z', q, 0, FRAC_PI_2);
            push(&mut word, b'S', q, 0, 0.);
            push(&mut word, b'Z', q, 0, FRAC_PI_2);
        }
    }
    let (short, scalar) = reverse_cx_basis(&word, 6, 4);
    let mut expected = Vec::new();
    push(&mut expected, b'C', 1, 0, 0.);
    assert_eq!(short, expected);
    assert!((scalar.cos() + 1.).abs() < 1e-13 && scalar.sin().abs() < 1e-13);
}

#[test]
fn cached_pair_preserves_scalar_and_distinguishes_angle_bits() {
    let mut cache = PairCache::new();
    for angle in [2. * PI, 2. * PI, -2. * PI] {
        let mut word = Vec::new();
        push(&mut word, b'C', 2, 0, 0.);
        push(&mut word, b'Z', 0, 0, angle);
        push(&mut word, b'C', 2, 0, 0.);
        let result = resynthesize_pairs(&word, 3, Some(&mut cache));
        assert!(result.is_some());
        assert_eq!(result, resynthesize_pairs(&word, 3, None));
    }
    assert_eq!(cache.len(), 2);
}

#[test]
fn device_products_match_dense_pulses_and_keep_reducible_blocks() {
    use crate::device_pulses::Pulse::{Cx, Rz, Sx, X};
    use crate::two_qubit_blocks::{device_product, pulse_block};
    use num_complex::Complex64 as C;
    let mut state = 71_u64;
    let pair = [1, 4];
    let mut rejected = [0; 4];
    for i in 0..1024 {
        let count = 2 + i % 2;
        let mut pulses = Vec::new();
        let mut negative = count == 3;
        for j in 0..=count {
            for _ in 0..(i / 2) % 5 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let q = pair[(state >> 63) as usize];
                pulses.push(match state >> 60 & 7 {
                    0 => X(q),
                    1 | 2 => {
                        negative = !negative;
                        Sx(q)
                    }
                    3 => Rz(q, -0.),
                    4 => Rz(q, PI + 1e-14),
                    _ => Rz(q, state as f64 / u64::MAX as f64 * PI),
                });
            }
            if j < count {
                pulses.push(if state >> 58 & 1 == 0 {
                    Cx(1, 4)
                } else {
                    Cx(4, 1)
                });
            }
        }
        let factors = pulses
            .iter()
            .map(|&gate| {
                let (q, m) = match gate {
                    Cx(a, b) => return (vec![a, b], None),
                    Rz(q, t) => (q, pulse_matrix(b'Z', t)),
                    X(q) => (q, (C::ZERO, C::ONE, C::ONE, C::ZERO)),
                    Sx(q) => {
                        let z = C::new(0.5, 0.5);
                        (q, (z, z.conj(), z.conj(), z))
                    }
                };
                (vec![q], Some([[m.0, m.1], [m.2, m.3]]))
            })
            .collect();
        let (dense, skip) = pulse_block(pair, factors, false).unwrap();
        let direct = device_product(pair, pulses.into_iter());
        for (x, y) in dense.iter().flatten().zip(direct.iter().flatten()) {
            assert_eq!(
                (x.re.to_bits(), x.im.to_bits()),
                (y.re.to_bits(), y.im.to_bits())
            );
        }
        if irreducible_pulse_trace(&direct, count, negative) {
            rejected[count] += 1;
            assert!(skip, "trace disagrees with Weyl at {i}");
        }
    }
    assert!(rejected[2] > 0 && rejected[3] > 0);
}

#[test]
fn pair_cache_eviction_preserves_direction_and_phase() {
    let mut cache = PairCache::new();
    for i in 0..260 {
        let mut word = Vec::new();
        let (a, b) = if i % 2 == 0 { (0, 2) } else { (2, 0) };
        push(&mut word, b'C', a, b, 0.);
        push(&mut word, b'Z', a, 0, (i % 129) as f64 / 17.);
        push(&mut word, b'C', a, b, 0.);
        let plain = resynthesize_pairs(&word, 3, None);
        for width in [3, 3, 4] {
            assert_eq!(resynthesize_pairs(&word, width, Some(&mut cache)), plain);
            assert!(cache.len() <= 128);
        }
    }
}

#[test]
fn layer_search_matches_packed_pauli_trials() {
    // Include cancellations, wrapping angles and both physical orders.
    let choices = [
        (b'S', 0.),
        (b'X', 0.),
        (b'Z', PI),
        (b'Z', -PI),
        (b'Z', 0.37),
        (b'Z', -0.),
        (b'Z', 2. * PI),
    ];
    let mut seed = 17u32;
    for (a, b) in [(1, 3), (3, 1)] {
        for _ in 0..48 {
            let mut base: [Layers; 2] = Default::default();
            for run in base.iter_mut().flatten() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                for _ in 0..seed % 6 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    run.push(choices[seed as usize % choices.len()]);
                }
            }
            let mut cache = RunCache::default();
            let mut scratch = Vec::new();
            for mask in 1u8..16 {
                let mut word = Vec::new();
                for i in 0..3 {
                    for (q, wire) in [a, b].into_iter().enumerate() {
                        for &(tag, angle) in &base[q][i] {
                            push(&mut word, tag, wire, 0, angle);
                        }
                    }
                    if i == 2 {
                        break;
                    }
                    let bits = mask >> (2 * i);
                    if bits & 1 != 0 {
                        push(&mut word, b'X', a, 0, 0.);
                    }
                    if bits & 2 != 0 {
                        push(&mut word, b'Z', b, 0, PI);
                    }
                    push(&mut word, b'C', a, b, 0.);
                    for wire in [a, b] {
                        if bits & 1 != 0 {
                            push(&mut word, b'X', wire, 0, 0.);
                        }
                        if bits & 2 != 0 {
                            push(&mut word, b'Z', wire, 0, PI);
                        }
                    }
                }
                let (folded, _) = fold_pulses(&word, 4);
                let mut framed: [Layers; 2] = Default::default();
                for q in 0..2 {
                    frame_layers(
                        &base[q],
                        q == 0,
                        mask,
                        &mut cache,
                        &mut scratch,
                        &mut framed[q],
                    );
                }
                for rev in [false, true] {
                    let shifted = shift_z(&shift_x(&folded, 4, rev), 4, rev);
                    let (expected, _) = fold_pulses(&shifted, 4);
                    let mut actual = Vec::new();
                    let mut result: [Layers; 2] = Default::default();
                    for q in 0..2 {
                        shift_layers(
                            &framed[q],
                            q == 0,
                            rev,
                            &mut cache,
                            &mut scratch,
                            &mut result[q],
                        );
                    }
                    emit_layers(&mut actual, &result, a, b);
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}

#[test]
fn compact_search_tracks_both_endpoints_and_skips_spectators() {
    let mut word = Vec::new();
    for (a, b) in [(0, 1), (1, 0), (1, 2), (0, 1), (3, 4), (1, 0)] {
        push(&mut word, b'C', a, b, 0.);
    }
    assert!(!has_cx_triple(&word));
    push(&mut word, b'Z', 1, 0, 0.37);
    push(&mut word, b'C', 0, 1, 0.);
    assert!(has_cx_triple(&word));
}

#[test]
fn compact_search_reduces_a_parity_rotation_with_redundant_cx() {
    let mut word = Vec::new();
    push(&mut word, b'C', 0, 1, 0.);
    push(&mut word, b'Z', 1, 0, 0.37);
    for _ in 0..3 {
        push(&mut word, b'C', 0, 1, 0.);
    }
    let (short, phase) = rewrite_pairs(&word, 4, None, true).unwrap();
    assert_eq!(short.chunks_exact(17).filter(|g| g[0] == b'C').count(), 2);
    assert!(phase.is_finite());
}

#[test]
fn alternating_pair_screen_keeps_a_reducible_same_direction_pair() {
    let mut word = Vec::new();
    push(&mut word, b'S', 1, 0, 0.);
    push(&mut word, b'C', 0, 1, 0.);
    push(&mut word, b'C', 0, 1, 0.);
    push(&mut word, b'S', 1, 0, 0.);
    let (short, _) = resynthesize_pairs(&word, 2, None).unwrap();
    assert!(!short.chunks_exact(17).any(|gate| gate[0] == b'C'));
}

#[test]
fn post_route_synthesis_preserves_spectators_and_scalar() {
    let mut word = Vec::new();
    push(&mut word, b'C', 2, 0, 0.);
    push(&mut word, b'Z', 1, 0, 0.23);
    push(&mut word, b'Z', 0, 0, 2. * PI);
    push(&mut word, b'C', 2, 0, 0.);
    let (short, phase) = resynthesize_pairs(&word, 3, None).unwrap();
    assert_eq!(short, word[17..34]);
    assert!((phase.abs() - PI).abs() < 1e-12);
}

#[test]
fn post_route_synthesis_stops_at_crossing_pairs() {
    let mut word = Vec::new();
    for (a, b) in [(0, 1), (1, 2), (0, 1)] {
        push(&mut word, b'C', a, b, 0.);
        push(&mut word, b'Z', b, 0, 0.37);
    }
    assert!(resynthesize_pairs(&word, 3, None).is_none());
}

#[test]
fn alternate_shortest_path_exposes_a_missing_z_mask() {
    // Both four-CX words implement a remote CX(0,2). Only one
    // visits the Z(1)Z(2) parity after the first gate.
    let slots = [0, 1, 2];
    let mut input = Vec::new();
    push(&mut input, b'Z', 2, 0, 0.41);
    let mut frame = Frames::new();
    for (a, b) in [(0, 1), (1, 2), (0, 1), (1, 2)] {
        frame.cx(a, b);
    }
    let pulses = [(0, 6)];
    let mut out = Vec::new();
    assert!(!replay_window(&input, &slots, frame.z, &pulses, &mut out));
    let mut search = WindowSearch {
        input: &input,
        slots: &slots,
        table: linear_table(3),
        remaining: 32,
    };
    out.clear();
    assert!(search.visit(4, frame, &pulses, &mut out));
    let mut expected = Vec::new();
    push(&mut expected, b'C', 1, 2, 0.);
    // CX(0,1) leaves row 2 unchanged. Backward matching emits
    // the rotation at the later of the two legal positions.
    push(&mut expected, b'C', 0, 1, 0.);
    expected.extend_from_slice(&input);
    for (a, b) in [(1, 2), (0, 1)] {
        push(&mut expected, b'C', a, b, 0.);
    }
    assert_eq!(out, expected);
}

#[test]
fn detour_requires_two_cxs_and_preserves_local_angle() {
    let mut pulse = Vec::new();
    push(&mut pulse, b'Z', 1, 0, -0.6);
    let mut search = WindowSearch {
        input: &pulse,
        slots: &[0, 1],
        table: linear_table(2),
        remaining: 32,
    };
    let mut out = Vec::new();
    assert!(!search.visit(1, Frames::new(), &[(0, 3)], &mut out));
    assert!(out.is_empty());
    assert!(search.visit(2, Frames::new(), &[(0, 3)], &mut out));
    let mut expected = Vec::new();
    push(&mut expected, b'C', 0, 1, 0.);
    expected.extend_from_slice(&pulse);
    push(&mut expected, b'C', 0, 1, 0.);
    assert_eq!(out, expected);
}

#[test]
fn rotated_cut_requires_a_physical_closing_edge() {
    let mut word = Vec::new();
    push(&mut word, b'C', 0, 3, 0.);
    let mut scratch = [0usize; 8];
    let graph = vec![vec![1, 3], vec![0, 2], vec![1, 3], vec![0, 2]];
    let path = [0, 1, 2, 3];
    assert_eq!(
        rotated_path(&path, &graph, &word, &mut scratch),
        Some([2, 3, 0, 1].as_slice())
    );
    let line = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
    assert!(rotated_path(&path, &line, &word, &mut scratch).is_none());
}
#[test]
fn parity_replay_preserves_pulse_order_across_swaps() {
    let mut exchange = Vec::new();
    for (a, b) in [(3, 1), (1, 3), (3, 1)] {
        push(&mut exchange, b'C', a, b, 0.);
    }
    let mut word = exchange.clone();
    let mut expected = Vec::new();
    for (tag, angle) in [(b'S', 0.), (b'Z', 0.37), (b'X', 0.)] {
        push(&mut word, tag, 1, 0, angle);
        push(&mut expected, tag, 3, 0, angle);
    }
    word.extend_from_slice(&exchange);
    assert_eq!(
        parity_windows(&word, &[2, 0, 3, 1], false, &mut false),
        Some(expected)
    );
}

#[test]
fn parity_replay_refuses_unreachable_multiwire_pulses() {
    for (tag, wire) in [(b'Z', 1), (b'X', 0), (b'S', 0)] {
        let mut word = Vec::new();
        push(&mut word, b'C', 0, 1, 0.);
        push(&mut word, tag, wire, 0, 0.31);
        push(&mut word, b'C', 0, 1, 0.);
        assert!(parity_windows(&word, &[0, 1, 2], true, &mut false).is_none());
    }
}

#[test]
fn window_path_respects_edges_and_rejects_a_star() {
    let target = |graph| Topology {
        graph,
        path: None,
        distance: OnceLock::new(),
        window_path: OnceLock::new(),
    };
    let ring = target(vec![vec![2, 3], vec![2, 3], vec![0, 1], vec![0, 1]]);
    assert_eq!(window_path(&ring), Some([0, 2, 1, 3].as_slice()));
    let star = target(vec![vec![1, 2, 3], vec![0], vec![0], vec![0]]);
    assert_eq!(window_path(&star), None);
}

#[test]
fn swap_transports_pending_pulses_in_both_directions() {
    let mut before = Vec::new();
    push(&mut before, b'Z', 0, 0, 0.25);
    push(&mut before, b'S', 0, 0, 0.);
    let mut swap = Vec::new();
    for (a, b) in [(0, 1), (1, 0), (0, 1)] {
        push(&mut swap, b'C', a, b, 0.);
    }
    assert!(cross_swaps(&before, 3, false).is_none());
    before.extend_from_slice(&swap);
    let mut after = swap;
    push(&mut after, b'Z', 1, 0, 0.25);
    push(&mut after, b'S', 1, 0, 0.);
    assert_eq!(cross_swaps(&before, 3, false), Some(after.clone()));
    assert_eq!(cross_swaps(&after, 3, true), Some(before.clone()));
    before.truncate(before.len() - 17);
    assert!(cross_swaps(&before, 3, false).is_none());
}

#[test]
fn line_swap_cache_matches_direct_compression() {
    let a = prepare_topology(4, vec![(0, 1), (1, 2), (2, 3)]).unwrap();
    let b = prepare_topology(4, vec![(0, 2), (2, 1), (1, 3)]).unwrap();
    let mut word = Vec::new();
    for i in 0..24 {
        push(&mut word, b'C', 1, 2, 0.);
        push(&mut word, b'C', 2, 1, 0.);
        push(&mut word, b'Z', 2, 0, i as f64 / 10.);
        if i == 0 {
            continue;
        }
        for t in [&a, &b, &a] {
            for extra in [0, 2] {
                let best = packed_cost(&word, 4, Some(extra)).unwrap();
                let direct = compress_validated_swaps(t, &word, extra, best).unwrap();
                assert_eq!(compact_swaps(t, &word, extra).unwrap(), direct);
            }
        }
    }
}

#[test]
fn failed_walk_keys_preserve_axis_order_and_budget() {
    let mut input = Vec::new();
    push(&mut input, b'Z', 1, 0, 0.3);
    push(&mut input, b'X', 2, 0, 0.);
    let pulses = [(0, 3), (1, 5)];
    let key = failed_walk_key(&input, &pulses, 3, IDENTITY, true);
    assert_ne!(key, failed_walk_key(&input, &pulses, 4, IDENTITY, true));
    assert_ne!(key, failed_walk_key(&input, &pulses, 3, IDENTITY, false));
    assert_ne!(
        key,
        failed_walk_key(&input, &[(1, 5), (0, 3)], 3, IDENTITY, true)
    );
    input[17] = b'S';
    input[9] ^= 1;
    assert_eq!(key, failed_walk_key(&input, &pulses, 3, IDENTITY, true));
    input[17] = b'Z';
    assert_ne!(key, failed_walk_key(&input, &pulses, 3, IDENTITY, true));
}

#[test]
fn schedule_reuse_checks_topology_and_scalar_cost() {
    let line = prepare_topology(4, vec![(0, 1), (1, 2), (2, 3)]).unwrap();
    let ring = prepare_topology(4, vec![(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
    let star = prepare_topology(4, vec![(0, 1), (0, 2), (0, 3)]).unwrap();
    let mut word = Vec::new();
    for i in 0..130 {
        push(&mut word, b'C', 1, 2, 0.);
        if i < 2 {
            continue;
        }
        for target in [&line, &ring, &line] {
            for extra in [0, 2] {
                let best = packed_cost(&word, 4, Some(extra)).unwrap();
                let expected =
                    schedule_validated(&word, 4, target.0.path.as_deref(), extra, best)
                        .unwrap();
                assert_eq!(compact_schedule(target, &word, extra).unwrap(), expected);
            }
        }
    }
    assert!(compact_schedule(&star, &word[..120 * 17], 0).is_err());
    assert_eq!(
        reversal_sites(&vec![("cz".into(), vec![0, 1], vec![]); 6], 10, 4),
        [0, 5, 3]
    );
}

#[test]
fn schedule_moves_controls_but_obeys_target_barriers() {
    let mut word = Vec::new();
    push(&mut word, b'S', 1, 0, 0.);
    push(&mut word, b'C', 0, 1, 0.);
    push(&mut word, b'Z', 0, 0, 0.3);
    push(&mut word, b'Z', 1, 0, -0.4);
    let early = fill_idle_slots(&word, false);
    assert_eq!(cost(&early, 2).2, 3);
    assert_eq!(&early[34..51], &word[17..34]);
    assert_eq!(&early[51..68], &word[51..68]);
    let mut barrier = Vec::new();
    push(&mut barrier, b'C', 0, 1, 0.);
    push(&mut barrier, b'Z', 1, 0, 0.3);
    push(&mut barrier, b'C', 0, 1, 0.);
    for reverse in [false, true] {
        assert_eq!(fill_idle_slots(&barrier, reverse), barrier);
        assert_eq!(expose_linear_runs(&barrier, 2, reverse), barrier);
    }
}

#[test]
fn only_a_commuting_suffix_can_cross_a_cx() {
    let mut word = Vec::new();
    push(&mut word, b'Z', 0, 0, 0.1);
    push(&mut word, b'S', 0, 0, 0.);
    push(&mut word, b'Z', 0, 0, -0.1);
    push(&mut word, b'C', 0, 1, 0.);
    let exposed = expose_linear_runs(&word, 2, false);
    assert_eq!(&exposed[..34], &word[..34]);
    assert_eq!(&exposed[34..51], &word[51..68]);
    assert_eq!(&exposed[51..68], &word[34..51]);
}
