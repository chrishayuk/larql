//! S3: integers stay exact, conversions round as documented, types never mix.
mod common;
use common::*;
use larql_program::ir::{DType, Func, Keep, Op, Red, Ties};
use larql_program::tensor::*;
use larql_program::{Data, Tensor};
use serde_json::json;

const PAST: i64 = (1 << 53) + 1;

fn ints(v: &[i64]) -> Tensor {
    Tensor::i64s(&[v.len()], v.to_vec()).unwrap()
}
fn reals(v: &[f64]) -> Tensor {
    Tensor::f64s(&[v.len()], v.to_vec()).unwrap()
}

#[test]
fn integers_past_two_to_the_53_stay_exact_until_a_cast_says_otherwise() {
    let keys = ints(&[PAST - 1, PAST, PAST + 1]);
    let d = arithmetic(&keys, &ints(&[PAST, PAST, PAST]), &Op::Sub {}).unwrap();
    assert_eq!(d.as_i64().unwrap(), [-1, 0, 1]);
    // the same three integers are only two different reals
    let r = cast(&keys, DType::F64).unwrap();
    let r = r.as_f64().unwrap();
    assert_eq!(r[0], r[1]);
    assert_ne!(r[1], r[2]);
    let half = cast(&ints(&[(1 << 24) + 1]), DType::F32).unwrap();
    assert_eq!(half.as_f32().unwrap(), [16_777_216.0]);
}

#[test]
fn integer_overflow_is_refused_in_every_operation() {
    for (x, y, op) in [
        (i64::MAX, 1, Op::Add {}),
        (i64::MIN, 1, Op::Sub {}),
        (0, i64::MIN, Op::Sub {}),
        (i64::MAX, 2, Op::Mul {}),
        (i64::MIN, -1, Op::Mul {}),
    ] {
        let e = arithmetic(&ints(&[x]), &ints(&[y]), &op).unwrap_err();
        assert!(e.to_string().contains("overflow"), "{x} {y}: {e}");
    }
    let ok = arithmetic(&ints(&[i64::MIN]), &ints(&[0]), &Op::Add {}).unwrap();
    assert_eq!(ok.as_i64().unwrap(), [i64::MIN]);
}

#[test]
fn types_never_mix_and_reals_never_become_integers() {
    let (i, d) = (ints(&[1]), reals(&[1.0]));
    let f = cast(&d, DType::F32).unwrap();
    for (x, y) in [(&i, &d), (&d, &f), (&i, &f)] {
        assert!(arithmetic(x, y, &Op::Add {}).is_err());
    }
    assert!(cast(&d, DType::I64).is_err() && cast(&f, DType::I64).is_err());
    assert!(arithmetic(&i, &i, &Op::Div {}).is_err());
    let p = declaration(
        vec![
            s("r", json!({"op": "cast", "to": "f64"}), "x"),
            s("y", op("add"), "r x"),
        ],
        json!({}),
        json!({}),
    );
    assert!(refusal(&p).contains("cast"), "{}", refusal(&p));
    let p = declaration(
        vec![
            s("r", json!({"op": "cast", "to": "f64"}), "x"),
            s("y", json!({"op": "cast", "to": "i64"}), "r"),
        ],
        json!({}),
        json!({}),
    );
    assert!(refusal(&p).contains("cannot become"), "{}", refusal(&p));
}

#[test]
fn narrowing_rounds_to_nearest_and_widening_is_exact() {
    let x = reals(&[0.1, 1.0 + f64::EPSILON, 1e300]);
    let f = cast(&x, DType::F32).unwrap();
    assert_eq!(f.as_f32().unwrap(), [0.1f32, 1.0, f32::INFINITY]);
    let w = cast(&f, DType::F64).unwrap();
    assert_eq!(w.as_f64().unwrap()[0], f64::from(0.1f32));
}

#[test]
fn a_sum_accumulates_in_the_type_of_its_inputs_in_ascending_order() {
    let t = Tensor::f32s(&[3], vec![1.0, 1e8, -1e8]).unwrap();
    assert_eq!(
        reduce(&t, Red::Sum, false).unwrap().as_f32().unwrap(),
        [0.0]
    );
    let wide = cast(&t, DType::F64).unwrap();
    assert_eq!(
        reduce(&wide, Red::Sum, false).unwrap().as_f64().unwrap(),
        [1.0]
    );
}

#[test]
fn the_row_by_row_contraction_is_the_general_one_bit_for_bit() {
    let mut seed = 7u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    for (r, c) in [(1, 1), (3, 5), (17, 17), (93, 111), (4, 0)] {
        let x = Tensor::f64s(&[r], (0..r).map(|_| next()).collect()).unwrap();
        let m = Tensor::f64s(&[r, c], (0..r * c).map(|_| next()).collect()).unwrap();
        // other letters, the same meaning, and no shortcut
        let (fast, slow) = (contract(&x, &m, "i,ij->j"), contract(&x, &m, "a,ab->b"));
        assert!(fast.unwrap().same_bits(&slow.unwrap()));
    }
}

#[test]
fn contraction_names_its_axes_and_refuses_what_it_cannot_mean() {
    let a = Tensor::f64s(&[2, 2], vec![1., 2., 3., 4.]).unwrap();
    let b = reals(&[10., 100.]);
    assert_eq!(
        contract(&a, &b, "ij,j->i").unwrap().as_f64().unwrap(),
        [210., 430.]
    );
    assert_eq!(
        contract(&a, &b, "ij,i->j").unwrap().as_f64().unwrap(),
        [310., 420.]
    );
    assert_eq!(contract(&a, &b, "ij,k->jik").unwrap().shape, [2, 2, 2]);
    assert_eq!(
        contract(&b, &b, "i,i->").unwrap().as_f64().unwrap(),
        [10100.]
    );
    for spec in ["ii,i->i", "ij,j->k", "ij->i", "iJ,j->i", "ij,j,k->i"] {
        assert!(contract(&a, &b, spec).is_err(), "{spec}");
    }
    assert!(contract(&a, &reals(&[0.; 3]), "ij,j->i").is_err());
}

#[test]
fn selection_order_ties_and_filters() {
    let t = reals(&[1., 3., 3., -1., f64::NEG_INFINITY, 3.]);
    let ids = |c, k, ties| select(&t, c, k, ties).unwrap().as_i64().unwrap().to_vec();
    assert_eq!(ids(None, Keep::Finite, Ties::LowestIndex), [1, 2, 5, 0, 3]);
    assert_eq!(ids(Some(2), Keep::Finite, Ties::HighestIndex), [5, 2]);
    assert_eq!(ids(None, Keep::Positive, Ties::LowestIndex), [1, 2, 5, 0]);
}

#[test]
fn grouping_and_taking_refuse_keys_out_of_range() {
    let v = reals(&[1.0, 2.0, -3.0, 0.5]);
    let k = ints(&[2, 0, 2, 0]);
    let sum = group(&v, &k, Red::Sum, 4).unwrap();
    assert_eq!(sum.as_f64().unwrap(), [2.5, 0.0, -2.0, 0.0]);
    let max = group(&v, &k, Red::Max, 4).unwrap();
    assert_eq!(
        max.as_f64().unwrap(),
        [2.0, f64::NEG_INFINITY, 1.0, f64::NEG_INFINITY]
    );
    assert!(group(&v, &k, Red::Sum, 2).is_err());
    assert!(group(&v, &ints(&[-1, 0, 0, 0]), Red::Sum, 4).is_err());
    assert!(take(&v, &ints(&[4]), 0).is_err() && take(&v, &ints(&[-1]), 0).is_err());
}

#[test]
fn functions_concat_bucket_and_slice() {
    let t = reals(&[0.0, 1.0, 25.0]);
    let f = |func| map(&t, func).unwrap().as_f64().unwrap().to_vec();
    assert_eq!(f(Func::Neg)[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(f(Func::Square), [0.0, 1.0, 625.0]);
    assert_eq!(
        f(Func::Softplus),
        [2f64.ln(), (1.0 + 1f64.exp()).ln(), 25.0]
    );
    assert_eq!(f(Func::Log)[1], 0.0);
    assert_eq!(f(Func::Sqrt)[2], 5.0);
    assert_eq!(f(Func::Tanh)[0], 0.0);
    assert_eq!(f(Func::Exp)[0], 1.0);
    assert_eq!(
        bucket(&ints(&[0, 2, 9]), &[1, 3, 7])
            .unwrap()
            .as_i64()
            .unwrap(),
        [0, 1, 3]
    );
    assert_eq!(slice(&t, 0, 1, 3).unwrap().as_f64().unwrap(), [1.0, 25.0]);
    assert!(slice(&t, 0, 2, 4).is_err() && slice(&t, 1, 0, 1).is_err());
    let both = concat(&[t.clone().into(), t.clone().into()]).unwrap();
    assert_eq!(both.shape, [6]);
    assert!(concat(&[t.clone().into(), ints(&[1]).into()]).is_err());
    assert!(map(&ints(&[1]), Func::Exp).is_err());
    assert!(Tensor::new(vec![2], Data::F64(vec![1.0])).is_err());
}

#[test]
fn same_bits_tells_zeros_and_types_apart() {
    assert!(!reals(&[0.0]).same_bits(&reals(&[-0.0])));
    assert!(reals(&[f64::NAN]).same_bits(&reals(&[f64::NAN])));
    assert!(!ints(&[0]).same_bits(&reals(&[0.0])));
}

/// QLM-VINDEX-003: `sin`, `cos` and `pow` are the platform's, in each type,
/// and a result that is not finite is refused rather than carried.
#[test]
fn sine_cosine_and_power_are_the_platforms_and_refuse_what_is_not_finite() {
    let x = reals(&[0.0, 0.5, -3.0, 1e6]);
    let sin = map(&x, Func::Sin).unwrap();
    let cos = map(&x, Func::Cos).unwrap();
    for (i, v) in [0.0f64, 0.5, -3.0, 1e6].into_iter().enumerate() {
        assert_eq!(sin.as_f64().unwrap()[i].to_bits(), v.sin().to_bits());
        assert_eq!(cos.as_f64().unwrap()[i].to_bits(), v.cos().to_bits());
    }
    let narrow = cast(&x, DType::F32).unwrap();
    let s32 = map(&narrow, Func::Sin).unwrap();
    assert_eq!(s32.as_f32().unwrap()[1].to_bits(), 0.5f32.sin().to_bits());

    let base = reals(&[10_000.0]);
    let p = arithmetic(&base, &reals(&[-0.25, 0.0, -0.75]), &Op::Pow {}).unwrap();
    for (i, e) in [-0.25f64, 0.0, -0.75].into_iter().enumerate() {
        assert_eq!(
            p.as_f64().unwrap()[i].to_bits(),
            10_000f64.powf(e).to_bits()
        );
    }
    let e = arithmetic(&base, &reals(&[400.0]), &Op::Pow {}).unwrap_err();
    assert!(e.to_string().contains("not finite"), "{e}");
    let e = arithmetic(&reals(&[-8.0]), &reals(&[0.5]), &Op::Pow {}).unwrap_err();
    assert!(e.to_string().contains("not finite"), "{e}");
    let infinite = reals(&[f64::INFINITY]);
    for f in [Func::Sin, Func::Cos] {
        let e = map(&infinite, f).unwrap_err();
        assert!(e.to_string().contains("not finite"), "{f:?}: {e}");
    }
    assert!(arithmetic(&ints(&[2]), &ints(&[3]), &Op::Pow {}).is_err());
    assert!(arithmetic(&base, &narrow, &Op::Pow {}).is_err());
}
