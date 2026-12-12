//! Translate classical parity assignments to and from native Store operations.

use anyhow::{Context, Result, bail};
use qiskit_circuit::bit::ShareableClbit;
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::classical::expr::{BinaryOp, Expr, Value, Var};
use qiskit_circuit::classical::types::Type;
use qiskit_circuit::operations::Store;

use crate::feedback_predicate::{binary, operands};

pub type Assignment = (Vec<u32>, u32, bool);

pub fn pack((sources, target, constant): Assignment, clbits: &[ShareableClbit]) -> Result<Store> {
    let bit = |index: u32| {
        let bit = clbits
            .get(index as usize)
            .context("invalid classical assignment bit")?;
        Ok(Expr::Var(Var::Bit { bit: bit.clone() }))
    };
    let lhs = bit(target)?;
    let mut terms = sources.into_iter().map(bit).collect::<Result<Vec<_>>>()?;
    if constant || terms.is_empty() {
        terms.push(Expr::Value(Value::Uint {
            raw: u8::from(constant).into(),
            ty: Type::Bool,
        }));
    }
    let rhs = terms
        .into_iter()
        .reduce(|left, right| binary(BinaryOp::BitXor, left, right))
        .context("missing classical assignment value")?;
    Ok(Store::new(lhs, rhs))
}

pub fn unpack(
    store: &Store,
    circuit: &CircuitData,
    map: impl Fn(u32) -> u32,
) -> Result<Assignment> {
    let bit = |value: &ShareableClbit| {
        circuit
            .clbits()
            .find(value)
            .map(|slot| map(slot.0))
            .context("classical assignment bit absent in output")
    };
    let Expr::Var(Var::Bit { bit: target }) = store.lvalue() else {
        bail!("unsupported classical assignment destination");
    };
    let mut sources = Vec::new();
    let mut constant = false;
    for value in operands(store.rvalue(), BinaryOp::BitXor) {
        match value {
            Expr::Var(Var::Bit { bit: source }) => sources.push(bit(source)?),
            Expr::Value(Value::Uint {
                raw,
                ty: Type::Bool,
            }) if raw.bits() <= 1 => {
                constant ^= raw.bits() != 0;
            }
            _ => bail!("unsupported compiled classical assignment"),
        }
    }
    Ok((sources, bit(target)?, constant))
}
