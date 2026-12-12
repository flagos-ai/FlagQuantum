//! Lower FlagQuantum's disjunction of bit tests to upstream classical expressions.

use anyhow::{Context, Result, bail, ensure};
use qiskit_circuit::bit::ShareableClbit;
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::classical::expr::{Binary, BinaryOp, Expr, Value, Var};
use qiskit_circuit::classical::types::Type;
use qiskit_circuit::operations::Condition;

pub type Predicate = Vec<Vec<(u32, bool)>>;

pub fn binary(op: BinaryOp, left: Expr, right: Expr) -> Expr {
    let constant = left.is_const() && right.is_const();
    Expr::Binary(Box::new(Binary {
        op,
        left,
        right,
        ty: Type::Bool,
        constant,
    }))
}

pub fn pack(predicate: Predicate, clbits: &[ShareableClbit]) -> Result<(Condition, Vec<u32>)> {
    if let [clause] = predicate.as_slice() {
        if let [(slot, expected)] = clause.as_slice() {
            let bit = clbits.get(*slot as usize).context("invalid feedback bit")?;
            return Ok((Condition::Bit(bit.clone(), *expected), vec![*slot]));
        }
    }
    let mut reads = Vec::new();
    let mut disjunction = Vec::with_capacity(predicate.len());
    for clause in predicate {
        let mut tests = Vec::with_capacity(clause.len());
        for (slot, expected) in clause {
            let bit = clbits.get(slot as usize).context("invalid feedback bit")?;
            reads.push(slot);
            tests.push(binary(
                BinaryOp::Equal,
                Expr::Var(Var::Bit { bit: bit.clone() }),
                Expr::Value(Value::Uint {
                    raw: u8::from(expected).into(),
                    ty: Type::Bool,
                }),
            ));
        }
        disjunction.push(
            tests
                .into_iter()
                .reduce(|left, right| binary(BinaryOp::LogicAnd, left, right))
                .context("empty feedback clause")?,
        );
    }
    let expression = disjunction
        .into_iter()
        .reduce(|left, right| binary(BinaryOp::LogicOr, left, right))
        .context("empty feedback predicate")?;
    reads.sort_unstable();
    reads.dedup();
    Ok((Condition::Expr(expression), reads))
}

pub fn operands(expression: &Expr, operator: BinaryOp) -> Vec<&Expr> {
    let mut result = Vec::new();
    let mut pending = vec![expression];
    while let Some(expression) = pending.pop() {
        match expression {
            Expr::Binary(binary) if binary.op == operator => {
                pending.extend([&binary.right, &binary.left]);
            }
            _ => result.push(expression),
        }
    }
    result
}

pub fn unpack(condition: &Condition, circuit: &CircuitData) -> Result<Predicate> {
    let slot = |bit: &ShareableClbit| {
        circuit
            .clbits()
            .find(bit)
            .map(|index| index.0)
            .context("feedback bit absent in output")
    };
    match condition {
        Condition::Bit(bit, expected) => Ok(vec![vec![(slot(bit)?, *expected)]]),
        Condition::Expr(expression) => operands(expression, BinaryOp::LogicOr)
            .into_iter()
            .map(|clause| {
                operands(clause, BinaryOp::LogicAnd)
                    .into_iter()
                    .map(|test| {
                        let Expr::Binary(binary) = test else {
                            bail!("unsupported feedback test");
                        };
                        let (
                            Expr::Var(Var::Bit { bit }),
                            Expr::Value(Value::Uint {
                                ty: Type::Bool,
                                raw,
                            }),
                        ) = (&binary.left, &binary.right)
                        else {
                            bail!("unsupported feedback test operands");
                        };
                        ensure!(
                            binary.op == BinaryOp::Equal && raw.bits() <= 1,
                            "invalid feedback test"
                        );
                        Ok((slot(bit)?, raw.bits() != 0))
                    })
                    .collect()
            })
            .collect(),
        _ => bail!("unsupported compiled feedback condition"),
    }
}
