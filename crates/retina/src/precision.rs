//! Mixed precision: a model's convolutions and matrix products in half
//! precision, and the rest of it as it was saved.

use crate::proto::{Fields, put_bytes, put_varint_field, text, varint};

/// The arithmetic a [`Model`](crate::Model) runs in.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Precision {
    /// As the model was saved: single precision, its convolutions and matrix
    /// products on TF32's tensor cores.
    #[default]
    Single,
    /// Its convolutions and matrix products in half precision, at twice
    /// TF32's rate on tensor cores, and the rest as it was saved,
    /// normalization included, as PyTorch's autocast runs a model. Its
    /// inputs and outputs stay single precision.
    Mixed,
}

/// The operators [`mixed`] moves to half precision: those whose float
/// inputs are all data, so a cast on each is all it takes.
const HALF: [&str; 4] = ["Conv", "ConvTranspose", "Gemm", "MatMul"];

/// `ModelProto.graph`; `GraphProto`'s nodes, initializers, outputs, and value
/// infos; `NodeProto`'s inputs, outputs, name, op type, attributes, and
/// domain; `AttributeProto`'s name, integer, graphs, and type; and the name
/// of `ValueInfoProto` and the data type of `TensorProto`.
const GRAPH: u32 = 7;
const NODE: u32 = 1;
const INITIALIZER: u32 = 5;
const GRAPH_OUTPUT: u32 = 12;
const VALUE_INFO: u32 = 13;
const NODE_INPUT: u32 = 1;
const NODE_OUTPUT: u32 = 2;
const NODE_NAME: u32 = 3;
const OP_TYPE: u32 = 4;
const ATTRIBUTE: u32 = 5;
const DOMAIN: u32 = 7;
const ATTRIBUTE_NAME: u32 = 1;
const ATTRIBUTE_INT: u32 = 3;
const ATTRIBUTE_GRAPH: u32 = 6;
const ATTRIBUTE_GRAPHS: u32 = 11;
const ATTRIBUTE_TYPE: u32 = 20;
const VALUE_NAME: u32 = 1;
const DATA_TYPE: u32 = 2;
/// `TensorProto.DataType`'s single and half precision floats, and
/// `AttributeProto.AttributeType.INT`.
const FLOAT: u64 = 1;
const FLOAT16: u64 = 10;
const INT: u64 = 2;

/// The ONNX model `model`, a single-precision one, with its convolutions and
/// matrix products in half precision: each casts its inputs to half
/// precision and its outputs back, except where it feeds another such
/// operator. ONNX Runtime folds the casts of the model's weights into
/// half-precision weights as it loads the model.
///
/// # Errors
///
/// `model` is not an ONNX model, holds half-precision tensors already, or
/// has subgraphs, whose operators this leaves out.
pub fn mixed(model: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(model.len() + 64 * 1024);
    let mut graphs = 0;
    for field in Fields(model) {
        let field = field?;
        if (field.number, field.wire) == (GRAPH, 2) {
            graphs += 1;
            put_bytes(&mut out, GRAPH, &graph(field.payload)?);
        } else {
            out.extend_from_slice(field.whole);
        }
    }
    if graphs == 1 {
        Ok(out)
    } else {
        Err("not an ONNX model of one graph".into())
    }
}

/// A node of the graph, read as far as the rewrite needs.
struct Node<'a> {
    op_type: &'a str,
    domain: &'a str,
    inputs: Vec<&'a str>,
    outputs: Vec<&'a str>,
    /// Its fields but its inputs and outputs, as they are.
    rest: Vec<&'a [u8]>,
    /// The whole node, as it is.
    payload: &'a [u8],
}

impl<'a> Node<'a> {
    fn read(payload: &'a [u8]) -> Result<Self, String> {
        let mut node = Self {
            op_type: "",
            domain: "",
            inputs: Vec::new(),
            outputs: Vec::new(),
            rest: Vec::new(),
            payload,
        };
        for field in Fields(payload) {
            let field = field?;
            match (field.number, field.wire) {
                (NODE_INPUT, 2) => node.inputs.push(text(field.payload)?),
                (NODE_OUTPUT, 2) => node.outputs.push(text(field.payload)?),
                (OP_TYPE, 2) => {
                    node.op_type = text(field.payload)?;
                    node.rest.push(field.whole);
                }
                (DOMAIN, 2) => {
                    node.domain = text(field.payload)?;
                    node.rest.push(field.whole);
                }
                (ATTRIBUTE, 2) => {
                    if has_subgraph(field.payload)? {
                        return Err("a model with subgraphs".into());
                    }
                    node.rest.push(field.whole);
                }
                _ => node.rest.push(field.whole),
            }
        }
        Ok(node)
    }

    fn half(&self) -> bool {
        matches!(self.domain, "" | "ai.onnx") && HALF.contains(&self.op_type)
    }

    /// The node with other inputs and outputs, and its other fields as they
    /// were.
    fn write(&self, inputs: &[String], outputs: &[String], out: &mut Vec<u8>) {
        let mut node = Vec::new();
        for input in inputs {
            put_bytes(&mut node, NODE_INPUT, input.as_bytes());
        }
        for output in outputs {
            put_bytes(&mut node, NODE_OUTPUT, output.as_bytes());
        }
        for field in &self.rest {
            node.extend_from_slice(field);
        }
        put_bytes(out, NODE, &node);
    }
}

/// Whether an attribute holds a graph of its own, as `If`'s and `Loop`'s do.
fn has_subgraph(attribute: &[u8]) -> Result<bool, String> {
    for field in Fields(attribute) {
        if matches!(field?.number, ATTRIBUTE_GRAPH | ATTRIBUTE_GRAPHS) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A `Cast` of `input` to `to`, as `output`, named `name`.
fn cast(name: &str, input: &str, output: &str, to: u64, out: &mut Vec<u8>) {
    let mut attribute = Vec::new();
    put_bytes(&mut attribute, ATTRIBUTE_NAME, b"to");
    put_varint_field(&mut attribute, ATTRIBUTE_INT, to);
    put_varint_field(&mut attribute, ATTRIBUTE_TYPE, INT);
    let mut node = Vec::new();
    put_bytes(&mut node, NODE_INPUT, input.as_bytes());
    put_bytes(&mut node, NODE_OUTPUT, output.as_bytes());
    put_bytes(&mut node, NODE_NAME, name.as_bytes());
    put_bytes(&mut node, OP_TYPE, b"Cast");
    put_bytes(&mut node, ATTRIBUTE, &attribute);
    put_bytes(out, NODE, &node);
}

/// The name a tensor takes in half precision.
fn half_name(name: &str) -> String {
    format!("{name}/retina_half")
}

/// The graph rewritten: its nodes, then its other fields as they were, but
/// for the value infos of tensors that are gone.
fn graph(payload: &[u8]) -> Result<Vec<u8>, String> {
    let mut nodes = Vec::new();
    let mut rest = Vec::new();
    let mut graph_outputs = Vec::new();
    for field in Fields(payload) {
        let field = field?;
        match (field.number, field.wire) {
            (NODE, 2) => nodes.push(Node::read(field.payload)?),
            (INITIALIZER, 2) => {
                if data_type(field.payload)? == Some(FLOAT16) {
                    return Err("a model in half precision already".into());
                }
                rest.push(field);
            }
            (GRAPH_OUTPUT, 2) => {
                graph_outputs.push(name(field.payload)?);
                rest.push(field);
            }
            _ => rest.push(field),
        }
    }

    // What still reads each tensor in single precision: the nodes left as
    // they are, and the graph's outputs.
    let mut single: std::collections::HashMap<&str, usize> = Default::default();
    for node in nodes.iter().filter(|node| !node.half()) {
        for input in node.inputs.iter().filter(|input| !input.is_empty()) {
            *single.entry(input).or_default() += 1;
        }
    }
    for output in &graph_outputs {
        *single.entry(output).or_default() += 1;
    }

    let mut out = Vec::with_capacity(payload.len() + 64 * 1024);
    // Each tensor's half-precision name, once a node has it.
    let mut halves: std::collections::HashMap<&str, String> = Default::default();
    let mut gone = std::collections::HashSet::new();
    let mut casts = 0_usize;
    for node in &nodes {
        if !node.half() {
            put_bytes(&mut out, NODE, node.payload);
            continue;
        }
        let mut inputs = Vec::with_capacity(node.inputs.len());
        for input in &node.inputs {
            if input.is_empty() {
                inputs.push(String::new());
                continue;
            }
            let half = match halves.get(input) {
                Some(half) => half.clone(),
                None => {
                    let half = half_name(input);
                    casts += 1;
                    cast(
                        &format!("retina_half_{casts}"),
                        input,
                        &half,
                        FLOAT16,
                        &mut out,
                    );
                    halves.insert(input, half.clone());
                    half
                }
            };
            inputs.push(half);
        }
        let outputs: Vec<String> = node
            .outputs
            .iter()
            .map(|output| half_name(output))
            .collect();
        node.write(&inputs, &outputs, &mut out);
        for (output, half) in node.outputs.iter().zip(&outputs) {
            halves.insert(output, half.clone());
            if single.get(output).copied().unwrap_or(0) > 0 {
                casts += 1;
                cast(
                    &format!("retina_half_{casts}"),
                    half,
                    output,
                    FLOAT,
                    &mut out,
                );
            } else {
                gone.insert(*output);
            }
        }
    }
    for field in rest {
        if (field.number, field.wire) == (VALUE_INFO, 2)
            && gone.contains(name(field.payload)?)
        {
            continue;
        }
        out.extend_from_slice(field.whole);
    }
    Ok(out)
}

/// The name of a `ValueInfoProto`.
fn name(value_info: &[u8]) -> Result<&str, String> {
    for field in Fields(value_info) {
        let field = field?;
        if (field.number, field.wire) == (VALUE_NAME, 2) {
            return text(field.payload);
        }
    }
    Ok("")
}

/// The data type of a `TensorProto`, if it says.
fn data_type(tensor: &[u8]) -> Result<Option<u64>, String> {
    for field in Fields(tensor) {
        let field = field?;
        if (field.number, field.wire) == (DATA_TYPE, 0) {
            return Ok(Some(varint(field.payload, &mut 0)?));
        }
    }
    Ok(None)
}
