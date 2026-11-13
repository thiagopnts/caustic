//! ONNX graphs built in Rust: a network's operators and weights put
//! together in memory, for [`Model::build`](crate::Model::build), rather
//! than read from a file.
//!
//! A graph's small weights travel inside it, and its large ones beside it,
//! as ONNX's external data, which [`Model::build`](crate::Model::build) hands
//! ONNX Runtime from memory: so a graph's weights may take more than the 2 GB
//! a Protocol Buffers message may hold.

use crate::proto::{put_bytes, put_f32_field, put_varint_field};

/// The element types of a graph's tensors.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum DataType {
    /// 32-bit floats.
    Float,
    /// 32-bit integers.
    Int32,
    /// 64-bit integers.
    Int64,
    /// Booleans, a byte each.
    Bool,
    /// IEEE half-precision floats.
    Float16,
    /// Brain floats: single precision's exponent, in 16 bits.
    BFloat16,
}

impl DataType {
    /// ONNX's number for it.
    fn code(self) -> u64 {
        match self {
            Self::Float => 1,
            Self::Int32 => 6,
            Self::Int64 => 7,
            Self::Bool => 9,
            Self::Float16 => 10,
            Self::BFloat16 => 16,
        }
    }

    /// The bytes a value takes.
    pub fn size(self) -> usize {
        match self {
            Self::Bool => 1,
            Self::Float16 | Self::BFloat16 => 2,
            Self::Float | Self::Int32 => 4,
            Self::Int64 => 8,
        }
    }
}

/// A tensor of a graph, by its name in it.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Value(String);

impl Value {
    /// Its name in the graph.
    pub fn name(&self) -> &str {
        &self.0
    }
}

/// An operator's attribute.
#[derive(Clone, PartialEq, Debug)]
#[non_exhaustive]
pub enum Attribute {
    /// An integer.
    Int(i64),
    /// Integers.
    Ints(Vec<i64>),
    /// A float.
    Float(f32),
    /// A string.
    String(String),
}

/// `ModelProto`'s, `GraphProto`'s, `NodeProto`'s, `AttributeProto`'s,
/// `TensorProto`'s, and `ValueInfoProto`'s fields that a graph writes, and
/// `AttributeProto.AttributeType`'s values.
mod field {
    pub const IR_VERSION: u32 = 1;
    pub const PRODUCER: u32 = 2;
    pub const GRAPH: u32 = 7;
    pub const OPSET: u32 = 8;
    pub const OPSET_DOMAIN: u32 = 1;
    pub const OPSET_VERSION: u32 = 2;
    pub const NODE: u32 = 1;
    pub const GRAPH_NAME: u32 = 2;
    pub const INITIALIZER: u32 = 5;
    pub const INPUT: u32 = 11;
    pub const OUTPUT: u32 = 12;
    pub const NODE_INPUT: u32 = 1;
    pub const NODE_OUTPUT: u32 = 2;
    pub const NODE_NAME: u32 = 3;
    pub const OP_TYPE: u32 = 4;
    pub const ATTRIBUTE: u32 = 5;
    pub const DOMAIN: u32 = 7;
    pub const ATTRIBUTE_NAME: u32 = 1;
    pub const ATTRIBUTE_FLOAT: u32 = 2;
    pub const ATTRIBUTE_INT: u32 = 3;
    pub const ATTRIBUTE_STRING: u32 = 4;
    pub const ATTRIBUTE_INTS: u32 = 8;
    pub const ATTRIBUTE_TYPE: u32 = 20;
    pub const TENSOR_DIMS: u32 = 1;
    pub const TENSOR_TYPE: u32 = 2;
    pub const TENSOR_NAME: u32 = 8;
    pub const TENSOR_RAW: u32 = 9;
    pub const TENSOR_EXTERNAL: u32 = 13;
    pub const TENSOR_LOCATION: u32 = 14;
    pub const ENTRY_KEY: u32 = 1;
    pub const ENTRY_VALUE: u32 = 2;
    pub const EXTERNAL: u64 = 1;
    pub const VALUE_NAME: u32 = 1;
    pub const VALUE_TYPE: u32 = 2;
    pub const TYPE_TENSOR: u32 = 1;
    pub const TENSOR_ELEMENT: u32 = 1;
    pub const TENSOR_SHAPE: u32 = 2;
    pub const SHAPE_DIM: u32 = 1;
    pub const DIM_VALUE: u32 = 1;
    pub const FLOAT: u64 = 1;
    pub const INT: u64 = 2;
    pub const STRING: u64 = 3;
    pub const INTS: u64 = 7;
}

/// The ONNX IR version and default-domain opset a graph is written for:
/// ONNX 1.15's, which ONNX Runtime 1.17 and later read.
const IR_VERSION: u64 = 9;
const OPSET: u64 = 20;
/// The operator domain of ONNX Runtime's own operators, such as fused
/// attention.
pub const MICROSOFT: &str = "com.microsoft";
/// The name a graph's external weights go by, as if a file.
pub(crate) const WEIGHTS: &str = "weights";
/// The largest weight a graph writes inline, in bytes, as ONNX's own tools
/// do; larger ones are external, each from a multiple of
/// [`WEIGHT_ALIGNMENT`].
const INLINE: usize = 1024;
const WEIGHT_ALIGNMENT: usize = 4096;

/// An ONNX graph under construction: inputs, weights, operators, and
/// outputs, written as a model by [`to_model`](Self::to_model).
#[derive(Debug, Default)]
pub struct Graph {
    name: String,
    nodes: Vec<u8>,
    branches: Vec<Vec<u8>>,
    weights: Vec<u8>,
    initializers: Vec<u8>,
    inputs: Vec<u8>,
    outputs: Vec<u8>,
    next: usize,
    microsoft: bool,
}

impl Graph {
    /// An empty graph called `name`.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            ..Self::default()
        }
    }

    /// An input called `name`, of `dtype` and the fixed `shape`.
    pub fn input(&mut self, name: &str, dtype: DataType, shape: &[i64]) -> Value {
        put_bytes(
            &mut self.inputs,
            field::INPUT,
            &value_info(name, dtype, shape),
        );
        Value(name.to_owned())
    }

    /// A weight called `name`, of `dtype` and `shape`: its values, in row
    /// order, as `dtype`'s little-endian bytes. One of more than a kilobyte
    /// is external; see [`weights`](Self::weights).
    ///
    /// # Panics
    ///
    /// `bytes` does not hold `shape`'s values of `dtype`.
    pub fn initializer(
        &mut self,
        name: &str,
        dtype: DataType,
        shape: &[i64],
        bytes: &[u8],
    ) -> Value {
        let count: i64 = shape.iter().product();
        assert_eq!(
            bytes.len(),
            count as usize * dtype.size(),
            "{name}: bytes for {shape:?} of {dtype:?}"
        );
        let mut tensor = Vec::with_capacity(bytes.len() + 64);
        for dim in shape {
            put_varint_field(&mut tensor, field::TENSOR_DIMS, *dim as u64);
        }
        put_varint_field(&mut tensor, field::TENSOR_TYPE, dtype.code());
        put_bytes(&mut tensor, field::TENSOR_NAME, name.as_bytes());
        if bytes.len() <= INLINE {
            put_bytes(&mut tensor, field::TENSOR_RAW, bytes);
        } else {
            let offset = self.weights.len().next_multiple_of(WEIGHT_ALIGNMENT);
            self.weights.resize(offset, 0);
            self.weights.extend_from_slice(bytes);
            let length = bytes.len().to_string();
            let offset = offset.to_string();
            for (key, value) in [
                ("location", WEIGHTS),
                ("offset", &offset),
                ("length", &length),
            ] {
                let mut entry = Vec::new();
                put_bytes(&mut entry, field::ENTRY_KEY, key.as_bytes());
                put_bytes(&mut entry, field::ENTRY_VALUE, value.as_bytes());
                put_bytes(&mut tensor, field::TENSOR_EXTERNAL, &entry);
            }
            put_varint_field(&mut tensor, field::TENSOR_LOCATION, field::EXTERNAL);
        }
        put_bytes(&mut self.initializers, field::INITIALIZER, &tensor);
        Value(name.to_owned())
    }

    /// A constant of 32-bit floats, of `shape`.
    pub fn constant_f32(&mut self, shape: &[i64], values: &[f32]) -> Value {
        let name = self.fresh("const");
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.initializer(&name, DataType::Float, shape, &bytes)
    }

    /// A constant of 64-bit integers, of `shape`, as shapes and axes are.
    pub fn constant_i64(&mut self, shape: &[i64], values: &[i64]) -> Value {
        let name = self.fresh("const");
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.initializer(&name, DataType::Int64, shape, &bytes)
    }

    /// The operator `op` of ONNX's own domain on `inputs`: its one output.
    pub fn op(
        &mut self,
        op: &str,
        inputs: &[&Value],
        attributes: &[(&str, Attribute)],
    ) -> Value {
        let inputs: Vec<Option<&Value>> = inputs.iter().copied().map(Some).collect();
        self.op_in("", op, &inputs, attributes, 1).remove(0)
    }

    /// The operator `op` of `domain`, `""` for ONNX's own or [`MICROSOFT`],
    /// on `inputs`, `None` for an optional one left out: its first `outputs`
    /// outputs.
    pub fn op_in(
        &mut self,
        domain: &str,
        op: &str,
        inputs: &[Option<&Value>],
        attributes: &[(&str, Attribute)],
        outputs: usize,
    ) -> Vec<Value> {
        self.microsoft |= domain == MICROSOFT;
        let name = self.fresh(op);
        let results: Vec<Value> = (0..outputs)
            .map(|index| Value(format!("{name}:{index}")))
            .collect();
        let mut node = Vec::new();
        for input in inputs {
            put_bytes(
                &mut node,
                field::NODE_INPUT,
                input.map_or("", Value::name).as_bytes(),
            );
        }
        for result in &results {
            put_bytes(&mut node, field::NODE_OUTPUT, result.name().as_bytes());
        }
        put_bytes(&mut node, field::NODE_NAME, name.as_bytes());
        put_bytes(&mut node, field::OP_TYPE, op.as_bytes());
        for (key, value) in attributes {
            put_bytes(&mut node, field::ATTRIBUTE, &attribute(key, value));
        }
        if !domain.is_empty() {
            put_bytes(&mut node, field::DOMAIN, domain.as_bytes());
        }
        put_bytes(&mut self.nodes, field::NODE, &node);
        results
    }

    /// Makes `value` the output called `name`, of `dtype` and the fixed
    /// `shape`.
    pub fn output(&mut self, value: &Value, name: &str, dtype: DataType, shape: &[i64]) {
        let mut node = Vec::new();
        put_bytes(&mut node, field::NODE_INPUT, value.name().as_bytes());
        put_bytes(&mut node, field::NODE_OUTPUT, name.as_bytes());
        put_bytes(
            &mut node,
            field::NODE_NAME,
            format!("output_{name}").as_bytes(),
        );
        put_bytes(&mut node, field::OP_TYPE, b"Identity");
        put_bytes(&mut self.nodes, field::NODE, &node);
        put_bytes(
            &mut self.outputs,
            field::OUTPUT,
            &value_info(name, dtype, shape),
        );
    }

    /// The operators `build` adds, as a branch off the graph: operators that
    /// only outputs need, such as those of a cache a run leaves for the
    /// next.
    ///
    /// ONNX Runtime orders a graph's operators by a walk back from its
    /// outputs, depth first, from the last operator written: one that only
    /// an output needs, written among the others, runs after all of them,
    /// and holds its inputs till then. So a model writes its branches after
    /// its other operators, the latest first, and each runs as soon as its
    /// inputs are ready, the operators before them as they need them.
    pub fn branch<T>(&mut self, build: impl FnOnce(&mut Self) -> T) -> T {
        let main = std::mem::take(&mut self.nodes);
        let built = build(self);
        let branch = std::mem::replace(&mut self.nodes, main);
        self.branches.push(branch);
        built
    }

    /// The bytes the graph's weights and operators take so far.
    pub fn len(&self) -> usize {
        self.nodes.len()
            + self.branches.iter().map(Vec::len).sum::<usize>()
            + self.initializers.len()
            + self.weights.len()
    }

    /// The graph's external weights, which its model refers to by offset.
    pub fn weights(&self) -> &[u8] {
        &self.weights
    }

    /// Whether the graph has no weights or operators yet.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The graph as an ONNX model, less its external
    /// [`weights`](Self::weights).
    pub fn to_model(&self) -> Vec<u8> {
        let mut graph = Vec::with_capacity(
            self.len() - self.weights.len()
                + self.inputs.len()
                + self.outputs.len()
                + 256,
        );
        graph.extend_from_slice(&self.nodes);
        for branch in self.branches.iter().rev() {
            graph.extend_from_slice(branch);
        }
        put_bytes(&mut graph, field::GRAPH_NAME, self.name.as_bytes());
        graph.extend_from_slice(&self.initializers);
        graph.extend_from_slice(&self.inputs);
        graph.extend_from_slice(&self.outputs);
        let mut model = Vec::with_capacity(graph.len() + 64);
        put_varint_field(&mut model, field::IR_VERSION, IR_VERSION);
        put_bytes(&mut model, field::PRODUCER, b"retina");
        put_bytes(&mut model, field::GRAPH, &graph);
        put_bytes(&mut model, field::OPSET, &opset("", OPSET));
        if self.microsoft {
            put_bytes(&mut model, field::OPSET, &opset(MICROSOFT, 1));
        }
        model
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.next += 1;
        format!("{prefix}_{}", self.next)
    }
}

fn opset(domain: &str, version: u64) -> Vec<u8> {
    let mut opset = Vec::new();
    if !domain.is_empty() {
        put_bytes(&mut opset, field::OPSET_DOMAIN, domain.as_bytes());
    }
    put_varint_field(&mut opset, field::OPSET_VERSION, version);
    opset
}

fn attribute(name: &str, value: &Attribute) -> Vec<u8> {
    let mut out = Vec::new();
    put_bytes(&mut out, field::ATTRIBUTE_NAME, name.as_bytes());
    match value {
        Attribute::Int(value) => {
            put_varint_field(&mut out, field::ATTRIBUTE_INT, *value as u64);
            put_varint_field(&mut out, field::ATTRIBUTE_TYPE, field::INT);
        }
        Attribute::Ints(values) => {
            for value in values {
                put_varint_field(&mut out, field::ATTRIBUTE_INTS, *value as u64);
            }
            put_varint_field(&mut out, field::ATTRIBUTE_TYPE, field::INTS);
        }
        Attribute::Float(value) => {
            put_f32_field(&mut out, field::ATTRIBUTE_FLOAT, *value);
            put_varint_field(&mut out, field::ATTRIBUTE_TYPE, field::FLOAT);
        }
        Attribute::String(value) => {
            put_bytes(&mut out, field::ATTRIBUTE_STRING, value.as_bytes());
            put_varint_field(&mut out, field::ATTRIBUTE_TYPE, field::STRING);
        }
    }
    out
}

/// A `ValueInfoProto`: a tensor's name, element type, and fixed shape.
fn value_info(name: &str, dtype: DataType, shape: &[i64]) -> Vec<u8> {
    let mut dims = Vec::new();
    for dim in shape {
        let mut value = Vec::new();
        put_varint_field(&mut value, field::DIM_VALUE, *dim as u64);
        put_bytes(&mut dims, field::SHAPE_DIM, &value);
    }
    let mut tensor = Vec::new();
    put_varint_field(&mut tensor, field::TENSOR_ELEMENT, dtype.code());
    put_bytes(&mut tensor, field::TENSOR_SHAPE, &dims);
    let mut kind = Vec::new();
    put_bytes(&mut kind, field::TYPE_TENSOR, &tensor);
    let mut info = Vec::new();
    put_bytes(&mut info, field::VALUE_NAME, name.as_bytes());
    put_bytes(&mut info, field::VALUE_TYPE, &kind);
    info
}
