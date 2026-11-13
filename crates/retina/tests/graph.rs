//! Graphs built in Rust: what a graph writes, read back field by field, and
//! small graphs run by ONNX Runtime on the GPU against the same arithmetic on
//! the CPU. The GPU tests return early without an NVIDIA GPU, as on CI.

use std::sync::Arc;

use half::f16;
use lens_cuda::{Device, DeviceMemory, Error as CudaError, read, write};
use retina::graph::{Attribute, DataType, Graph, MICROSOFT};
use retina::{Model, Placement};

fn device() -> Option<Device> {
    match Device::open(0) {
        Ok(device) => Some(device),
        Err(CudaError::Load { .. } | CudaError::NoDevice { .. }) => None,
        Err(error) => panic!("the driver loads, but the device fails: {error}"),
    }
}

/// A message's fields: number, and payload or varint value.
fn fields(mut bytes: &[u8]) -> Vec<(u32, Vec<u8>)> {
    fn varint(bytes: &mut &[u8]) -> u64 {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let byte = bytes[0];
            *bytes = &bytes[1..];
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                break;
            }
        }
        value
    }
    let mut out = Vec::new();
    while !bytes.is_empty() {
        let key = varint(&mut bytes);
        let (number, wire) = ((key >> 3) as u32, key & 7);
        let payload = match wire {
            0 => varint(&mut bytes).to_le_bytes().to_vec(),
            2 => {
                let length = varint(&mut bytes) as usize;
                let (payload, rest) = bytes.split_at(length);
                bytes = rest;
                payload.to_vec()
            }
            5 => {
                let (payload, rest) = bytes.split_at(4);
                bytes = rest;
                payload.to_vec()
            }
            _ => panic!("wire type {wire}"),
        };
        out.push((number, payload));
    }
    out
}

fn count(fields: &[(u32, Vec<u8>)], number: u32) -> usize {
    fields.iter().filter(|(n, _)| *n == number).count()
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn a_graph_writes_its_parts_as_an_onnx_model() {
    let mut graph = Graph::new("parts");
    let x = graph.input("x", DataType::Float, &[2, 3]);
    let w = graph.initializer("w", DataType::Float, &[3, 4], &f32s(&[0.5; 12]));
    let y = graph.op("MatMul", &[&x, &w], &[]);
    let attention = graph.op_in(
        MICROSOFT,
        "MultiHeadAttention",
        &[Some(&y), Some(&y), Some(&y), None],
        &[("num_heads", Attribute::Int(2))],
        1,
    );
    graph.output(&attention[0], "y", DataType::Float, &[2, 4]);
    let model = fields(&graph.to_model());
    assert_eq!(model[0], (1, 9_u64.to_le_bytes().to_vec()), "IR version 9");
    let opsets: Vec<Vec<(u32, Vec<u8>)>> = model
        .iter()
        .filter(|(n, _)| *n == 8)
        .map(|(_, opset)| fields(opset))
        .collect();
    assert_eq!(opsets.len(), 2, "ONNX's opset and com.microsoft's");
    assert!(opsets[1].contains(&(1, MICROSOFT.as_bytes().to_vec())));
    let graph = fields(&model.iter().find(|(n, _)| *n == 7).expect("a graph").1);
    // MatMul, MultiHeadAttention, and the output's Identity.
    assert_eq!(count(&graph, 1), 3, "nodes");
    assert_eq!(count(&graph, 5), 1, "initializers");
    assert_eq!(
        (count(&graph, 11), count(&graph, 12)),
        (1, 1),
        "an input, an output"
    );
    let attention = graph
        .iter()
        .filter(|(n, _)| *n == 1)
        .map(|(_, node)| fields(node))
        .find(|node| node.contains(&(4, b"MultiHeadAttention".to_vec())))
        .expect("the attention");
    let inputs: Vec<&Vec<u8>> = attention
        .iter()
        .filter(|(n, _)| *n == 1)
        .map(|(_, input)| input)
        .collect();
    assert_eq!(inputs.len(), 4);
    assert!(inputs[3].is_empty(), "an optional input left out");
    assert!(attention.contains(&(7, MICROSOFT.as_bytes().to_vec())));
}

#[test]
fn a_matrix_product_with_a_bias_runs_as_on_the_cpu() {
    let Some(device) = device() else { return };
    let (rows, inner, columns) = (5, 7, 3);
    let weights: Vec<f32> = (0..inner * columns)
        .map(|i| (i as f32 * 0.37).sin())
        .collect();
    let bias: Vec<f32> = (0..columns).map(|i| i as f32 - 1.0).collect();
    let mut graph = Graph::new("affine");
    let x = graph.input("x", DataType::Float, &[rows as i64, inner as i64]);
    let w = graph.initializer(
        "w",
        DataType::Float,
        &[inner as i64, columns as i64],
        &f32s(&weights),
    );
    let b = graph.constant_f32(&[columns as i64], &bias);
    let product = graph.op("MatMul", &[&x, &w], &[]);
    let sum = graph.op("Add", &[&product, &b], &[]);
    graph.output(&sum, "y", DataType::Float, &[rows as i64, columns as i64]);
    let mut model = Model::build(&device, "affine", &graph, &[]).expect("built");

    let input: Vec<f32> = (0..rows * inner).map(|i| (i as f32 * 0.11).cos()).collect();
    write(&device, &model.inputs()[0], &input).expect("written");
    model.run().expect("run");
    let mut output = vec![0.0_f32; rows * columns];
    read(&device, &model.outputs()[0], &mut output).expect("read");
    for row in 0..rows {
        for column in 0..columns {
            let want: f32 = (0..inner)
                .map(|k| input[row * inner + k] * weights[k * columns + column])
                .sum::<f32>()
                + bias[column];
            let got = output[row * columns + column];
            // TF32's tensor cores keep 10 bits of mantissa.
            assert!(
                (got - want).abs() < 2e-2,
                "{row},{column}: {got} for {want}"
            );
        }
    }
}

#[test]
fn half_precision_weights_run_through_casts() {
    let Some(device) = device() else { return };
    let (rows, inner, columns) = (4, 16, 8);
    let weights: Vec<f32> = (0..inner * columns)
        .map(|i| (i as f32 * 0.21).cos() * 0.5)
        .collect();
    let halves: Vec<u8> = weights
        .iter()
        .flat_map(|value| f16::from_f32(*value).to_le_bytes())
        .collect();
    let mut graph = Graph::new("half");
    let x = graph.input("x", DataType::Float, &[rows as i64, inner as i64]);
    let w = graph.initializer(
        "w",
        DataType::Float16,
        &[inner as i64, columns as i64],
        &halves,
    );
    let x16 = graph.op("Cast", &[&x], &[("to", Attribute::Int(10))]);
    let product = graph.op("MatMul", &[&x16, &w], &[]);
    let y = graph.op("Cast", &[&product], &[("to", Attribute::Int(1))]);
    graph.output(&y, "y", DataType::Float, &[rows as i64, columns as i64]);
    let mut model = Model::build(&device, "half", &graph, &[]).expect("built");

    let input: Vec<f32> = (0..rows * inner).map(|i| (i as f32 * 0.07).sin()).collect();
    write(&device, &model.inputs()[0], &input).expect("written");
    model.run().expect("run");
    let mut output = vec![0.0_f32; rows * columns];
    read(&device, &model.outputs()[0], &mut output).expect("read");
    for (index, got) in output.iter().enumerate() {
        let (row, column) = (index / columns, index % columns);
        let want: f32 = (0..inner)
            .map(|k| input[row * inner + k] * weights[k * columns + column])
            .sum();
        assert!(
            (got - want).abs() < 1e-2,
            "{row},{column}: {got} for {want}"
        );
    }
}

#[test]
fn layer_normalization_runs_as_on_the_cpu() {
    let Some(device) = device() else { return };
    let (rows, width) = (3, 64);
    let mut graph = Graph::new("norm");
    let x = graph.input("x", DataType::Float, &[rows as i64, width as i64]);
    let scale = graph.constant_f32(&[width as i64], &vec![1.0; width]);
    let bias = graph.constant_f32(&[width as i64], &vec![0.0; width]);
    let y = graph.op(
        "LayerNormalization",
        &[&x, &scale, &bias],
        &[
            ("axis", Attribute::Int(-1)),
            ("epsilon", Attribute::Float(1e-6)),
        ],
    );
    graph.output(&y, "y", DataType::Float, &[rows as i64, width as i64]);
    let mut model = Model::build(&device, "norm", &graph, &[]).expect("built");

    let input: Vec<f32> = (0..rows * width)
        .map(|i| (i as f32 * 0.3).sin() * 4.0 + 1.0)
        .collect();
    write(&device, &model.inputs()[0], &input).expect("written");
    model.run().expect("run");
    let mut output = vec![0.0_f32; rows * width];
    read(&device, &model.outputs()[0], &mut output).expect("read");
    for row in input.chunks(width).zip(output.chunks(width)) {
        let (values, got) = row;
        let mean = values.iter().sum::<f32>() / width as f32;
        let variance =
            values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / width as f32;
        for (value, got) in values.iter().zip(got) {
            let want = (value - mean) / (variance + 1e-6).sqrt();
            assert!((got - want).abs() < 1e-4, "{got} for {want}");
        }
    }
}

#[test]
fn fused_attention_runs_in_half_precision_as_on_the_cpu() {
    let Some(device) = device() else { return };
    let (tokens, heads, head) = (96, 2, 64);
    let hidden = heads * head;
    let shape = [1, tokens as i64, hidden as i64];
    let mut graph = Graph::new("attention");
    let [q, k, v] = ["q", "k", "v"].map(|name| {
        let value = graph.input(name, DataType::Float, &shape);
        graph.op("Cast", &[&value], &[("to", Attribute::Int(10))])
    });
    let out = graph.op_in(
        MICROSOFT,
        "MultiHeadAttention",
        &[Some(&q), Some(&k), Some(&v)],
        &[("num_heads", Attribute::Int(heads as i64))],
        1,
    );
    let y = graph.op("Cast", &[&out[0]], &[("to", Attribute::Int(1))]);
    graph.output(&y, "y", DataType::Float, &shape);
    let mut model = Model::build(&device, "attention", &graph, &[]).expect("built");

    let values = |seed: f32| -> Vec<f32> {
        (0..tokens * hidden)
            .map(|i| ((i as f32 + seed) * 0.013).sin())
            .collect()
    };
    let (qs, ks, vs) = (values(1.0), values(2.0), values(3.0));
    for (name, data) in [("q", &qs), ("k", &ks), ("v", &vs)] {
        write(&device, model.input(name).expect("input"), data).expect("written");
    }
    model.run().expect("run");
    let mut output = vec![0.0_f32; tokens * hidden];
    read(&device, &model.outputs()[0], &mut output).expect("read");
    let scale = 1.0 / (head as f32).sqrt();
    let mut furthest = 0.0_f32;
    for h in 0..heads {
        for i in 0..tokens {
            let at = |x: &[f32], t: usize, d: usize| x[t * hidden + h * head + d];
            let logits: Vec<f32> = (0..tokens)
                .map(|j| {
                    (0..head)
                        .map(|d| at(&qs, i, d) * at(&ks, j, d))
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let top = logits.iter().copied().fold(f32::MIN, f32::max);
            let weights: Vec<f32> = logits.iter().map(|l| (l - top).exp()).collect();
            let total: f32 = weights.iter().sum();
            for d in 0..head {
                let want =
                    (0..tokens).map(|j| weights[j] * at(&vs, j, d)).sum::<f32>() / total;
                furthest = furthest.max((output[i * hidden + h * head + d] - want).abs());
            }
        }
    }
    assert!(furthest < 5e-3, "{furthest} from the CPU's attention");
}

#[test]
fn placed_tensors_are_shared_by_models_and_carried_across_runs() {
    let Some(device) = device() else { return };
    let n = 6_usize;
    let shape = [n as i64];
    let stride = Placement::ALIGNMENT;
    let memory = Arc::new(DeviceMemory::new(&device, 2 * stride).expect("allocated"));

    // The first model doubles its input into the shared state.
    let mut graph = Graph::new("first");
    let x = graph.input("x", DataType::Float, &shape);
    let two = graph.constant_f32(&[1], &[2.0]);
    let doubled = graph.op("Mul", &[&x, &two], &[]);
    graph.output(&doubled, "state", DataType::Float, &shape);
    let mut first = Model::build(
        &device,
        "first",
        &graph,
        &[("state", Placement::new(memory.clone(), stride))],
    )
    .expect("built");

    // The second adds its input to the state, in place, and reports it.
    let mut graph = Graph::new("next");
    let state = graph.input("state", DataType::Float, &shape);
    let x = graph.input("x", DataType::Float, &shape);
    let sum = graph.op("Add", &[&state, &x], &[]);
    graph.output(&sum, "state_out", DataType::Float, &shape);
    graph.output(&sum, "sum", DataType::Float, &shape);
    let placed = Placement::new(memory.clone(), stride);
    let mut next = Model::build(
        &device,
        "next",
        &graph,
        &[("state", placed.clone()), ("state_out", placed)],
    )
    .expect("built");

    let start: Vec<f32> = (0..n).map(|i| i as f32).collect();
    write(&device, first.input("x").expect("x"), &start).expect("written");
    first.run().expect("run");
    write(&device, next.input("x").expect("x"), &[1.0_f32; 6]).expect("written");
    for run in 1..=3 {
        next.run().expect("run");
        let mut sum = vec![0.0_f32; n];
        read(&device, next.output("sum").expect("sum"), &mut sum).expect("read");
        let expected: Vec<f32> = start.iter().map(|v| 2.0 * v + run as f32).collect();
        assert_eq!(sum, expected, "run {run}");
    }
    let mut state = vec![0.0_f32; n];
    read(&device, next.input("state").expect("state"), &mut state).expect("read");
    assert_eq!(state[n - 1], 2.0 * (n - 1) as f32 + 3.0);

    let mut graph = Graph::new("misplaced");
    let x = graph.input("x", DataType::Float, &shape);
    graph.output(&x, "y", DataType::Float, &shape);
    for placement in [
        ("y", Placement::new(memory.clone(), 1)),
        ("y", Placement::new(memory.clone(), 2 * stride)),
        ("z", Placement::new(memory.clone(), 0)),
    ] {
        assert!(Model::build(&device, "misplaced", &graph, &[placement]).is_err());
    }
}

#[test]
fn large_weights_go_beside_the_graph_and_load_from_memory() {
    let (rows, inner, columns) = (3, 256, 128);
    let weights: Vec<f32> = (0..inner * columns)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01)
        .collect();
    let mut graph = Graph::new("external");
    let x = graph.input("x", DataType::Float, &[rows as i64, inner as i64]);
    let w = graph.initializer(
        "w",
        DataType::Float,
        &[inner as i64, columns as i64],
        &f32s(&weights),
    );
    let small = graph.constant_f32(&[1], &[0.5]);
    let product = graph.op("MatMul", &[&x, &w], &[]);
    let y = graph.op("Mul", &[&product, &small], &[]);
    graph.output(&y, "y", DataType::Float, &[rows as i64, columns as i64]);
    assert_eq!(
        graph.weights().len(),
        inner * columns * 4,
        "the large weight, beside the graph; the small one, inside"
    );
    let model = graph.to_model();
    assert!(model.len() < 4096, "{} bytes", model.len());

    let Some(device) = device() else { return };
    let mut model = Model::build(&device, "external", &graph, &[]).expect("built");
    let input: Vec<f32> = (0..rows * inner).map(|i| (i as f32 * 0.05).sin()).collect();
    write(&device, &model.inputs()[0], &input).expect("written");
    model.run().expect("run");
    let mut output = vec![0.0_f32; rows * columns];
    read(&device, &model.outputs()[0], &mut output).expect("read");
    for row in 0..rows {
        for column in 0..columns {
            let expected: f32 = (0..inner)
                .map(|k| input[row * inner + k] * weights[k * columns + column])
                .sum::<f32>()
                * 0.5;
            let got = output[row * columns + column];
            assert!(
                (got - expected).abs() < 2e-2 * (1.0 + expected.abs()),
                "{row},{column}: {got} against {expected}"
            );
        }
    }
}
