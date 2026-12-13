//! Sichert den Speicherschutz und den Streaming-Pfad der Forward-Pass-Engine
//! ab: Der Lauf muss bei zu kleinem Budget und bei nicht unterstützten
//! Tensortypen abbrechen, **bevor** der erste Tensor gelesen wird, und
//! Gewichtsmatrizen müssen zeilenweise entpackt werden, ohne dass sich das
//! Ergebnis von einer vollständigen Dequantisierung unterscheidet.
//!
//! Die Tests bauen winzige GGUF-Dateien selbst (Llama-artige 1-Layer-
//! Architektur, F32-Gewichte bzw. ein Q4_0-Tensor) und legen sie im
//! Temp-Verzeichnis ab.

use gguf_core::{dequant, GgmlType, GgufFile};
use inference::estimate_memory;
use inference::run_forward;
use inference::tokenize::TokenizedPiece;
use inference::weights::Weights;
use std::path::{Path, PathBuf};

const ALIGN: u64 = 32;
const DTYPE_F32: u32 = 0;
const DTYPE_Q4_0: u32 = 2;
const DTYPE_Q5_0: u32 = 6;
const DTYPE_Q5_1: u32 = 7;
const EMBED: u64 = 8;
const N_VOCAB: u64 = 4;
const N_HEAD: u64 = 2;
const N_HEAD_KV: u64 = 1;
const HEAD_DIM: u64 = 4;
const N_FF: u64 = 16;

/// Räumt die Testdatei beim Verlassen des Scopes wieder weg.
struct TempGguf(PathBuf);

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct TensorSpec {
    name: &'static str,
    dims: Vec<u64>,
    dtype_id: u32,
    data: Vec<u8>,
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn entry_u32(key: &str, v: u32) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
    b
}

fn entry_str(key: &str, v: &str) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut b, v);
    b
}

fn entry_str_array(key: &str, vals: &[&str]) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_str(&mut b, v);
    }
    b
}

fn llama_metadata() -> Vec<Vec<u8>> {
    vec![
        entry_str("general.architecture", "llama"),
        entry_u32("llama.block_count", 1),
        entry_u32("llama.embedding_length", EMBED as u32),
        entry_u32("llama.attention.head_count", N_HEAD as u32),
        entry_u32("llama.attention.head_count_kv", N_HEAD_KV as u32),
        entry_u32("llama.feed_forward_length", N_FF as u32),
        entry_str_array("tokenizer.ggml.tokens", &["a", "b", "c", "d"]),
    ]
}

fn f32_spec(name: &'static str, dims: Vec<u64>) -> TensorSpec {
    let n: usize = dims.iter().product::<u64>() as usize;
    let vals: Vec<f32> = (0..n).map(|i| ((i * 7) % 13) as f32 * 0.05 - 0.3).collect();
    let data = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    TensorSpec { name, dims, dtype_id: DTYPE_F32, data }
}

/// Schreibt Header, Metadaten, Tensortabelle (ausgerichtete Offsets) und
/// Datenblock in eine Datei und liefert den Pfad.
fn write_gguf(label: &str, entries: Vec<Vec<u8>>, tensors: Vec<TensorSpec>) -> TempGguf {
    let mut buf = Vec::new();
    buf.extend_from_slice(&gguf_core::GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for e in &entries {
        buf.extend_from_slice(e);
    }

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut data_len = 0u64;
    for t in &tensors {
        data_len = data_len.div_ceil(ALIGN) * ALIGN;
        offsets.push(data_len);
        data_len += t.data.len() as u64;
    }
    for (t, off) in tensors.iter().zip(offsets.iter()) {
        push_str(&mut buf, t.name);
        buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&t.dtype_id.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }

    let data_start = (buf.len() as u64).div_ceil(ALIGN) * ALIGN;
    buf.resize(data_start as usize, 0);
    for (t, off) in tensors.iter().zip(offsets.iter()) {
        let start = data_start as usize + *off as usize;
        if buf.len() < start {
            buf.resize(start, 0);
        }
        buf.extend_from_slice(&t.data);
    }

    let path = std::env::temp_dir().join(format!(
        "gguf-studio-inference-{}-{label}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, &buf).expect("GGUF-Testdatei schreiben");
    TempGguf(path)
}

fn open(path: &Path) -> GgufFile {
    GgufFile::open(path).expect("GGUF-Testdatei parsen")
}

/// Alle Tensoren, die ein vollständiger Forward-Pass liest (Embedding,
/// Attention, FFN, Output-Projektion) — in F32.
fn tiny_tensors() -> Vec<TensorSpec> {
    let q_out = N_HEAD * HEAD_DIM;
    let kv_out = N_HEAD_KV * HEAD_DIM;
    vec![
        f32_spec("token_embd.weight", vec![EMBED, N_VOCAB]),
        f32_spec("blk.0.attn_norm.weight", vec![EMBED]),
        f32_spec("blk.0.attn_q.weight", vec![EMBED, q_out]),
        f32_spec("blk.0.attn_k.weight", vec![EMBED, kv_out]),
        f32_spec("blk.0.attn_v.weight", vec![EMBED, kv_out]),
        f32_spec("blk.0.attn_output.weight", vec![q_out, EMBED]),
        f32_spec("blk.0.ffn_norm.weight", vec![EMBED]),
        f32_spec("blk.0.ffn_gate.weight", vec![EMBED, N_FF]),
        f32_spec("blk.0.ffn_up.weight", vec![EMBED, N_FF]),
        f32_spec("blk.0.ffn_down.weight", vec![N_FF, EMBED]),
        f32_spec("output_norm.weight", vec![EMBED]),
        f32_spec("output.weight", vec![EMBED, N_VOCAB]),
    ]
}

/// Ein-Layer-Modell mit F32-Gewichten für alle Tensoren.
fn tiny_model(label: &str) -> (TempGguf, GgufFile) {
    let guard = write_gguf(label, llama_metadata(), tiny_tensors());
    let file = open(&guard.0);
    (guard, file)
}

fn two_pieces() -> [TokenizedPiece; 2] {
    [
        TokenizedPiece { id: 0, text: "a".into() },
        TokenizedPiece { id: 2, text: "b".into() },
    ]
}

#[test]
fn aborts_before_any_read_when_budget_is_too_small() {
    let (_guard, file) = tiny_model("abort");
    let pieces = two_pieces();
    let estimate = estimate_memory(&file, pieces.len(), 1).expect("Schätzung");
    assert!(estimate.total_bytes > estimate.reserve_bytes);

    let mut reads = 0usize;
    let err = run_forward(&file, &pieces, 1, Some(estimate.total_bytes - 1), |_| reads += 1)
        .expect_err("Lauf muss bei zu kleinem Budget abbrechen");
    let msg = err.to_string();
    assert!(msg.contains("Zu wenig freier RAM"), "unerwartete Meldung: {msg}");
    assert_eq!(reads, 0, "vor dem Abbruch darf kein Tensor gelesen werden");
}

#[test]
fn budget_exactly_at_estimate_still_runs() {
    let (_guard, file) = tiny_model("boundary");
    let pieces = two_pieces();
    let estimate = estimate_memory(&file, pieces.len(), 1).expect("Schätzung");

    let result = run_forward(&file, &pieces, 1, Some(estimate.total_bytes), |_| {})
        .expect("Budget genau auf der Schätzung muss reichen");
    assert!(!result.steps.is_empty());
}

#[test]
fn forward_pass_reports_row_reads() {
    let (_guard, file) = tiny_model("forward");
    let pieces = two_pieces();
    let estimate = estimate_memory(&file, pieces.len(), 1).expect("Schätzung");

    let mut events = Vec::new();
    let result = run_forward(&file, &pieces, 1, Some(estimate.total_bytes), |e| events.push(e))
        .expect("Forward-Pass");

    // Jedes Token liest genau eine Embedding-Zeile (n_embd * 4 Bytes).
    let emb_reads: Vec<_> = events
        .iter()
        .filter(|e| e.tensor_name == "token_embd.weight")
        .collect();
    assert_eq!(emb_reads.len(), pieces.len(), "eine Zeile pro Position");
    let row_bytes = EMBED * 4;
    for e in &emb_reads {
        assert_eq!(e.byte_len, row_bytes, "nur die Zeile, nicht die Matrix");
        assert!(e.file_offset >= file.data_offset);
    }

    // Alle Gewichte des Layers und die Output-Projektion werden gelesen.
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_down.weight",
        "output.weight",
    ] {
        assert!(
            events.iter().any(|e| e.tensor_name == name),
            "kein Lesezugriff auf {name} gemeldet"
        );
    }

    // Attention-Gewichte der letzten Position summieren sich zu 1.
    assert_eq!(result.attention.len(), N_HEAD as usize);
    for trace in &result.attention {
        assert_eq!(trace.weights.len(), pieces.len());
        let sum: f32 = trace.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "Softmax-Summe {sum}");
    }

    // Top-Token-Vorhersage über das ganze Vokabular, absteigend sortiert.
    assert_eq!(result.top_next_tokens.len(), N_VOCAB as usize);
    for pair in result.top_next_tokens.windows(2) {
        assert!(pair[0].1 >= pair[1].1);
    }
    for (_, logit, prob) in &result.top_next_tokens {
        assert!(logit.is_finite());
        assert!(*prob > 0.0);
    }
}

/// Liefert die Meldungszeile, die `needle` nennt.
fn message_line<'a>(msg: &'a str, needle: &str) -> &'a str {
    msg.lines()
        .find(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("keine Zeile zu {needle} in: {msg}"))
}

#[test]
fn unsupported_type_stops_the_run_before_the_first_read() {
    // Q5_0 hat 22 Bytes pro 32-Werte-Block und keinen exakten Dekoder. Der
    // Forward-Pass muss ihn ablehnen, statt die Bytes falsch auszulegen und
    // Zahlen zu liefern.
    let mut tensors = tiny_tensors();
    let idx = tensors
        .iter()
        .position(|t| t.name == "blk.0.attn_q.weight")
        .expect("attn_q im Modell");
    tensors[idx].dtype_id = DTYPE_Q5_0;
    tensors[idx].data = vec![0u8; 2 * 22];

    let guard = write_gguf("q5_0", llama_metadata(), tensors);
    let file = open(&guard.0);
    let pieces = two_pieces();

    let mut events = Vec::new();
    let err = run_forward(&file, &pieces, 1, None, |e| events.push(e))
        .expect_err("Q5_0 im Forward-Pass muss abbrechen");
    let msg = err.to_string();

    // Der Abbruch kommt vor dem ersten Lesezugriff — es wurde nichts gerechnet.
    assert!(events.is_empty(), "vor der Typ-Prüfung darf nichts gelesen werden: {msg}");
    assert!(
        msg.contains("nicht gestartet"),
        "Meldung sagt nicht, dass der Lauf nicht startet: {msg}"
    );
    assert!(
        message_line(&msg, "blk.0.attn_q.weight").contains("Q5_0"),
        "Name und Typ fehlen in der Meldung: {msg}"
    );
}

#[test]
fn unsupported_type_message_lists_every_affected_tensor() {
    // Zwei verschiedene nicht unterstützte Typen: Q5_0 (2 Blöcke à 22 Bytes)
    // und Q5_1 (4 Blöcke à 24 Bytes). Beide müssen in einer Meldung stehen.
    let mut tensors = tiny_tensors();
    let q = tensors.iter().position(|t| t.name == "blk.0.attn_q.weight").expect("attn_q");
    tensors[q].dtype_id = DTYPE_Q5_0;
    tensors[q].data = vec![0u8; 2 * 22];
    let d = tensors.iter().position(|t| t.name == "blk.0.ffn_down.weight").expect("ffn_down");
    tensors[d].dtype_id = DTYPE_Q5_1;
    tensors[d].data = vec![0u8; 4 * 24];

    let guard = write_gguf("q5_typen", llama_metadata(), tensors);
    let file = open(&guard.0);

    let mut events = 0usize;
    let err = run_forward(&file, &two_pieces(), 1, None, |_| events += 1)
        .expect_err("nicht unterstützte Typen müssen den Lauf stoppen");
    let msg = err.to_string();

    assert_eq!(events, 0, "kein Lesezugriff vor der Meldung: {msg}");
    let listed: Vec<&str> = msg
        .lines()
        .filter(|l| l.trim_start().starts_with("- "))
        .collect();
    assert_eq!(listed.len(), 2, "beide Tensoren müssen gelistet sein: {msg}");
    assert!(message_line(&msg, "blk.0.attn_q.weight").contains("Q5_0"), "{msg}");
    assert!(message_line(&msg, "blk.0.ffn_down.weight").contains("Q5_1"), "{msg}");
}

#[test]
fn mat_vec_multi_matches_full_dequantization() {
    // Drei Q4_0-Zeilen à 32 Werte; d = 1.0, Muster in den vier Bit-Nibbles.
    let mut data = Vec::new();
    for row in 0..3u8 {
        data.extend_from_slice(&0x3C00u16.to_le_bytes());
        for i in 0..16u8 {
            let lo = (i ^ row) & 0x0F;
            let hi = ((i + 1) ^ row) & 0x0F;
            data.push(lo | (hi << 4));
        }
    }
    let tensor = TensorSpec {
        name: "w.weight",
        dims: vec![32, 3],
        dtype_id: DTYPE_Q4_0,
        data,
    };
    let guard = write_gguf("q4_0", llama_metadata(), vec![tensor]);
    let file = open(&guard.0);
    let w = Weights::new(&file);

    let x1: Vec<f32> = (0..32).map(|i| i as f32 * 0.03125 - 0.5).collect();
    let x2: Vec<f32> = (0..32).map(|i| ((i * 5) % 7) as f32 * 0.1).collect();
    let streamed = w
        .mat_vec_multi("w.weight", 32, 3, &[x1.clone(), x2.clone()])
        .expect("zeilenweises Entpacken");

    // Referenz: gesamten Tensor auf einmal entpacken und von Hand multiplizieren.
    let t = w.tensor("w.weight").expect("Tensor");
    let raw = file
        .tensor_bytes(t, 0, t.size_bytes as usize)
        .expect("Rohbytes");
    let full = dequant::dequantize_exact(GgmlType::Q4_0, raw, 3 * 32).expect("Dequantisierung");

    assert_eq!(streamed.len(), 2);
    for (k, x) in [&x1, &x2].iter().enumerate() {
        assert_eq!(streamed[k].len(), 3);
        for o in 0..3 {
            let expected: f32 = full[o * 32..(o + 1) * 32]
                .iter()
                .zip(x.iter())
                .map(|(a, b)| a * b)
                .sum();
            assert!(
                (streamed[k][o] - expected).abs() < 1e-5,
                "Zeile {o}, Vektor {k}: {} statt {expected}",
                streamed[k][o]
            );
        }
    }
    assert!(streamed[0].iter().any(|v| v.abs() > 1e-5), "Werte sind alle 0");

    // Zeilenlänge, die nicht auf die Blockgröße passt, muss scheitern.
    let err = w
        .mat_vec_multi("w.weight", 33, 3, &[vec![0.0f32; 33]])
        .expect_err("nicht blockausgerichtete Zeile muss scheitern");
    assert!(err.to_string().contains("Blockgröße"));
}
