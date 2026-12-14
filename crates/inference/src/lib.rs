//! Mini-Forward-Pass-Engine für den Lern-Explorer: rechnet Embedding sowie
//! die ersten `n_layers_to_run` Transformer-Layer *tatsächlich* mit den
//! dequantisierten Gewichten der geladenen GGUF-Datei durch — keine
//! Simulation, sondern echte Matrixmultiplikationen, RMSNorm, RoPE, Softmax-
//! Attention (mit GQA) und SwiGLU-FFN, wie in llama.cpp.
//!
//! Bewusste Grenzen: nur 1–4 Layer, nur ein kurzer Prompt (Größenordnung
//! zwei- bis dreistellig an Tokens) — vollständige Modelle mit 30+ Layern
//! und großem Vokabular würden auf der CPU pro Prompt Sekunden bis Minuten
//! brauchen und sind nicht Ziel dieses Lern-Tools.
//!
//! Angenommenes Tensorlayout: Llama-artige Architekturen (llama.cpp-
//! Namenskonvention `blk.{i}.attn_q.weight` etc.), 2D-Gewichte als
//! `[n_out, n_in]` row-major im GGUF-Datenblock. Modelle mit abweichender
//! Namensgebung (z. B. manche Encoder-Decoder- oder MoE-Architekturen)
//! werden nicht erkannt und liefern einen Fehler statt falscher Zahlen.
//!
//! Jeder tatsächliche Datei-Lesezugriff (jeder dequantisierte Tensor, jede
//! Embedding-Zeile) wird zusätzlich über `on_event` als [`ReadEvent`]
//! gemeldet — unabhängig vom Eingabetext, das ist eine 1:1-Aufzeichnung der
//! echten Hex-Zugriffe, die der aufrufende Code live anzeigen oder als Log
//! exportieren kann.

pub mod arch;
pub mod ops;
pub mod tokenize;
pub mod weights;

use anyhow::{anyhow, bail, Result};
use arch::ArchConfig;
use gguf_core::{dequant, GgufFile};
use tokenize::TokenizedPiece;
use weights::{LayerNames, Weights};

/// Verweist auf den exakten Datei-Ausschnitt (absoluter Offset ab
/// Dateianfang, Länge in Bytes), aus dem die in diesem Schritt verwendeten
/// Gewichte gelesen wurden — Grundlage für den "Im Hex-Viewer zeigen"-Link.
#[derive(Debug, Clone, serde::Serialize)]
pub struct HexRef {
    pub tensor_name: String,
    pub file_offset: u64,
    pub byte_len: u64,
}

/// Ein einzelner, tatsächlich stattgefundener Datei-Lesezugriff während des
/// Forward-Pass — die Rohdaten für das Live-Log/die Zusammenfassung.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ReadEvent {
    pub step_label: String,
    pub tensor_name: String,
    pub file_offset: u64,
    pub byte_len: u64,
    pub reason: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct StepTrace {
    pub label: String,
    pub explanation: String,
    /// Kurzer Zahlen-Ausschnitt zur Anzeige (erste paar Werte des Ergebnisvektors).
    pub sample: Vec<f32>,
    pub shape: String,
    /// Datei-Ausschnitte der in diesem Schritt gelesenen Gewichtstensoren.
    pub hex_refs: Vec<HexRef>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct AttentionTrace {
    pub layer: u64,
    pub head: u64,
    /// Softmax-Attention-Gewichte für die zuletzt verarbeitete Position,
    /// über alle vorherigen Positionen (inkl. sich selbst).
    pub weights: Vec<f32>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ForwardResult {
    pub steps: Vec<StepTrace>,
    pub attention: Vec<AttentionTrace>,
    /// Top-Kandidaten für das nächste Token (Token-ID, Logit, Wahrscheinlichkeit).
    pub top_next_tokens: Vec<(u32, f32, f32)>,
}

fn sample(v: &[f32]) -> Vec<f32> {
    v.iter().take(8).copied().collect()
}

/// Lädt einen Tensor vollständig, meldet den Lesezugriff über `on_event` und
/// liefert die dequantisierten Werte.
fn load_and_trace<F: FnMut(ReadEvent)>(
    w: &Weights,
    name: &str,
    step_label: &str,
    reason: &str,
    on_event: &mut F,
) -> Result<Vec<f32>> {
    let v = w.load(name)?;
    if let Ok((file_offset, byte_len)) = w.file_range(name) {
        on_event(ReadEvent {
            step_label: step_label.to_string(),
            tensor_name: name.to_string(),
            file_offset,
            byte_len,
            reason: reason.to_string(),
        });
    }
    Ok(v)
}

fn trace_tensor<F: FnMut(ReadEvent)>(
    w: &Weights,
    name: &str,
    step_label: &str,
    reason: &str,
    on_event: &mut F,
) -> Result<()> {
    if let Ok((file_offset, byte_len)) = w.file_range(name) {
        on_event(ReadEvent {
            step_label: step_label.to_string(),
            tensor_name: name.to_string(),
            file_offset,
            byte_len,
            reason: reason.to_string(),
        });
    }
    Ok(())
}

/// Vorab-Schätzung des Spitzen-RAM-Bedarfs eines Forward-Pass-Laufs.
/// Die Layer-Puffer werden nacheinander wiederverwendet, deshalb hängt der
/// Bedarf von Tokenzahl und Architektur ab, nicht von der Layer-Zahl.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct MemoryEstimate {
    pub tokens: usize,
    pub layers: u64,
    /// Aktivierungen: Hidden States, Q/K/V, normierte Vektoren, Attention-
    /// Scores, FFN-Zwischenwerte und Zeilenpuffer.
    pub activations_bytes: u64,
    /// Logits, Softmax-Kopie und Sortier-Index für die Top-Token.
    pub logits_bytes: u64,
    /// Reserve für Tokenizer, Allocator-Overhead und die Anwendung selbst.
    pub reserve_bytes: u64,
    /// Geprüfter Gesamtbedarf inklusive Reserve.
    pub total_bytes: u64,
}

const MEMORY_RESERVE_BYTES: u64 = 256 * 1024 * 1024;
const ALLOC_OVERHEAD: f64 = 1.30;

/// Schätzt den RAM-Bedarf für `n_tokens` Tokens und `n_layers` Layer.
pub fn estimate_memory(file: &GgufFile, n_tokens: usize, n_layers: u64) -> Result<MemoryEstimate> {
    let cfg = ArchConfig::from_gguf(file)?;
    Ok(estimate_for(&cfg, n_tokens, n_layers))
}

fn estimate_for(cfg: &ArchConfig, n_tokens: usize, n_layers: u64) -> MemoryEstimate {
    let layers = n_layers.min(cfg.n_layer.max(1)).max(1);
    let t = n_tokens.max(1) as u64;
    let e = cfg.n_embd.max(1);
    let nh = cfg.n_head.max(1);
    let nkv = cfg.n_head_kv.clamp(1, nh);
    let hd = cfg.head_dim.max(1);
    let kv = nkv.saturating_mul(hd);
    let nff = cfg.n_ff.max(1);
    let nv = cfg.n_vocab.max(1);
    let b = 4u64;

    let hidden = t.saturating_mul(e).saturating_mul(b);
    let qkv = t
        .saturating_mul(nh.saturating_mul(hd).saturating_add(kv.saturating_mul(2)))
        .saturating_mul(b);
    // normed_all + normed2_all (nacheinander, hier gemeinsam gerechnet)
    let normed = t.saturating_mul(e).saturating_mul(b).saturating_mul(2);
    // gates + ups + activated für alle Positionen
    let ffn = t.saturating_mul(nff).saturating_mul(b).saturating_mul(3);
    let scores = t.saturating_mul(t).saturating_mul(b);
    // Zeilenpuffer, ein Attention-Ausgabevektor, ffn_out, normed_final
    let scratch = nff
        .max(e)
        .saturating_mul(b)
        .saturating_mul(4)
        .saturating_add(e.saturating_mul(b).saturating_mul(3));
    let activations = hidden
        .saturating_mul(3)
        .saturating_add(qkv)
        .saturating_add(normed)
        .saturating_add(ffn)
        .saturating_add(scores)
        .saturating_add(scratch);
    let logits = nv
        .saturating_mul(b)
        .saturating_mul(3)
        .saturating_add(nv.saturating_mul(8));
    let reserve = MEMORY_RESERVE_BYTES;
    let total = (((activations as f64) * ALLOC_OVERHEAD) as u64)
        .saturating_add(logits)
        .saturating_add(reserve);

    MemoryEstimate {
        tokens: n_tokens,
        layers,
        activations_bytes: activations,
        logits_bytes: logits,
        reserve_bytes: reserve,
        total_bytes: total,
    }
}

fn fmt_mib(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / (1024.0 * 1024.0))
}

/// Alle Tensoren in Lese-Reihenfolge, die ein Lauf mit `n_layers` Layern
/// verwendet: Embedding, pro Layer die neun Gewichte, und die Ausgabe.
fn planned_tensor_names(w: &Weights, n_layers: u64, embd_name: &str) -> Vec<String> {
    let mut names: Vec<String> = vec![embd_name.to_string()];
    for layer in 0..n_layers {
        let ln = LayerNames::for_layer(layer);
        for name in [
            ln.attn_norm,
            ln.attn_q,
            ln.attn_k,
            ln.attn_v,
            ln.attn_output,
            ln.ffn_norm,
            ln.ffn_gate,
            ln.ffn_up,
            ln.ffn_down,
        ] {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    // Die Ausgabe wird nur gelesen, wenn beide Tensoren vorhanden sind.
    if w.has("output_norm.weight") {
        let out_name = if w.has("output.weight") { "output.weight" } else { embd_name };
        for name in ["output_norm.weight", out_name] {
            if !names.iter().any(|n| n == name) {
                names.push(name.to_string());
            }
        }
    }
    names
}

/// Prüft **vor** dem ersten Lesezugriff die Datentypen aller Tensoren, die der
/// Lauf verwenden wird. Nicht unterstützte Typen werden gesammelt und mit
/// Name und Typ gemeldet, damit man das Problem vor dem Lauf sieht — statt
/// erst mitten im Lauf, wenn schon Zahlen berechnet wurden.
fn check_tensor_types(w: &Weights, n_layers: u64, embd_name: &str) -> Result<()> {
    let mut bad: Vec<String> = Vec::new();
    for name in planned_tensor_names(w, n_layers, embd_name) {
        // Fehlende Tensoren meldet der Lauf an der Stelle, an der er sie
        // braucht; hier geht es nur um die Typen der vorhandenen Tensoren.
        if let Ok(t) = w.tensor(&name) {
            if !dequant::has_exact_decoder(t.dtype) {
                bad.push(format!("  - {name}: {:?}", t.dtype));
            }
        }
    }
    if bad.is_empty() {
        return Ok(());
    }
    let what = if bad.len() == 1 {
        "1 Tensor hat".to_string()
    } else {
        format!("{} Tensoren haben", bad.len())
    };
    bail!(
        "Forward-Pass nicht gestartet: {what} einen Typ ohne exakten Dekoder — der Lauf \
         würde sonst falsche Zahlen liefern:\n{}\nUnterstützt sind: {}.",
        bad.join("\n"),
        weights::SUPPORTED_TYPES
    )
}

/// Führt Embedding + die ersten `n_layers` Transformer-Layer für die
/// gegebene, bereits tokenisierte Eingabe aus. Liefert den Hidden-State der
/// letzten Position nach jedem Layer als Trace sowie (falls `n_layers` alle
/// Layer abdeckt) die finalen Logits über das Vokabular. `on_event` wird für
/// JEDEN tatsächlichen Tensor-Lesezugriff aufgerufen (alle Layer, nicht nur
/// Layer 0) — Grundlage für ein vollständiges Live-Log.
///
/// `max_bytes` ist das RAM-Budget (z. B. aktuell freier Systemspeicher). Liegt
/// die Schätzung darüber, bricht der Lauf ab, **bevor** große Puffer
/// allokiert werden.
pub fn run_forward<F: FnMut(ReadEvent)>(
    file: &GgufFile,
    pieces: &[TokenizedPiece],
    n_layers: u64,
    max_bytes: Option<u64>,
    mut on_event: F,
) -> Result<ForwardResult> {
    if pieces.is_empty() {
        return Err(anyhow!("Keine Tokens übergeben"));
    }
    let token_ids: Vec<u32> = pieces.iter().map(|p| p.id).collect();
    let cfg = ArchConfig::from_gguf(file)?;
    let w = Weights::new(file);
    let n_layers = n_layers.min(cfg.n_layer.max(1)).max(1);

    let embd_name = if w.has("token_embd.weight") { "token_embd.weight" } else { "tok_embeddings.weight" };
    if !w.has(embd_name) {
        return Err(anyhow!("Kein Token-Embedding-Tensor gefunden (token_embd.weight)"));
    }
    check_tensor_types(&w, n_layers, embd_name)?;

    let estimate = estimate_for(&cfg, pieces.len(), n_layers);
    if let Some(limit) = max_bytes {
        if estimate.total_bytes > limit {
            return Err(anyhow!(
                "Zu wenig freier RAM: Der Lauf braucht geschätzt {} (inkl. {} Reserve), \
                 verfügbar sind {}. Schließe andere Programme oder senke die Layer-Zahl.",
                fmt_mib(estimate.total_bytes),
                fmt_mib(estimate.reserve_bytes),
                fmt_mib(limit)
            ));
        }
    }

    let mut steps = Vec::new();
    let mut attention = Vec::new();

    // Schritt 0: Erklärung der Tokenisierung selbst — bevor überhaupt
    // gerechnet wird, muss der Text erst in die Bausteine zerlegt werden,
    // die das Modell versteht.
    let piece_list: String = pieces.iter()
        .map(|p| format!("'{}'→{}", p.text.replace('\u{2581}', "␣"), p.id))
        .collect::<Vec<_>>()
        .join("  ");
    steps.push(StepTrace {
        label: format!("Tokenisierung ({} Tokens)", pieces.len()),
        explanation: format!(
            "Bevor irgendetwas gerechnet wird, muss der eingegebene Text in Tokens zerlegt werden — \
             Wort- oder Wortteil-Bausteine, die im Vokabular der Datei vorkommen (␣ markiert einen \
             Wortanfang, SentencePiece-Konvention). Jedes Token bekommt seine feste Nummer (ID) aus \
             dem Vokabular zugewiesen: {piece_list}. Diese Zahlen sind der EINZIGE Input, den das \
             Modell versteht — es sieht nie den Text selbst, nur diese IDs. Deshalb entscheidet schon \
             diese Zerlegung mit, wie 'vertraut' dem Modell eine Formulierung vorkommt: sehr häufige \
             Wörter sind oft ein einzelnes Token, seltene Wörter werden in mehrere Teil-Tokens zerlegt."
        ),
        sample: pieces.iter().map(|p| p.id as f32).collect(),
        shape: format!("[{} Tokens]", pieces.len()),
        hex_refs: Vec::new(),
    });

    // Embedding-Lookup für jede Position (echte Zeilen aus der Embedding-Matrix).
    let mut hidden_states: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len());
    for (pos, &tok) in token_ids.iter().enumerate() {
        let emb = w.embedding_row(embd_name, tok as u64, cfg.n_embd)?;
        let (row_offset, row_len) = w.file_range_for_row(embd_name, tok as u64, cfg.n_embd)?;
        on_event(ReadEvent {
            step_label: format!("Embedding-Lookup Position {pos}"),
            tensor_name: embd_name.to_string(),
            file_offset: row_offset,
            byte_len: row_len,
            reason: format!("Zeile für Token-ID {tok}"),
        });
        if pos == token_ids.len() - 1 {
            steps.push(StepTrace {
                label: format!("Embedding-Lookup (Token-ID {tok})"),
                explanation: format!(
                    "Jede Token-ID indiziert eine Zeile in der Embedding-Matrix ({} × {}). Das ist \
                     wörtlich zu nehmen: Token-ID {tok} ist einfach eine Zeilennummer, und die Zeile \
                     an genau dieser Nummer wird aus der Datei gelesen (siehe Hex-Link unten — das \
                     sind die rohen Bytes dieser einen Zeile). Das Ergebnis ist ein Vektor mit {} \
                     Dimensionen — die 'Bedeutung' des Tokens als Zahlen, bevor der Kontext (andere \
                     Tokens) berücksichtigt wird. Diese Zahlen selbst kommen aus dem Training: sie \
                     wurden so lange angepasst, bis Tokens, die in ähnlichen Zusammenhängen auftraten, \
                     ähnliche Vektoren bekamen.",
                    cfg.n_vocab, cfg.n_embd, cfg.n_embd
                ),
                sample: sample(&emb),
                shape: format!("[{}]", cfg.n_embd),
                hex_refs: vec![HexRef { tensor_name: embd_name.to_string(), file_offset: row_offset, byte_len: row_len }],
            });
        }
        hidden_states.push(emb);
    }

    let head_dim = cfg.head_dim as usize;
    let n_head = cfg.n_head as usize;
    let n_head_kv = cfg.n_head_kv as usize;
    let group = n_head / n_head_kv.max(1);

    for layer in 0..n_layers {
        let ln = LayerNames::for_layer(layer);
        let n_embd = cfg.n_embd as usize;
        let kv_dim = n_head_kv * head_dim;
        let attn_norm_w = load_and_trace(&w, &ln.attn_norm, &format!("Layer {layer}: RMSNorm-Gewicht"), "Skalierungsvektor vor der Attention", &mut on_event)?;

        // 1) Pre-Attention RMSNorm + Q/K/V-Projektion + RoPE für alle Positionen.
        // Die Matrizen werden zeilenweise entpackt und einmal für alle
        // Positionen verrechnet — nie vollständig als f32 im RAM.
        let normed_all: Vec<Vec<f32>> = hidden_states
            .iter()
            .map(|h| ops::rms_norm(h, &attn_norm_w, cfg.rms_eps))
            .collect();
        let normed_last = normed_all.last().cloned().unwrap_or_default();
        let mut qs = w.mat_vec_multi(&ln.attn_q, n_embd, n_head * head_dim, &normed_all)?;
        let mut ks = w.mat_vec_multi(&ln.attn_k, n_embd, kv_dim, &normed_all)?;
        let vs = w.mat_vec_multi(&ln.attn_v, n_embd, kv_dim, &normed_all)?;
        trace_tensor(&w, &ln.attn_q, &format!("Layer {layer}: Query-Projektion"), "Gewichtsmatrix für die Query-Vektoren", &mut on_event)?;
        trace_tensor(&w, &ln.attn_k, &format!("Layer {layer}: Key-Projektion"), "Gewichtsmatrix für die Key-Vektoren", &mut on_event)?;
        trace_tensor(&w, &ln.attn_v, &format!("Layer {layer}: Value-Projektion"), "Gewichtsmatrix für die Value-Vektoren", &mut on_event)?;
        for (pos, q) in qs.iter_mut().enumerate() {
            for hh in 0..n_head {
                ops::rope_inplace(&mut q[hh * head_dim..(hh + 1) * head_dim], pos, head_dim, cfg.rope_theta);
            }
        }
        for (pos, k) in ks.iter_mut().enumerate() {
            for hh in 0..n_head_kv {
                ops::rope_inplace(&mut k[hh * head_dim..(hh + 1) * head_dim], pos, head_dim, cfg.rope_theta);
            }
        }

        if layer == 0 {
            let (off, len) = w.file_range(&ln.attn_norm)?;
            steps.push(StepTrace {
                label: format!("Layer {layer}: RMSNorm vor Attention"),
                explanation: "RMSNorm skaliert den Vektor auf eine konstante Größe (Root-Mean-Square), \
                    bevor er in die Attention geht — das stabilisiert das Training/die Inferenz, \
                    ähnlich einer Normalisierung von Messwerten vor einem Vergleich.".into(),
                sample: sample(&normed_last),
                shape: format!("[{}]", cfg.n_embd),
                hex_refs: vec![HexRef { tensor_name: ln.attn_norm.clone(), file_offset: off, byte_len: len }],
            });
        }

        // 2) Attention für JEDE Position (nicht nur die letzte) — jede
        // Position braucht ihren eigenen aktualisierten Hidden-State, damit
        // sie als korrekter Key/Value-Kontext für den nächsten Layer dient.
        let last_pos = hidden_states.len() - 1;
        let mut attn_outs: Vec<Vec<f32>> = Vec::with_capacity(hidden_states.len());
        for (pos, q_row) in qs.iter().enumerate() {
            let mut attn_out = vec![0.0f32; n_head * head_dim];
            for hh in 0..n_head {
                let kv_head = hh / group.max(1);
                let q_h = &q_row[hh * head_dim..(hh + 1) * head_dim];
                let mut scores: Vec<f32> = (0..=pos)
                    .map(|p| {
                        let k_h = &ks[p][kv_head * head_dim..(kv_head + 1) * head_dim];
                        ops::dot(q_h, k_h) / (head_dim as f32).sqrt()
                    })
                    .collect();
                ops::softmax_inplace(&mut scores);
                if layer == 0 && pos == last_pos {
                    attention.push(AttentionTrace { layer, head: hh as u64, weights: scores.clone() });
                }
                let mut out_h = vec![0.0f32; head_dim];
                for (p, &weight) in scores.iter().enumerate() {
                    let v_h = &vs[p][kv_head * head_dim..(kv_head + 1) * head_dim];
                    for d in 0..head_dim {
                        out_h[d] += weight * v_h[d];
                    }
                }
                attn_out[hh * head_dim..(hh + 1) * head_dim].copy_from_slice(&out_h);
            }
            attn_outs.push(attn_out);
        }
        // Ausgabeprojektion einmal für alle Positionen, zeilenweise entpackt.
        let attn_projs = w.mat_vec_multi(&ln.attn_output, n_head * head_dim, n_embd, &attn_outs)?;
        trace_tensor(&w, &ln.attn_output, &format!("Layer {layer}: Attention-Ausgabeprojektion"), "Mischt die Attention-Heads zurück in die Modell-Dimension", &mut on_event)?;
        let after_attn_all: Vec<Vec<f32>> = hidden_states
            .iter()
            .zip(attn_projs.iter())
            .map(|(h, proj)| ops::add(h, proj))
            .collect();
        let after_attn_last_trace = if layer == 0 {
            after_attn_all.last().cloned().unwrap_or_default()
        } else {
            Vec::new()
        };

        if layer == 0 {
            let refs = [&ln.attn_q, &ln.attn_k, &ln.attn_v, &ln.attn_output]
                .iter()
                .filter_map(|n| w.file_range(n).ok().map(|(off, len)| HexRef { tensor_name: (*n).clone(), file_offset: off, byte_len: len }))
                .collect();
            steps.push(StepTrace {
                label: format!("Layer {layer}: Self-Attention ({} Heads, {} KV-Heads{})",
                    n_head, n_head_kv, if cfg.is_gqa() { ", Grouped-Query-Attention" } else { "" }),
                explanation: format!(
                    "Jeder der {n_head} Attention-Heads berechnet, wie stark die aktuelle Position \
                     auf jede vorherige Position 'achten' soll (Softmax über Query·Key-Skalarprodukte), \
                     und mischt dann die Value-Vektoren entsprechend gewichtet zusammen. \
                     {} Das Ergebnis wird über eine Ausgabe-Projektion zurück auf {} Dimensionen gebracht \
                     und per Residual-Verbindung auf den ursprünglichen Vektor addiert.",
                    if cfg.is_gqa() {
                        format!("Da nur {n_head_kv} statt {n_head} Key/Value-Heads existieren (GQA), \
                                 teilen sich jeweils {group} Query-Heads dieselben Keys/Values — spart Speicher \
                                 bei kaum spürbarem Qualitätsverlust.")
                    } else { String::new() },
                    cfg.n_embd
                ),
                sample: sample(&after_attn_last_trace),
                shape: format!("[{}]", cfg.n_embd),
                hex_refs: refs,
            });
        }

        // 3) FFN (SwiGLU) mit Residual — ebenfalls für jede Position.
        let ffn_norm_w = load_and_trace(&w, &ln.ffn_norm, &format!("Layer {layer}: RMSNorm-Gewicht (FFN)"), "Skalierungsvektor vor dem Feed-Forward-Netz", &mut on_event)?;
        let n_ff = cfg.n_ff as usize;
        let normed2_all: Vec<Vec<f32>> = after_attn_all
            .iter()
            .map(|a| ops::rms_norm(a, &ffn_norm_w, cfg.rms_eps))
            .collect();
        let gates = w.mat_vec_multi(&ln.ffn_gate, n_embd, n_ff, &normed2_all)?;
        let ups = w.mat_vec_multi(&ln.ffn_up, n_embd, n_ff, &normed2_all)?;
        trace_tensor(&w, &ln.ffn_gate, &format!("Layer {layer}: FFN-Gate-Projektion"), "Gate-Gewichtsmatrix (SwiGLU)", &mut on_event)?;
        trace_tensor(&w, &ln.ffn_up, &format!("Layer {layer}: FFN-Up-Projektion"), "Up-Gewichtsmatrix (SwiGLU)", &mut on_event)?;
        let activated_all: Vec<Vec<f32>> = gates
            .iter()
            .zip(ups.iter())
            .map(|(gate, up)| ops::swiglu(gate, up))
            .collect();
        let ffn_outs = w.mat_vec_multi(&ln.ffn_down, n_ff, n_embd, &activated_all)?;
        trace_tensor(&w, &ln.ffn_down, &format!("Layer {layer}: FFN-Down-Projektion"), "Down-Gewichtsmatrix (zurück auf Modell-Dimension)", &mut on_event)?;
        for (pos, ffn_out) in ffn_outs.iter().enumerate() {
            hidden_states[pos] = ops::add(&after_attn_all[pos], ffn_out);
        }
        let after_ffn_last_trace = if layer == 0 {
            hidden_states.last().cloned().unwrap_or_default()
        } else {
            Vec::new()
        };

        if layer == 0 {
            let refs = [&ln.ffn_gate, &ln.ffn_up, &ln.ffn_down]
                .iter()
                .filter_map(|n| w.file_range(n).ok().map(|(off, len)| HexRef { tensor_name: (*n).clone(), file_offset: off, byte_len: len }))
                .collect();
            steps.push(StepTrace {
                label: format!("Layer {layer}: Feed-Forward-Netz (SwiGLU, {n_ff} versteckte Dimensionen)"),
                explanation: format!(
                    "Nach der Attention durchläuft der Vektor ein kleines 2-schichtiges Netz: \
                     er wird auf {n_ff} Dimensionen hochprojiziert (per zwei getrennten Gewichtsmatrizen \
                     'gate' und 'up'), mit der SiLU-Aktivierung nichtlinear verknüpft (SwiGLU: \
                     silu(gate(x)) · up(x)) und wieder auf {} Dimensionen heruntergerechnet. \
                     Hier — nicht in der Attention — passiert der Großteil des 'Wissens' im Modell.",
                    cfg.n_embd
                ),
                sample: sample(&after_ffn_last_trace),
                shape: format!("[{}]", cfg.n_embd),
                hex_refs: refs,
            });
        }
    }

    // Output-Projektion → Logits, nur wenn ein Output-Tensor vorhanden ist.
    let mut top_next_tokens = Vec::new();
    let out_norm_name = "output_norm.weight";
    let out_name = if w.has("output.weight") { "output.weight" } else { embd_name };
    if w.has(out_norm_name) && w.has(out_name) {
        let final_norm_w = load_and_trace(&w, out_norm_name, "Output-RMSNorm", "Letzte Normalisierung vor der Vorhersage", &mut on_event)?;
        let last_hidden = hidden_states
            .last()
            .ok_or_else(|| anyhow!("Kein Hidden-State berechnet"))?;
        let normed_final = ops::rms_norm(last_hidden, &final_norm_w, cfg.rms_eps);
        let out_t = w.tensor(out_name)?;
        let n_embd = cfg.n_embd as usize;
        let n_vocab = (out_t.n_elements() / cfg.n_embd.max(1)) as usize;
        // Nur eine Zeile der Ausgabematrix gleichzeitig entpacken.
        let mut rows = w.mat_vec_multi(out_name, n_embd, n_vocab, std::slice::from_ref(&normed_final))?;
        let logits = rows.pop().unwrap_or_default();
        trace_tensor(&w, out_name, "Output-Projektion", "Projiziert auf die volle Vokabulargröße", &mut on_event)?;

        let mut probs = logits.clone();
        ops::softmax_inplace(&mut probs);
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        top_next_tokens = idx.into_iter().take(10)
            .map(|i| (i as u32, logits[i], probs[i]))
            .collect();

        let (out_off, out_len) = w.file_range(out_name)?;
        steps.push(StepTrace {
            label: "Output-Projektion → Logits".into(),
            explanation: format!(
                "Nach dem letzten Layer wird der Vektor noch einmal normiert und auf die volle \
                 Vokabulargröße ({n_vocab}) projiziert — jede der {n_vocab} mögliche nächsten Tokens \
                 bekommt einen Zahlenwert (Logit) zugewiesen, wie gut sie an dieser Stelle passt. Diese \
                 Logits laufen durch Softmax zu Wahrscheinlichkeiten, die sich zu 100% aufsummieren — \
                 das höchste ist die Vorhersage für das nächste Token. GENAU DAS ist die Antwort auf \
                 die Frage 'woher weiß das Modell, wie es antworten muss': es weiß es nicht im Sinne \
                 von Fakten-Nachschlagen, sondern diese eine Zahlenreihe (die 'Logits') ist das Ergebnis \
                 aller vorherigen Rechenschritte mit den trainierten Gewichten — und die Gewichte wurden \
                 beim Training so eingestellt, dass bei ähnlichen bisherigen Texten genau die Tokens \
                 hohe Werte bekommen, die in den Trainingsdaten an dieser Stelle üblich waren."
            ),
            sample: sample(&logits),
            shape: format!("[{n_vocab}]"),
            hex_refs: vec![HexRef { tensor_name: out_name.to_string(), file_offset: out_off, byte_len: out_len }],
        });
    }

    Ok(ForwardResult { steps, attention, top_next_tokens })
}

#[cfg(test)]
mod memory_tests {
    use super::*;

    fn cfg_8b() -> ArchConfig {
        ArchConfig {
            name: "llama".into(),
            n_layer: 32,
            n_embd: 4096,
            n_head: 32,
            n_head_kv: 8,
            n_ff: 14336,
            n_vocab: 128256,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            head_dim: 128,
        }
    }

    #[test]
    fn estimate_scales_with_tokens_and_respects_layer_cap() {
        let small = estimate_for(&cfg_8b(), 10, 2);
        let big = estimate_for(&cfg_8b(), 1000, 2);
        assert_eq!(small.layers, 2);
        assert_eq!(estimate_for(&cfg_8b(), 10, 999).layers, 32);
        assert!(small.total_bytes > MEMORY_RESERVE_BYTES);
        assert!(big.total_bytes > small.total_bytes);
    }
}
