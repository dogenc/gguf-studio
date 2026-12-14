//! Lädt einzelne Gewichtstensoren nach llama.cpp-Namenskonvention und
//! dequantisiert sie bei Bedarf. Matrizen werden **zeilenweise** aus dem
//! mmap-Slice entpackt: es liegt nie eine komplette Gewichtsmatrix als
//! f32-Vektor im RAM, auch nicht bei 70B-Modellen.

use anyhow::{anyhow, bail, Result};
use gguf_core::{dequant, GgufFile, TensorInfo};

/// Typen, die `dequant::dequantize_exact` vollständig entschlüsselt — Text
/// für Fehlermeldungen.
pub const SUPPORTED_TYPES: &str =
    "F32, F16, BF16, Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, Q8_0, Q8_K, IQ4_NL, IQ4_XS";

pub struct Weights<'a> {
    file: &'a GgufFile,
}

impl<'a> Weights<'a> {
    pub fn new(file: &'a GgufFile) -> Self {
        Self { file }
    }

    fn find(&self, name: &str) -> Result<&TensorInfo> {
        self.file
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| anyhow!("Tensor '{name}' nicht in Datei gefunden"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.file.tensors.iter().any(|t| t.name == name)
    }

    /// Metadaten eines Tensors (Shape, Typ, Größe).
    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.find(name)
    }

    /// Lädt einen kleinen Tensor (z. B. RMSNorm-Gewicht) exakt als f32.
    pub fn load(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.find(name)?;
        let n = usize::try_from(t.n_elements())
            .map_err(|_| anyhow!("Tensor '{name}' ist für diese Plattform zu groß"))?;
        let raw_len = usize::try_from(t.size_bytes)
            .map_err(|_| anyhow!("Tensor '{name}' ist für diese Plattform zu groß"))?;
        let raw = self.file.tensor_bytes(t, 0, raw_len)?;
        dequant::dequantize_exact(t.dtype, raw, n)
    }

    /// Absoluter Datei-Offset (ab Dateianfang) und Byte-Länge des kompletten
    /// Tensors — Grundlage für den Sprung in den Hex-Viewer.
    pub fn file_range(&self, name: &str) -> Result<(u64, u64)> {
        let t = self.find(name)?;
        Ok((self.file.data_offset + t.offset, t.size_bytes))
    }

    /// Wie `file_range`, aber nur für eine einzelne Zeile einer
    /// [n_vocab, n_embd]-Matrix (siehe `embedding_row`).
    pub fn file_range_for_row(&self, name: &str, row: u64, n_embd: u64) -> Result<(u64, u64)> {
        let t = self.find(name)?;
        let (block_n, block_bytes) = t.dtype.block_layout();
        let row_bytes = (n_embd as usize).div_ceil(block_n) as u64 * block_bytes as u64;
        let offset = self.file.data_offset + t.offset + row * row_bytes;
        Ok((offset, row_bytes))
    }

    /// Einzelne Zeile (einen Token-Embedding-Vektor) aus einer
    /// [n_vocab, n_embd]-Matrix ohne die gesamte Matrix zu dequantisieren —
    /// wichtig, da `token_embd.weight` bei großen Modellen mehrere hundert
    /// MB groß ist.
    pub fn embedding_row(&self, name: &str, row: u64, n_embd: u64) -> Result<Vec<f32>> {
        let t = self.find(name)?;
        if row
            .checked_mul(n_embd)
            .map(|start| start.saturating_add(n_embd) > t.n_elements())
            .unwrap_or(true)
        {
            bail!("Embedding-Zeile {row} liegt außerhalb von '{name}'");
        }
        let (block_n, block_bytes) = t.dtype.block_layout();
        let row_bytes = (n_embd as usize).div_ceil(block_n) * block_bytes;
        let offset = row * row_bytes as u64;
        let raw = self.file.tensor_bytes(t, offset, row_bytes)?;
        dequant::dequantize_exact(t.dtype, raw, n_embd as usize)
    }

    /// y = W·x für eine [n_out, n_in]-Matrix, **ohne** W vollständig zu
    /// entpacken: pro Ausgabewert wird nur eine Zeile dequantisiert und
    /// sofort mit x verrechnet. Die Matrix wird dabei nur **einmal** gelesen
    /// und jede Zeile gegen alle Vektoren gerechnet — so bleibt der
    /// Speicherbedarf klein und die Datei wird nicht pro Token erneut entpackt.
    pub fn mat_vec_multi(
        &self,
        name: &str,
        n_in: usize,
        n_out: usize,
        xs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        if xs.iter().any(|x| x.len() != n_in) {
            bail!("Eingabevektor passt nicht zu n_in={n_in} für Tensor '{name}'");
        }
        let t = self.find(name)?;
        let (block_n, block_bytes) = t.dtype.block_layout();
        if block_n == 0 || block_bytes == 0 {
            bail!("Ungültiges Blocklayout für {:?}", t.dtype);
        }
        if !dequant::has_exact_decoder(t.dtype) {
            bail!(
                "Tensor '{name}' nutzt {:?}; dieser Typ wird im Forward-Pass noch nicht exakt \
                 entpackt. Unterstützt: {SUPPORTED_TYPES}.",
                t.dtype
            );
        }
        if !n_in.is_multiple_of(block_n) {
            bail!(
                "Tensor '{name}': Zeilenlänge {n_in} ist kein Vielfaches der Blockgröße \
                 {block_n} — zeilenweises Entpacken nicht möglich"
            );
        }
        let row_bytes = (n_in / block_n) * block_bytes;
        let needed = (n_out as u64)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| anyhow!("Tensor '{name}': Größenüberlauf"))?;
        if t.size_bytes < needed {
            bail!(
                "Tensor '{name}' ist zu klein: {} Bytes vorhanden, {needed} erwartet",
                t.size_bytes
            );
        }

        let mut outs: Vec<Vec<f32>> = xs.iter().map(|_| Vec::with_capacity(n_out)).collect();
        let mut row = Vec::with_capacity(n_in);
        for o in 0..n_out {
            let raw = self
                .file
                .tensor_bytes(t, (o as u64) * (row_bytes as u64), row_bytes)?;
            dequant::dequantize_exact_into(t.dtype, raw, n_in, &mut row)?;
            for (out, x) in outs.iter_mut().zip(xs.iter()) {
                out.push(row.iter().zip(x.iter()).map(|(&w, &v)| w * v).sum());
            }
        }
        Ok(outs)
    }
}

/// Übliche llama.cpp-Tensornamen für Layer `i`.
pub struct LayerNames {
    pub attn_norm: String,
    pub attn_q: String,
    pub attn_k: String,
    pub attn_v: String,
    pub attn_output: String,
    pub ffn_norm: String,
    pub ffn_gate: String,
    pub ffn_up: String,
    pub ffn_down: String,
}

impl LayerNames {
    pub fn for_layer(i: u64) -> Self {
        Self {
            attn_norm: format!("blk.{i}.attn_norm.weight"),
            attn_q: format!("blk.{i}.attn_q.weight"),
            attn_k: format!("blk.{i}.attn_k.weight"),
            attn_v: format!("blk.{i}.attn_v.weight"),
            attn_output: format!("blk.{i}.attn_output.weight"),
            ffn_norm: format!("blk.{i}.ffn_norm.weight"),
            ffn_gate: format!("blk.{i}.ffn_gate.weight"),
            ffn_up: format!("blk.{i}.ffn_up.weight"),
            ffn_down: format!("blk.{i}.ffn_down.weight"),
        }
    }
}
