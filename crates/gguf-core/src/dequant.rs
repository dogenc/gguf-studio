//! Dequantisierung und Statistik-Berechnung für Tensor-Vorschau.
//! Arbeitet ausschließlich auf begrenzten Blöcken (Zero-Copy-Slices aus dem
//! Mmap) — es wird niemals ein ganzer Tensor auf einmal materialisiert,
//! sondern nur so viele Blöcke wie für die angeforderte Elementanzahl nötig.
//!
//! [`dequantize_exact`] wird vom Forward-Pass benutzt: es liefert nur dann
//! Werte, wenn der Typ einen exakten Dekoder nach dem llama.cpp/ggml-Layout
//! hat. Die Vorschau bleibt bei Typen ohne Decoder leer.

use crate::GgmlType;
use anyhow::{bail, Result};
use half::f16;

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct TensorStats {
    pub count: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub std_dev: f32,
    /// 32 Bins für eine einfache Histogramm-Visualisierung.
    pub histogram: [u32; 32],
}

/// Dequantisiert höchstens `max_elements` Werte ab Blockindex 0 eines Tensors.
/// Liefert bei fehlendem Decoder oder leerer Eingabe keine Werte.
pub fn dequantize_preview(dtype: GgmlType, raw: &[u8], max_elements: usize) -> Vec<f32> {
    let (block_n, block_bytes) = dtype.block_layout();
    if block_bytes == 0 || block_n == 0 || raw.is_empty() {
        return Vec::new();
    }
    let n_blocks_avail = raw.len() / block_bytes;
    let n_blocks_needed = max_elements.div_ceil(block_n).min(n_blocks_avail);
    let mut out = Vec::with_capacity(n_blocks_needed * block_n);

    for b in 0..n_blocks_needed {
        let block = &raw[b * block_bytes..(b + 1) * block_bytes];
        decode_block(dtype, block, &mut out);
        if out.len() >= max_elements {
            break;
        }
    }
    out.truncate(max_elements);
    out
}

/// Echter Dekoder für die Typen, deren Blocklayout hier vollständig
/// nachgebildet ist. Andere Typen (z. B. Q8_1, IQ2_XS)
/// würden sonst falsche Zahlen liefern.
pub fn has_exact_decoder(dtype: GgmlType) -> bool {
    use GgmlType::*;
    matches!(
        dtype,
        F32 | F16
            | BF16
            | F64
            | I8
            | I16
            | I32
            | I64
            | Q2K
            | Q3K
            | Q4_0 | Q4_1 | Q5_0 | Q5_1
            | Q4K
            | Q5K
            | Q6K
            | Q8_0
            | IQ4XS | IQ4NL | Q8K
    )
}

/// Dekodiert exakt `n_elements` Werte ab dem Anfang von `raw` und hängt sie an
/// `out` an (vorher wird `out` geleert). Liefert einen Fehler statt falscher
/// oder zu kurzer Daten, wenn der Typ keinen exakten Dekoder hat oder der
/// Rohpuffer zu klein ist.
pub fn dequantize_exact_into(
    dtype: GgmlType,
    raw: &[u8],
    n_elements: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    out.clear();
    if !has_exact_decoder(dtype) {
        bail!(
            "Quantisierungstyp {dtype:?} wird im Forward-Pass noch nicht exakt entpackt. \
             Unterstützt sind F32, F16, BF16, F64, I8–I64, Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, \
             Q6_K, Q8_0, Q8_K, IQ4_NL und IQ4_XS."
        );
    }
    let (block_n, block_bytes) = dtype.block_layout();
    if block_n == 0 || block_bytes == 0 {
        bail!("Ungültiges Blocklayout für {dtype:?}");
    }
    let n_blocks = n_elements.div_ceil(block_n);
    let needed = n_blocks.saturating_mul(block_bytes);
    if raw.len() < needed {
        bail!(
            "Zu wenige Rohdaten für {n_elements} Werte vom Typ {dtype:?}: \
             {} Bytes vorhanden, {needed} erwartet",
            raw.len()
        );
    }
    out.reserve(n_elements);
    for b in 0..n_blocks {
        decode_block(dtype, &raw[b * block_bytes..(b + 1) * block_bytes], out);
    }
    if out.len() < n_elements {
        bail!(
            "Dekoder für {dtype:?} lieferte nur {} statt {n_elements} Werte",
            out.len()
        );
    }
    out.truncate(n_elements);
    Ok(())
}

/// Wie [`dequantize_exact_into`], liefert die Werte als neuen Vec.
pub fn dequantize_exact(dtype: GgmlType, raw: &[u8], n_elements: usize) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    dequantize_exact_into(dtype, raw, n_elements, &mut out)?;
    Ok(out)
}

fn decode_block(dtype: GgmlType, block: &[u8], out: &mut Vec<f32>) {
    use GgmlType::*;
    match dtype {
        F32 => out.push(f32::from_le_bytes(block.try_into().unwrap_or_default())),
        F16 => out.push(f16::from_le_bytes(block.try_into().unwrap_or_default()).to_f32()),
        BF16 => {
            let bits = u16::from_le_bytes(block.try_into().unwrap_or_default());
            out.push(f32::from_bits((bits as u32) << 16));
        }
        F64 => out.push(f64::from_le_bytes(block.try_into().unwrap_or_default()) as f32),
        I8 => out.push(block[0] as i8 as f32),
        I16 => out.push(i16::from_le_bytes(block.try_into().unwrap_or_default()) as f32),
        I32 => out.push(i32::from_le_bytes(block.try_into().unwrap_or_default()) as f32),
        I64 => out.push(i64::from_le_bytes(block.try_into().unwrap_or_default()) as f32),
        Q2K => decode_q2_k(block, out),
        Q3K => decode_q3_k(block, out),
        Q4_0 => decode_q4_0(block, out),
        Q8_0 => decode_q8_0(block, out),
        Q4K => decode_q4_k(block, out),
        Q5K => decode_q5_k(block, out),
        Q6K => decode_q6_k(block, out),
        IQ4NL | IQ4XS => {
            const STUFEN:[i8;16]=[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113];
            let d=f16::from_le_bytes([block[0],block[1]]).to_f32();
            let xs=dtype==IQ4XS;
            let daten=&block[if xs {8}else{2}..];
            for (j,paket) in daten.as_chunks::<16>().0.iter().enumerate(){
                let faktor=if xs {
                    let lo=(block[4+j/2]>>(4*(j%2)))&15;
                    let hi=(block[2+j/4]>>(2*(j%4)))&3;
                    d*((lo|(hi<<4)) as i32-32) as f32
                }else{d};
                for verschiebung in [0,4]{
                    for &byte in paket {out.push(faktor*STUFEN[((byte>>verschiebung)&15) as usize] as f32);}
                }
            }
        }
        Q8K => decode_q8_k(block, out),
        Q4_1 | Q5_0 | Q5_1 => {
            let d = f16::from_le_bytes([block[0],block[1]]).to_f32();
            let min = if dtype == Q5_0 {-16.0*d} else {f16::from_le_bytes([block[2],block[3]]).to_f32()};
            let start = block.len()-16;
            let high = if dtype == Q4_1 {0} else {u32::from_le_bytes(block[start-4..start].try_into().unwrap())};
            for i in 0..32 {
                let nibble = (block[start+i%16] >> (4*(i/16))) & 15;
                out.push((nibble as u32 | (((high>>i)&1)<<4)) as f32 * d + min);
            }
        }
        _ => {}
    }
}

/// Q2_K: 256 Elemente pro Block (llama.cpp `block_q2_K`): 16 Byte gepackte
/// Sub-Skalen/-Minima (je 4 Bit, Low-Nibble = Skala, High-Nibble = Minimum),
/// 64 Byte gepackte 2-Bit-Gewichte, 1x f16 `d`, 1x f16 `dmin`.
/// Je 128er-Hälfte vier Durchläufe mit 2-Bit-Verschiebung 0/2/4/6; jeder
/// Durchlauf bedient zwei 16er-Gruppen aus `qs[l..l+32]`. Die Sub-Skalen
/// laufen fortlaufend über beide Hälften (Index 0..16).
fn decode_q2_k(block: &[u8], out: &mut Vec<f32>) {
    if block.len() < 84 {
        return;
    }
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = f16::from_le_bytes([block[80], block[81]]).to_f32();
    let dmin = f16::from_le_bytes([block[82], block[83]]).to_f32();

    let mut is = 0;
    for half in 0..2 {
        let q = &qs[half * 32..half * 32 + 32];
        let mut shift = 0;
        for _ in 0..4 {
            let sc1 = scales[is];
            let d1 = d * (sc1 & 0x0F) as f32;
            let m1 = dmin * (sc1 >> 4) as f32;
            for &b in &q[..16] {
                out.push(d1 * ((b >> shift) & 0x03) as f32 - m1);
            }
            let sc2 = scales[is + 1];
            let d2 = d * (sc2 & 0x0F) as f32;
            let m2 = dmin * (sc2 >> 4) as f32;
            for l in 0..16 {
                out.push(d2 * ((q[l + 16] >> shift) & 0x03) as f32 - m2);
            }
            shift += 2;
            is += 2;
        }
    }
}

/// Entpackt die 12 Byte `scales` eines Q3_K-Blocks zu 16 Sub-Skalen. Die
/// 4 Low-Bits jeder Skala und die 2 High-Bits sind getrennt gepackt; die
/// vier `u32`-Wörter und die Masken folgen `dequantize_row_q3_K`.
fn q3_k_scales(block: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;

    let mut aux = [0u32; 4];
    for (i, word) in aux.iter_mut().take(3).enumerate() {
        let mut b = [0u8; 4];
        b.copy_from_slice(&block[i * 4..i * 4 + 4]);
        *word = u32::from_le_bytes(b);
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

    let mut bytes = [0u8; 16];
    for (i, word) in aux.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    std::array::from_fn(|i| bytes[i] as i8)
}

/// Q3_K: 256 Elemente pro Block (llama.cpp `block_q3_K`): 32 Byte `hmask`
/// (das 5. Bit), 64 Byte `qs` (Low-2-Bit, 4 Elemente/Byte), 12 Byte gepackte
/// 6-Bit-Skalen, 1x f16 `d`. Ein Wert ist `d * (Skala − 32) * (q − 4)`, wobei
/// `q` 0..3 ist und das 5. Bit entscheidet, ob 0 oder 4 abgezogen wird.
/// `hmask` läuft fortlaufend über beide 128er-Hälften (Bit 0..7).
fn decode_q3_k(block: &[u8], out: &mut Vec<f32>) {
    if block.len() < 110 {
        return;
    }
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let d_all = f16::from_le_bytes([block[108], block[109]]).to_f32();
    let scales = q3_k_scales(&block[96..108]);

    let mut is = 0;
    let mut m = 1u8;
    for half in 0..2 {
        let q = &qs[half * 32..half * 32 + 32];
        let mut shift = 0;
        for _ in 0..4 {
            for pass in 0..2 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let idx = l + pass * 16;
                    let qv = ((q[idx] >> shift) & 0x03) as i32;
                    let hb = if hmask[idx] & m != 0 { 0 } else { 4 };
                    out.push(dl * ((qv - hb) as f32));
                }
            }
            shift += 2;
            m <<= 1;
        }
    }
}

/// `get_scale_min_k4` aus llama.cpp: liest die 6-Bit-Sub-Skala und das
/// 6-Bit-Sub-Minimum für Sub-Block `j` (0..8) aus den 12 gepackten Bytes.
fn q4_k_scale_min(scales: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// Q4_K: 256 Elemente pro Block (llama.cpp `block_q4_K`):
/// 1x f16 `d`, 1x f16 `dmin`, 12 Byte gepackte 6-Bit-Sub-Skalen/-Minima,
/// 128 Byte gepackte 4-Bit-Gewichte. Jeder 64er-Abschnitt nutzt zwei
/// Sub-Blöcke à 32 Werte (Low-Nibbles = erster, High-Nibbles = zweiter).
fn decode_q4_k(block: &[u8], out: &mut Vec<f32>) {
    if block.len() < 144 {
        return;
    }
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
    let scales = &block[4..16];
    let qs = &block[16..144];

    let mut is = 0;
    for chunk in 0..4 {
        let q = &qs[chunk * 32..chunk * 32 + 32];
        let (s1, m1) = q4_k_scale_min(scales, is);
        let (s2, m2) = q4_k_scale_min(scales, is + 1);
        let d1 = d * s1 as f32;
        let b1 = dmin * m1 as f32;
        let d2 = d * s2 as f32;
        let b2 = dmin * m2 as f32;
        // Low-Nibbles: 32 Werte mit Sub-Skala `is`, High-Nibbles: 32 Werte
        // mit Sub-Skala `is + 1`.
        for &byte in q {
            out.push(d1 * (byte & 0x0F) as f32 - b1);
        }
        for &byte in q {
            out.push(d2 * (byte >> 4) as f32 - b2);
        }
        is += 2;
    }
}

/// Q5_K: 256 Elemente pro Block (llama.cpp `block_q5_K`): 1x f16 `d`,
/// 1x f16 `dmin`, 12 Byte gepackte 6-Bit-Sub-Skalen/-Minima (wie Q4_K),
/// 32 Byte `qh` (5. Bit, 2 Bit pro 64er-Abschnitt), 128 Byte `qs`
/// (Low-4-Bit, 2 Elemente/Byte). Je 64er-Abschnitt bedient `qh[l]` zwei
/// Bitpositionen: `u1` für die Low-Nibbles, `u2` für die High-Nibbles.
fn decode_q5_k(block: &[u8], out: &mut Vec<f32>) {
    if block.len() < 176 {
        return;
    }
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];

    let mut is = 0;
    let mut u1 = 0x01u8;
    let mut u2 = 0x02u8;
    for chunk in 0..4 {
        let q = &qs[chunk * 32..chunk * 32 + 32];
        let (s1, m1) = q4_k_scale_min(scales, is);
        let (s2, m2) = q4_k_scale_min(scales, is + 1);
        let d1 = d * s1 as f32;
        let b1 = dmin * m1 as f32;
        let d2 = d * s2 as f32;
        let b2 = dmin * m2 as f32;
        for l in 0..32 {
            let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
            out.push(d1 * ((q[l] & 0x0F) + hi) as f32 - b1);
        }
        for l in 0..32 {
            let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
            out.push(d2 * ((q[l] >> 4) + hi) as f32 - b2);
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Q6_K: 256 Elemente pro Block (llama.cpp `block_q6_K`): 128 Byte `ql`
/// (Low-4-Bit, 2 Elemente/Byte), 64 Byte `qh` (High-2-Bit, 4 Elemente/Byte),
/// 16 Byte `scales` (i8, 16 Sub-Blöcke à 16 Elemente), 1x f16 `d`.
/// Reihenfolge wie in `dequantize_row_q6_K`: je 128er-Hälfte erst alle q1-,
/// dann q2-, q3- und q4-Werte.
fn decode_q6_k(block: &[u8], out: &mut Vec<f32>) {
    if block.len() < 210 {
        return;
    }
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16::from_le_bytes([block[208], block[209]]).to_f32();

    for half in 0..2 {
        let ql_h = &ql[half * 64..half * 64 + 64];
        let qh_h = &qh[half * 32..half * 32 + 32];
        let sc_h = &scales[half * 8..half * 8 + 8];

        for l in 0..32 {
            let is = l / 16;
            let q = (((ql_h[l] & 0x0F) as i32) | ((qh_h[l] & 0x03) as i32) << 4) - 32;
            out.push(d * sc_h[is] as i8 as f32 * q as f32);
        }
        for l in 0..32 {
            let is = l / 16;
            let q = (((ql_h[l + 32] & 0x0F) as i32) | (((qh_h[l] >> 2) & 0x03) as i32) << 4) - 32;
            out.push(d * sc_h[is + 2] as i8 as f32 * q as f32);
        }
        for l in 0..32 {
            let is = l / 16;
            let q = (((ql_h[l] >> 4) as i32) | (((qh_h[l] >> 4) & 0x03) as i32) << 4) - 32;
            out.push(d * sc_h[is + 4] as i8 as f32 * q as f32);
        }
        for l in 0..32 {
            let is = l / 16;
            let q = (((ql_h[l + 32] >> 4) as i32) | (((qh_h[l] >> 6) & 0x03) as i32) << 4) - 32;
            out.push(d * sc_h[is + 6] as i8 as f32 * q as f32);
        }
    }
}

/// Q8_K: 256 Elemente pro Block (llama.cpp `block_q8_K`): 1x f32 `d`,
/// 256x i8-Gewichte, danach 16 i16-Summen (`bsums`), die nur die
/// Vektormultiplikation beschleunigen und für das Entpacken irrelevant sind.
fn decode_q8_k(block: &[u8], out: &mut Vec<f32>) {
    if block.len() < 292 {
        return;
    }
    let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    for &q in &block[4..260] {
        out.push(d * q as i8 as f32);
    }
}

/// Q4_0: 1x f16 Skala + 32x 4-Bit-Gewichte (16 Bytes gepackt).
fn decode_q4_0(block: &[u8], out: &mut Vec<f32>) {
    if block.len() < 2 + 16 {
        return;
    }
    let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
    for i in 0..32 {
        out.push((((block[2+i%16] >> (4*(i/16))) & 15) as i32 - 8) as f32 * scale);
    }
}

/// Q8_0: 1x f16 Skala + 32x i8-Gewichte.
fn decode_q8_0(block: &[u8], out: &mut Vec<f32>) {
    if block.len() < 2 + 32 {
        return;
    }
    let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
    for &byte in &block[2..34] {
        out.push(byte as i8 as f32 * scale);
    }
}

pub fn compute_stats(values: &[f32]) -> TensorStats {
    if values.is_empty() {
        return TensorStats::default();
    }
    let count = values.len();
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    for &v in values {
        if v < min { min = v; }
        if v > max { max = v; }
        sum += v as f64;
    }
    let mean = (sum / count as f64) as f32;
    let mut var_sum = 0.0f64;
    for &v in values {
        let d = v as f64 - mean as f64;
        var_sum += d * d;
    }
    let std_dev = (var_sum / count as f64).sqrt() as f32;

    let mut histogram = [0u32; 32];
    let range = (max - min).max(f32::EPSILON);
    for &v in values {
        let bucket = (((v - min) / range) * 31.99) as usize;
        histogram[bucket.min(31)] += 1;
    }

    TensorStats { count, min, max, mean, std_dev, histogram }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Handgebauter Q4_K-Block: prüft beide Zweige von `get_scale_min_k4`
    /// (Sub-Blöcke 0–3 direkt, 4–7 aus den gepackten oberen Bits) und die
    /// Low-/High-Nibble-Reihenfolge.
    #[test]
    fn q4_k_decodes_scales_mins_and_nibbles_exactly() {
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        // Sub-Skalen 0..3 = 2,3,4,5; Sub-Minima 0..3 = 1,2,3,4.
        block[4..8].copy_from_slice(&[2, 3, 4, 5]);
        block[8..12].copy_from_slice(&[1, 2, 3, 4]);
        // Sub-Blöcke 4..7: Skala 6,7,8,9; Minimum 0,1,2,3.
        block[12..16].copy_from_slice(&[0x06, 0x17, 0x28, 0x39]);
        // Erster Byte jedes 32er-Abschnitts: Low-Nibble 1, High-Nibble 2.
        block[16] = 0x21;
        block[16 + 32] = 0x21;
        block[16 + 64] = 0x21;
        block[16 + 96] = 0x21;

        let vals = dequantize_exact(GgmlType::Q4K, &block, 256).unwrap();
        assert_eq!(vals.len(), 256);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;

        assert!(close(vals[0], 1.5), "vals[0] = {}", vals[0]); // 1*2*1 - 0.5*1
        assert!(close(vals[1], -0.5), "vals[1] = {}", vals[1]);
        assert!(close(vals[32], 5.0), "vals[32] = {}", vals[32]); // 1*3*2 - 0.5*2
        assert!(close(vals[33], -1.0), "vals[33] = {}", vals[33]);
        assert!(close(vals[64], 2.5), "vals[64] = {}", vals[64]); // 1*4*1 - 0.5*3
        assert!(close(vals[96], 8.0), "vals[96] = {}", vals[96]); // 1*5*2 - 0.5*4
        assert!(close(vals[128], 6.0), "vals[128] = {}", vals[128]); // 1*6*1 - 0.5*0
        assert!(close(vals[160], 13.5), "vals[160] = {}", vals[160]); // 1*7*2 - 0.5*1
        assert!(close(vals[192], 7.0), "vals[192] = {}", vals[192]); // 1*8*1 - 0.5*2
        assert!(close(vals[224], 16.5), "vals[224] = {}", vals[224]); // 1*9*2 - 0.5*3
    }

    /// Q6_K schreibt die Werte je 128er-Hälfte gruppiert (q1, q2, q3, q4),
    /// nicht pro Byte verschachtelt — das war vorher falsch.
    #[test]
    fn q6_k_uses_grouped_value_order() {
        let mut block = vec![0u8; 210];
        block[0] = 0x01;
        block[32] = 0x02;
        block[192..208].fill(1);
        block[208..210].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());

        let vals = dequantize_exact(GgmlType::Q6K, &block, 256).unwrap();
        assert_eq!(vals[0], -31.0);
        assert_eq!(vals[1], -32.0);
        assert_eq!(vals[32], -30.0);
        assert_eq!(vals[64], -32.0);
        assert_eq!(vals[96], -32.0);
    }

    /// Handgebauter Q2_K-Block: prüft die 2-Bit-Verschiebung 0/2/4/6, die
    /// 16er-Gruppen aus Low-/High-Hälfte von `qs` und die fortlaufenden
    /// Sub-Skalen über beide 128er-Hälften.
    #[test]
    fn q2_k_decodes_shifts_groups_and_scales_exactly() {
        let mut block = vec![0u8; 84];
        // scales[0] = 0x12 → Skala 2, Minimum 1; scales[1] = 0x34 → 4 / 3;
        // scales[2] = 0x56 → 6 / 5; scales[3] = 0x78 → 8 / 7.
        // scales[4..6] = 0x36, 0x25, 0x14 für die Shifts 4 und 6.
        block[0..7].copy_from_slice(&[0x12, 0x34, 0x56, 0x78, 0x36, 0x25, 0x14]);
        // Zweite Hälfte: Skala 10 / Minimum 0, letzte Gruppe Skala 0 / Minimum 2.
        block[8] = 0x0A;
        block[15] = 0x20;
        // 0xE4 = 0b11_10_01_00 → je Shift 0/2/4/6 die Werte 0,1,2,3.
        block[16] = 0xE4;
        // q[16] = 0x03 → High-Gruppe von j=0: Wert 3, von j=1: Wert 0.
        block[16 + 16] = 0x03;
        // Zweite Hälfte, Low-Gruppe: Wert 1.
        block[16 + 32] = 0x01;
        // Letzter Wert: Shift 6 → 3, mit Skala 0 und Minimum 2.
        block[16 + 63] = 0xC0;
        block[80..82].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        block[82..84].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());

        let vals = dequantize_exact(GgmlType::Q2K, &block, 256).unwrap();
        assert_eq!(vals.len(), 256);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;

        assert!(close(vals[0], -0.5), "vals[0] = {}", vals[0]); // 2*0 - 0.5*1
        assert!(close(vals[1], -0.5), "vals[1] = {}", vals[1]);
        assert!(close(vals[16], 10.5), "vals[16] = {}", vals[16]); // 4*3 - 0.5*3
        assert!(close(vals[32], 3.5), "vals[32] = {}", vals[32]); // 6*1 - 0.5*5
        assert!(close(vals[48], -3.5), "vals[48] = {}", vals[48]); // 8*0 - 0.5*7
        assert!(close(vals[64], 10.5), "vals[64] = {}", vals[64]); // 6*2 - 0.5*3
        assert!(close(vals[80], -1.0), "vals[80] = {}", vals[80]); // 5*0 - 0.5*2
        assert!(close(vals[96], 11.5), "vals[96] = {}", vals[96]); // 4*3 - 0.5*1
        assert!(close(vals[128], 10.0), "vals[128] = {}", vals[128]); // 10*1 - 0*0
        assert!(close(vals[255], -1.0), "vals[255] = {}", vals[255]); // 0*3 - 0.5*2
    }

    /// Handgebauter Q5_K-Block: prüft die gepackten 6-Bit-Sub-Skalen (beide
    /// Zweige von `get_scale_min_k4`), die Low-/High-Nibble-Reihenfolge und
    /// das zusätzliche 5. Bit aus `qh` für beide Nibble-Hälften.
    #[test]
    fn q5_k_decodes_high_bits_and_packed_scales_exactly() {
        let mut block = vec![0u8; 176];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        // Sub-Skalen 0..3 = 2,3,4,5; Sub-Minima 0..3 = 1,2,3,4.
        block[4..8].copy_from_slice(&[2, 3, 4, 5]);
        block[8..12].copy_from_slice(&[1, 2, 3, 4]);
        // Sub-Blöcke 4..7: Skala 6,7,8,9; Minimum 0,1,2,3.
        block[12..16].copy_from_slice(&[0x06, 0x17, 0x28, 0x39]);
        // qh[0]: 5. Bit für Low-Nibble (0x04) und High-Nibble (0x08)
        // des zweiten 64er-Abschnitts.
        block[16] = 0x0C;
        // Erster Byte jedes 32er-Abschnitts: Low-Nibble 1, High-Nibble 2.
        for chunk in 0..4 {
            block[48 + chunk * 32] = 0x21;
        }

        let vals = dequantize_exact(GgmlType::Q5K, &block, 256).unwrap();
        assert_eq!(vals.len(), 256);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;

        assert!(close(vals[0], 1.5), "vals[0] = {}", vals[0]); // 2*1 - 0.5*1
        assert!(close(vals[32], 5.0), "vals[32] = {}", vals[32]); // 3*2 - 0.5*2
        assert!(close(vals[64], 66.5), "vals[64] = {}", vals[64]); // 4*(1+16) - 0.5*3
        assert!(close(vals[96], 88.0), "vals[96] = {}", vals[96]); // 5*(2+16) - 0.5*4
        assert!(close(vals[128], 6.0), "vals[128] = {}", vals[128]); // 6*1 - 0.5*0
        assert!(close(vals[160], 13.5), "vals[160] = {}", vals[160]); // 7*2 - 0.5*1
        assert!(close(vals[192], 7.0), "vals[192] = {}", vals[192]); // 8*1 - 0.5*2
        assert!(close(vals[224], 16.5), "vals[224] = {}", vals[224]); // 9*2 - 0.5*3
    }

    /// Handgebauter Q3_K-Block: Skalen 33..48 (dl = 1..16) werden über die
    /// getrennt gepackten Low-4-/High-2-Bits verteilt. Geprüft werden alle
    /// vier Shifts, beide 16er-Gruppen, die 5-Bit-Maske und beide Hälften.
    #[test]
    fn q3_k_decodes_packed_scales_and_hmask_exactly() {
        let mut block = vec![0u8; 110];
        // hmask: Bit 0 für Wert 0, Bit 0 für Wert 16, Bit 7 für Wert 255.
        block[0] = 0x01;
        block[16] = 0x01;
        block[31] = 0x80;
        // 0xE4 = 0b11_10_01_00 → je Shift 0/2/4/6 die Werte 0,1,2,3.
        block[32] = 0xE4;
        // High-Gruppe von j=0: Wert 3, von j=1: Wert 0.
        block[32 + 16] = 0x03;
        // Letzter Wert: Shift 6 → 3, mit gesetztem 5. Bit.
        block[32 + 63] = 0xC0;
        // Skalen 33..48: je Byte Low-Nibble der Skala j und der Skala j+8,
        // dazu die High-2-Bits (alle 0b10) in den Bytes 8..12.
        block[96..104].copy_from_slice(&[0x91, 0xA2, 0xB3, 0xC4, 0xD5, 0xE6, 0xF7, 0x08]);
        // Skala 48 (0b11_0000) hat als einzige die High-Bits 0b11.
        block[104..108].copy_from_slice(&[0xAA, 0xAA, 0xAA, 0xEA]);
        block[108..110].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());

        let vals = dequantize_exact(GgmlType::Q3K, &block, 256).unwrap();
        assert_eq!(vals.len(), 256);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;

        assert!(close(vals[0], 0.0), "vals[0] = {}", vals[0]); // 1*(0-0)
        assert!(close(vals[16], 6.0), "vals[16] = {}", vals[16]); // 2*(3-0)
        assert!(close(vals[32], -9.0), "vals[32] = {}", vals[32]); // 3*(1-4)
        assert!(close(vals[48], -16.0), "vals[48] = {}", vals[48]); // 4*(0-4)
        assert!(close(vals[64], -10.0), "vals[64] = {}", vals[64]); // 5*(2-4)
        assert!(close(vals[80], -24.0), "vals[80] = {}", vals[80]); // 6*(0-4)
        assert!(close(vals[96], -7.0), "vals[96] = {}", vals[96]); // 7*(3-4)
        assert!(close(vals[112], -32.0), "vals[112] = {}", vals[112]); // 8*(0-4)
        assert!(close(vals[128], -36.0), "vals[128] = {}", vals[128]); // 9*(0-4)
        assert!(close(vals[255], 48.0), "vals[255] = {}", vals[255]); // 16*(3-0)
    }

    /// Handgebauter Q8_K-Block: `d` ist f32, die Gewichte sind i8, und die
    /// `bsums` hinter den Gewichten dürfen das Ergebnis nicht beeinflussen.
    #[test]
    fn q8_k_decodes_signed_weights_with_f32_scale() {
        let mut block = vec![0xFFu8; 292];
        block[0..4].copy_from_slice(&2.0f32.to_le_bytes());
        block[4..260].fill(0);
        block[4] = 1;
        block[4 + 1] = (-3i8) as u8;
        block[4 + 255] = (-128i8) as u8;

        let vals = dequantize_exact(GgmlType::Q8K, &block, 256).unwrap();
        assert_eq!(vals.len(), 256);
        assert_eq!(vals[0], 2.0);
        assert_eq!(vals[1], -6.0);
        assert_eq!(vals[255], -256.0);
        assert_eq!(vals[17], 0.0);
    }

    #[test]
    fn exact_decoder_rejects_unsupported_types() {
        let err = dequantize_exact(GgmlType::Q8_1, &[0u8; 36], 32).unwrap_err();
        assert!(err.to_string().contains("Q8_1"));
    }

    #[test]
    fn exact_decoder_rejects_short_input() {
        let err = dequantize_exact(GgmlType::Q4K, &[0u8; 8], 256).unwrap_err();
        assert!(err.to_string().contains("Rohdaten"));
    }
}
#[cfg(test)]
mod blocktests{
    use super::*;
    #[test]
    fn kein_ersatz_fuer_unbekannte_typen(){
        assert!(dequantize_preview(GgmlType::Unknown(100),&[1;32],32).is_empty());
        assert!(dequantize_preview(GgmlType::Q4K,&[0;143],256).is_empty());
    }
    #[test]
    fn nibble_reihenfolge(){
        let mut roh=[0x98;18];roh[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let v=dequantize_preview(GgmlType::Q4_0,&roh,32);
        assert_eq!(&v[..16],&[0.;16]);assert_eq!(&v[16..],&[1.;16]);
    }
    #[test]
    fn skalen_und_minima(){
        let mut b=[0x32;144];
        b[..4].copy_from_slice(&[0,60,0,60]);
        b[4..16].copy_from_slice(&[2,0,0,0,3,0,0,0,0x54,0,0,0]);
        let v=dequantize_preview(GgmlType::Q4K,&b,256);
        assert_eq!((v[0],v[128]),(1.,3.));
    }
}
