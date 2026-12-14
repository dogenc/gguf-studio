//! Abbrechbare Statistik über alle Blöcke eines Tensors.
use gguf_core::{dequant, GgufFile, TensorInfo};
use sha2::{Digest, Sha256};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    mpsc, Arc,
};

#[derive(Default)]
pub struct Ergebnis {
    pub hash: String,
    pub anzahl: u64,
    pub ungueltig: u64,
    pub mittel: f64,
    pub min: f32,
    pub max: f32,
    pub spitze: u64,
    betrag: f32,
}
impl Ergebnis {
    fn wert(&mut self, wert: f32, index: u64) {
        if !wert.is_finite() {
            self.ungueltig += 1;
            return;
        }
        if self.anzahl == 0 {
            self.min = wert;
            self.max = wert;
        }
        self.min = self.min.min(wert);
        self.max = self.max.max(wert);
        self.anzahl += 1;
        self.mittel += (wert as f64 - self.mittel) / self.anzahl as f64;
        if wert.abs() > self.betrag {
            self.betrag = wert.abs();
            self.spitze = index;
        }
    }
}
pub struct Scan {
    stop: Arc<AtomicBool>,
    stand: Arc<AtomicU64>,
    rx: mpsc::Receiver<Result<Ergebnis, String>>,
    pub ende: Option<Result<Ergebnis, String>>,
}
impl Drop for Scan {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
    }
}
fn pruefen(
    g: &GgufFile,
    t: &TensorInfo,
    stand: &AtomicU64,
    stop: &AtomicBool,
) -> Result<Ergebnis, String> {
    let mut sha = Sha256::new();
    let mut e = Ergebnis::default();
    let (n, b) = t.dtype.block_layout();
    let mut pos = 0;
    while pos < t.size_bytes {
        if stop.load(Relaxed) {
            return Err("Gestoppt".into());
        }
        let roh = g
            .tensor_bytes(t, pos, b * (16384 / n))
            .map_err(|x| x.to_string())?;
        if roh.is_empty() {
            return Err("Unvollständiger Datenbereich".into());
        }
        sha.update(roh);
        let start = pos / b as u64 * n as u64;
        let werte = dequant::dequantize_preview(
            t.dtype,
            roh,
            16384.min(t.n_elements().saturating_sub(start) as usize),
        );
        for (i, &w) in werte.iter().enumerate() {
            e.wert(w, start + i as u64)
        }
        pos += roh.len() as u64;
        stand.store(pos, Relaxed);
    }
    e.hash = format!("{:x}", sha.finalize());
    Ok(e)
}
impl Scan {
    pub fn neu(g: Arc<GgufFile>, i: usize) -> Self {
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stand = Arc::new(AtomicU64::new(0));
        let scan = Self {
            stop: stop.clone(),
            stand: stand.clone(),
            rx,
            ende: None,
        };
        std::thread::spawn(move || {
            let _ = tx.send(pruefen(&g, &g.tensors[i], &stand, &stop));
        });
        scan
    }
    pub fn fortschritt(&mut self) -> u64 {
        if self.ende.is_none() {
            self.ende = match self.rx.try_recv() {
                Ok(e) => Some(e),
                Err(mpsc::TryRecvError::Disconnected) => Some(Err("Prüfung abgebrochen".into())),
                Err(_) => None,
            };
        }
        self.stand.load(Relaxed)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spitzenwert() {
        let mut e = Ergebnis::default();
        for (i, v) in [f32::NAN, 1., -5., 4.].into_iter().enumerate() {
            e.wert(v, i as u64)
        }
        assert_eq!(
            (e.anzahl, e.ungueltig, e.spitze, e.min, e.max, e.mittel),
            (3, 1, 2, -5., 4., 0.)
        );
    }
}
