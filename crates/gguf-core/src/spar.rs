//! Dateizugriff ohne Mapping. Nur feste Lesefenster und eine Seite Tensoren.
//! Längen aus der Datei werden vor jeder Bewegung geprüft.
use crate::{dequant, GgmlType, TensorInfo};
use anyhow::{bail, ensure, Context, Result};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};
pub const FENSTER: usize = 64 * 1024;
pub const SEITE: usize = 32;
struct Leser {
    f: BufReader<File>,
    pos: u64,
    len: u64,
    alt: bool,
}
impl Leser {
    fn neu(p: &Path) -> Result<Self> {
        let f = File::open(p)?;
        let len = f.metadata()?.len();
        Ok(Self {
            f: BufReader::with_capacity(FENSTER, f),
            pos: 0,
            len,
            alt: false,
        })
    }
    fn ziel(&self, n: u64) -> Result<u64> {
        self.pos
            .checked_add(n)
            .filter(|&v| v <= self.len)
            .context("Datei unvollständig oder ungültige Länge")
    }
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        ensure!(n <= FENSTER, "Lesefenster zu groß");
        self.pos = self.ziel(n as u64)?;
        let mut b = vec![0; n];
        self.f.read_exact(&mut b)?;
        Ok(b)
    }
    fn zahl(&mut self, n: usize) -> Result<u64> {
        self.pos = self.ziel(n as u64)?;
        let mut b = [0; 8];
        self.f.read_exact(&mut b[..n])?;
        Ok(u64::from_le_bytes(b))
    }
    fn anzahl(&mut self) -> Result<u64> {
        self.zahl(if self.alt { 4 } else { 8 })
    }
    fn weiter(&mut self, n: u64) -> Result<()> {
        self.pos = self.ziel(n)?;
        if n > 0 {
            self.f.seek_relative(n.try_into()?)?;
        }
        Ok(())
    }
    fn text(&mut self, limit: u64) -> Result<String> {
        let n = self.anzahl()?;
        let mut s = String::from_utf8_lossy(&self.bytes(n.min(limit) as usize)?).into_owned();
        if n > limit {
            self.weiter(n - limit)?;
            if limit > 0 {
                s.push('…')
            }
        }
        Ok(s)
    }
    fn wert(&mut self, typ: u64, tiefe: u8, zeigen: bool) -> Result<String> {
        ensure!(tiefe < 16, "Zu viele verschachtelte Listen");
        if typ == 8 {
            return self.text(if zeigen { 384 } else { 0 });
        }
        if typ == 9 {
            let art = self.zahl(4)?;
            let n = self.anzahl()?;
            if let Some(b) = breite(art) {
                self.weiter(n.checked_mul(b).context("Überlange Liste")?)?;
            } else {
                ensure!(
                    matches!(art, 8 | 9) && n <= self.len / 4,
                    "Unbekannter Listentyp oder ungültige Länge"
                );
                for _ in 0..n {
                    self.wert(art, tiefe + 1, false)?;
                }
            }
            return Ok(n.to_string());
        }
        let b = breite(typ).context("Unbekannter GGUF-Metadatentyp")?;
        let v = self.zahl(b as usize)?;
        Ok(if zeigen { v.to_string() } else { String::new() })
    }
    fn tensor(&mut self) -> Result<TensorInfo> {
        let name = self.text(256)?;
        let dim = self.zahl(4)?;
        ensure!((1..=4).contains(&dim), "Ungültige Dimension in {name}");
        let mut shape = Vec::new();
        let mut n = 1u64;
        for _ in 0..dim {
            let w = self.anzahl()?;
            n = n
                .checked_mul(w)
                .filter(|&v| v > 0)
                .context("Ungültige Tensorgröße")?;
            shape.push(w)
        }
        let dtype = GgmlType::from_u32(self.zahl(4)? as u32);
        let offset = self.zahl(8)?;
        let (bn, bb) = dtype.block_layout();
        let size_bytes = if matches!(dtype, GgmlType::Unknown(_)) {
            0
        } else {
            n.div_ceil(bn as u64)
                .checked_mul(bb as u64)
                .context("Tensor zu groß")?
        };
        Ok(TensorInfo {
            name,
            shape,
            dtype,
            offset,
            size_bytes,
        })
    }
}
fn breite(t: u64) -> Option<u64> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

#[derive(Debug)]
pub struct Profil {
    pub pfad: PathBuf,
    pub groesse: u64,
    pub version: u64,
    pub anzahl: u64,
    pub felder: u64,
    pub parameter: u64,
    pub daten: u64,
    pub formate: BTreeMap<String, u64>,
    pub roh: u64,
    pub info: BTreeMap<String, String>,
    pub vorlage: bool,
    pub seite: Vec<TensorInfo>,
    tabelle: u64,
}
impl Profil {
    pub fn lesen(p: &Path) -> Result<Self> {
        let mut r = Leser::neu(p)?;
        let magic = r.bytes(4)?;
        if magic == b"FUGG" {
            bail!("Big-Endian-GGUF erkannt. Nur Rohansicht verfügbar.")
        }
        ensure!(magic == b"GGUF", "Keine GGUF-Kennung am Dateianfang");
        let version = r.zahl(4)?;
        ensure!(
            (1..=3).contains(&version),
            "GGUF-Version {version} ist unbekannt"
        );
        r.alt = version == 1;
        let anzahl = r.anzahl()?;
        let felder = r.anzahl()?;
        let mut info = BTreeMap::new();
        let mut vorlage = false;
        for _ in 0..felder {
            let k = r.text(256)?;
            let typ = r.zahl(4)?;
            let kurz = k.rsplit('.').next().unwrap_or("");
            let zeigen = matches!(
                k.as_str(),
                "general.name"
                    | "general.architecture"
                    | "general.alignment"
                    | "general.author"
                    | "general.license"
                    | "general.description"
                    | "general.finetune"
                    | "general.type"
                    | "general.size_label"
                    | "split.count"
                    | "split.no"
                    | "tokenizer.ggml.tokens"
                    | "tokenizer.ggml.model"
                    | "tokenizer.chat_template"
            ) || matches!(
                kurz,
                "block_count"
                    | "context_length"
                    | "embedding_length"
                    | "head_count"
                    | "head_count_kv"
                    | "expert_count"
                    | "key_length"
                    | "value_length"
            );
            let wert = r.wert(typ, 0, zeigen)?;
            if k == "tokenizer.chat_template" {
                vorlage = typ == 8 && !wert.trim().is_empty();
            }
            if zeigen && info.len() < 64 {
                info.insert(k, wert);
            }
        }
        let tabelle = r.pos;
        let mut formate = BTreeMap::new();
        let mut seite = Vec::new();
        let (mut parameter, mut roh, mut ende) = (0u64, 0, 0);
        for _ in 0..anzahl {
            let t = r.tensor()?;
            parameter = parameter
                .checked_add(t.n_elements())
                .context("Überlauf der Parameterzahl")?;
            ende = ende.max(
                t.offset
                    .checked_add(t.size_bytes.max(1))
                    .context("Ungültige Tensoradresse")?,
            );
            if !dequant::has_exact_decoder(t.dtype) {
                roh += 1
            }
            let art = if matches!(t.dtype, GgmlType::Unknown(_)) {
                "Unbekannt".into()
            } else {
                format!("{:?}", t.dtype)
            };
            *formate.entry(art).or_default() += t.n_elements();
            if seite.len() < SEITE {
                seite.push(t)
            }
        }
        let a = info
            .get("general.alignment")
            .map(|s| s.parse::<u64>())
            .transpose()?
            .unwrap_or(32);
        ensure!(
            a.is_power_of_two() && a <= 1 << 30,
            "Ungültige Blockausrichtung"
        );
        let daten = r.pos.div_ceil(a) * a;
        ensure!(
            ende <= r.len.saturating_sub(daten),
            "Gewichtsbereich unvollständig. Dateigröße und Download prüfen."
        );
        Ok(Self {
            pfad: p.to_owned(),
            groesse: r.len,
            version,
            anzahl,
            felder,
            parameter,
            daten,
            formate,
            roh,
            info,
            vorlage,
            seite,
            tabelle,
        })
    }
    pub fn seite(&self, start: u64, filter: &str) -> Result<(Vec<TensorInfo>, u64)> {
        let mut r = Leser::neu(&self.pfad)?;
        r.alt = self.version == 1;
        r.weiter(self.tabelle)?;
        let filter = filter.to_lowercase();
        let mut v = vec![];
        let mut n = 0;
        for _ in 0..self.anzahl {
            let t = r.tensor()?;
            if !filter.is_empty() && !t.name.to_lowercase().contains(&filter) {
                continue;
            }
            if n >= start && v.len() < SEITE {
                v.push(t)
            }
            n += 1;
        }
        Ok((v, n))
    }
    pub fn ausschnitt(&self, t: &TensorInfo, i: u64) -> Result<(u64, Vec<u8>, Vec<f32>)> {
        let (n, b) = t.dtype.block_layout();
        let rel = if t.size_bytes == 0 {
            0
        } else {
            ensure!(i < t.n_elements(), "Index außerhalb des Tensors");
            i / n as u64 * b as u64
        };
        let pos = self
            .daten
            .checked_add(t.offset)
            .and_then(|v| v.checked_add(rel))
            .context("Ungültige Adresse")?;
        let bytes = roh(&self.pfad, pos, if t.size_bytes == 0 { 1 } else { b })?;
        let v = if dequant::has_exact_decoder(t.dtype) {
            dequant::dequantize_exact(t.dtype, &bytes, n)?
        } else {
            vec![]
        };
        Ok((pos, bytes, v))
    }
    pub fn text(&self, key: &str) -> &str {
        self.info
            .get(key)
            .map(|s| s.as_str())
            .unwrap_or("nicht angegeben")
    }
    pub fn bericht(&self) -> String {
        let mut s=format!("GGUF Studio · Analyse der Einzeldatei {}\nGGUF v{} · {} Byte · {} Tensoren · {} Parameter\n{} Metadatenfelder · ab Byte {} liegen die Gewichte\n{} Tensoren ohne numerischen Decoder\n",self.pfad.file_name().unwrap_or_default().to_string_lossy(),self.version,self.groesse,self.anzahl,self.parameter,self.felder,self.daten,self.roh);
        for (k, v) in &self.formate {
            s += &format!("{k} · {v} Werte\n")
        }
        for (k, v) in &self.info {
            s += &format!("{k} = {}\n", v.escape_debug())
        }
        s+="\nGekürzte Auswahl der Metadaten. Die Modellbezeichnung belegt kein bestimmtes Antwortverhalten. Keine Gewichte ausgeführt.\n";
        s
    }
}
pub fn roh(p: &Path, pos: u64, n: usize) -> Result<Vec<u8>> {
    let mut f = File::open(p)?;
    let len = f.metadata()?.len();
    ensure!(pos <= len && n <= FENSTER, "Ungültiges Dateifenster");
    f.seek(SeekFrom::Start(pos))?;
    let mut b = vec![0; (len - pos).min(n as u64) as usize];
    f.read_exact(&mut b)?;
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    struct Datei(PathBuf);
    impl Drop for Datei {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    fn beispiel(name: &str, typ: u32) -> Datei {
        let d =
            Datei(std::env::temp_dir().join(format!("studio-test-{}-{name}", std::process::id())));
        let mut f = File::create_new(&d.0).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        for n in [33u64, 1, 1] {
            f.write_all(&n.to_le_bytes()).unwrap()
        }
        f.write_all(b"A").unwrap();
        f.write_all(&9u32.to_le_bytes()).unwrap();
        f.write_all(&0u32.to_le_bytes()).unwrap();
        f.write_all(&1000000u64.to_le_bytes()).unwrap();
        f.seek(SeekFrom::Current(1000000)).unwrap();
        for i in 0..33u64 {
            let key = format!("blk.{i}");
            f.write_all(&(key.len() as u64).to_le_bytes()).unwrap();
            f.write_all(key.as_bytes()).unwrap();
            f.write_all(&1u32.to_le_bytes()).unwrap();
            f.write_all(&1u64.to_le_bytes()).unwrap();
            f.write_all(&typ.to_le_bytes()).unwrap();
            f.write_all(&(i * 32).to_le_bytes()).unwrap();
        }
        let start = f.stream_position().unwrap().div_ceil(32) * 32;
        f.seek(SeekFrom::Start(start + 32 * 32)).unwrap();
        f.write_all(&5.75f32.to_le_bytes()).unwrap();
        d
    }
    #[test]
    fn seiten_und_originalwert() {
        let d = beispiel("seite", 0);
        let p = Profil::lesen(&d.0).unwrap();
        assert_eq!(p.seite.len(), 32);
        let (v, n) = p.seite(32, "").unwrap();
        assert_eq!((v.len(), n), (1, 33));
        assert_eq!(p.ausschnitt(&v[0], 0).unwrap().2, [5.75]);
        assert!(p.ausschnitt(&v[0], 1).is_err());
        assert_eq!(p.seite(0, "BLK.3").unwrap().1, 4);
        assert!(roh(&d.0, 0, FENSTER + 1).is_err());
    }
    #[test]
    fn unbekannte_quantisierung_bleibt_lesbar() {
        let d = beispiel("fremd", 956);
        let p = Profil::lesen(&d.0).unwrap();
        assert_eq!(p.roh, 33);
        assert!(p.ausschnitt(&p.seite[0], 0).unwrap().2.is_empty());
    }
    #[test]
    fn fehlt_ein_byte() {
        let d = beispiel("kurz", 0);
        let f = File::options().write(true).open(&d.0).unwrap();
        f.set_len(f.metadata().unwrap().len() - 1).unwrap();
        assert!(Profil::lesen(&d.0).is_err());
    }
    #[test]
    fn falsche_kennung() {
        let d = beispiel("magic", 0);
        File::options()
            .write(true)
            .open(&d.0)
            .unwrap()
            .write_all(b"TEST")
            .unwrap();
        assert!(Profil::lesen(&d.0).is_err());
        assert_eq!(roh(&d.0, 0, 4).unwrap(), b"TEST");
    }
}
