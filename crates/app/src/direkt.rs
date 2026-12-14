//! Ein separater, abbrechbarer CPU-Prozess pro Frage. Kein Netzwerkdienst.
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};

pub struct Lauf {
    rx: mpsc::Receiver<Value>,
    stop: Arc<AtomicBool>,
    start: Instant,
}
impl Drop for Lauf {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}
fn ausfuehren(auftrag: Value, stop: Arc<AtomicBool>, tx: mpsc::Sender<Value>) -> Result<()> {
    let python = std::env::var_os("GGUF_PYTHON").unwrap_or_else(|| {
        if cfg!(windows) {
            if let Some(pfad) = std::env::var_os("LOCALAPPDATA") {
                let exe = std::path::PathBuf::from(pfad)
                    .join("GGUF-Studio")
                    .join("chat")
                    .join("Scripts")
                    .join("python.exe");
                if exe.is_file() {
                    return exe.into_os_string();
                }
            }
            "python".into()
        } else {
            "python3".into()
        }
    });
    let mut cmd = Command::new(python);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let mut kind = cmd
        .args(["-I", "-u", "-c", include_str!("direkt.py")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .context("Python nicht gefunden. GGUF_PYTHON prüfen")?;
    let mut eingang = kind.stdin.take().unwrap();
    let ausgang = kind.stdout.take().unwrap();
    std::thread::spawn(move || {
        let _ = writeln!(eingang, "{auftrag}");
    });
    let leser = std::thread::spawn(move || {
        for zeile in BufReader::new(ausgang).lines().map_while(Result::ok) {
            if let Ok(wert) = serde_json::from_str(&zeile) {
                if tx.send(wert).is_err() {
                    break;
                }
            }
        }
    });
    let status = loop {
        if stop.load(Ordering::Relaxed) {
            let _ = kind.kill();
            break kind.wait()?;
        }
        if let Some(s) = kind.try_wait()? {
            break s;
        }
        std::thread::sleep(Duration::from_millis(40));
    };
    let _ = leser.join();
    anyhow::ensure!(
        status.success(),
        "CPU-Prozess beendet ({status}). Python-Installation, Modell und Speicher prüfen."
    );
    Ok(())
}
#[derive(Default)]
pub struct Dialog {
    pub frage: String,
    pub roh: bool,
    pub verlauf: Vec<Value>,
    pub meldung: String,
    pub lauf: Option<Lauf>,
}
impl Dialog {
    pub fn senden(&mut self, datei: &std::path::Path, kontext: u32, limit: u32) {
        if self.lauf.is_some() || self.frage.trim().is_empty() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        self.lauf = Some(Lauf {
            rx,
            stop: stop.clone(),
            start: Instant::now(),
        });
        self.verlauf
            .push(json!({"role":"user","content":std::mem::take(&mut self.frage)}));
        let auftrag = json!({"datei":datei,"kontext":kontext,"limit":limit,"roh":self.roh,"verlauf":self.verlauf});
        self.verlauf.push(json!({"role":"assistant","content":""}));
        self.meldung = "Öffne Gewichte …".into();
        std::thread::spawn(move || {
            if let Err(e) = ausfuehren(auftrag, stop, tx.clone()) {
                let _ = tx.send(json!({"fehler":format!("{e:#}")}));
            }
        });
    }
    pub fn abbrechen(&mut self, meldung: String) {
        self.lauf = None;
        self.verlauf.pop();
        if let Some(v) = self.verlauf.pop() {
            self.frage = v["content"].as_str().unwrap_or_default().into();
        }
        self.meldung = meldung;
    }
    pub fn aktualisieren(&mut self, ctx: &egui::Context) {
        let Some(l) = &self.lauf else { return };
        ctx.request_repaint_after(Duration::from_millis(60));
        loop {
            let v = match l.rx.try_recv() {
                Ok(v) => v,
                Err(mpsc::TryRecvError::Empty) => return,
                Err(_) => return self.abbrechen("Prozess ohne Abschluss beendet.".into()),
            };
            if let Some(e) = v["fehler"].as_str() {
                return self.abbrechen(e.into());
            }
            if v["bereit"] == true {
                self.meldung = "CPU · generiert …".into()
            }
            if let Some(t) = v["text"].as_str() {
                if let Value::String(s) = &mut self.verlauf.last_mut().unwrap()["content"] {
                    s.push_str(t)
                }
            }
            if let Some(grund) = v["ende"].as_str() {
                if self.verlauf.last().unwrap()["content"] == "" {
                    return self.abbrechen("Leere Modellantwort.".into());
                }
                self.meldung = format!(
                    "{} · {:.1} s inkl. Laden",
                    if grund == "length" {
                        "Tokenlimit"
                    } else {
                        "Fertig"
                    },
                    l.start.elapsed().as_secs_f32()
                );
                self.lauf = None;
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn abbruch_behaelt_frage() {
        let mut d = Dialog {
            verlauf: vec![
                json!({"content":"vorher"}),
                json!({"content":"Frage"}),
                json!({"content":"Teilantwort"}),
            ],
            ..Default::default()
        };
        d.abbrechen("Stopp".into());
        assert_eq!(d.frage, "Frage");
        assert_eq!(d.verlauf.len(), 1);
    }
    #[test]
    #[ignore = "Benötigt GGUF_TESTMODELL und llama-cpp-python"]
    fn echter_chat() {
        let mut d = Dialog {
            frage: "What is the capital of France?".into(),
            ..Default::default()
        };
        d.senden(
            std::path::Path::new(&std::env::var("GGUF_TESTMODELL").unwrap()),
            512,
            32,
        );
        let ctx = egui::Context::default();
        let start = Instant::now();
        while d.lauf.is_some() && start.elapsed().as_secs() < 120 {
            d.aktualisieren(&ctx);
            std::thread::sleep(Duration::from_millis(40));
        }
        println!("{} {:?}", d.meldung, d.verlauf);
        assert!(d.lauf.is_none() && d.verlauf.len() == 2 && d.verlauf[1]["content"] != "");
    }
}
