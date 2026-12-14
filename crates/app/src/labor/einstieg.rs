//! Einsteigeransicht mit begrenztem Speicher für die Modellanalyse.
use super::*;
use gguf_core::spar::{roh, Profil, SEITE};
use std::{
    path::PathBuf,
    sync::{mpsc, Arc},
};
type Probe = (u64, Vec<u8>, Vec<f32>);
enum Ergebnis {
    Profil(Profil),
    Seite(Vec<TensorInfo>, u64, u64),
}
#[derive(Default)]
pub struct Einstieg {
    pub pfad: Option<PathBuf>,
    pub profil: Option<Arc<Profil>>,
    pub laden: bool,
    pub details: bool,
    rx: Option<mpsc::Receiver<anyhow::Result<Ergebnis>>>,
    pub tab: usize,
    seite: Vec<TensorInfo>,
    start: u64,
    anzahl: u64,
    wahl: usize,
    suche: String,
    filter: String,
    index: u64,
    probe: Option<Probe>,
    fehler: String,
    roh_pos: u64,
    roh: Vec<u8>,
    pub info: String,
}
impl Einstieg {
    pub fn oeffnen(pfad: PathBuf) -> Self {
        let mut s = Self {
            pfad: Some(pfad.clone()),
            ..Default::default()
        };
        s.job(move || Ok(Ergebnis::Profil(Profil::lesen(&pfad)?)));
        s
    }
    fn job(&mut self, arbeit: impl FnOnce() -> anyhow::Result<Ergebnis> + Send + 'static) {
        let (tx, rx) = mpsc::channel();
        self.laden = true;
        self.rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(arbeit());
        });
    }
    fn blatt(&mut self, p: Arc<Profil>, start: u64) {
        if self.laden {
            return;
        }
        let filter = self.filter.clone();
        self.job(move || {
            let (v, n) = p.seite(start, &filter)?;
            Ok(Ergebnis::Seite(v, n, start))
        });
    }
    pub fn poll(&mut self, ctx: &egui::Context, status: &mut String) {
        let Some(rx) = &self.rx else { return };
        let res = match rx.try_recv() {
            Ok(v) => v,
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(40));
                return;
            }
            Err(_) => Err(anyhow::anyhow!("Leser beendet")),
        };
        self.laden = false;
        self.rx = None;
        match res {
            Ok(Ergebnis::Profil(p)) => {
                self.anzahl = p.anzahl;
                self.seite = p.seite.clone();
                self.profil = Some(Arc::new(p));
                *status = "Verzeichnis gelesen".into();
            }
            Ok(Ergebnis::Seite(v, n, start)) => {
                self.seite = v;
                self.anzahl = n;
                self.start = start;
                self.wahl = 0;
                self.index = 0;
                self.probe = None;
            }
            Err(e) => {
                self.fehler = e.to_string();
                self.roh_lesen();
                *status = "Datei prüfen".into();
            }
        }
    }
    fn roh_lesen(&mut self) {
        if let Some(p) = &self.pfad {
            match roh(p, self.roh_pos, 256) {
                Ok(v) => self.roh = v,
                Err(e) => {
                    self.roh.clear();
                    self.info = e.to_string()
                }
            }
        }
    }
}
pub(super) fn kv(p: &Profil, n: u32) -> Option<u64> {
    let a = p.text("general.architecture");
    if !matches!(a, "llama" | "qwen2" | "mistral" | "qwen3") {
        return None;
    }
    let feld = |k: &str| p.info.get(&format!("{a}.{k}"))?.parse::<u64>().ok();
    let heads = feld("attention.head_count")?;
    let breite = feld("embedding_length")?.checked_div(heads)?;
    let summe = feld("attention.key_length")
        .unwrap_or(breite)
        .checked_add(feld("attention.value_length").unwrap_or(breite))?;
    [
        2,
        n as u64,
        feld("block_count")?,
        feld("attention.head_count_kv").unwrap_or(heads),
        summe,
    ]
    .into_iter()
    .try_fold(1u64, u64::checked_mul)
}
fn zahl(n: u64) -> String {
    let mut t = n.to_string();
    let len = t.len();
    for i in (1..len).rev().filter(|i| (len - i).is_multiple_of(3)) {
        t.insert(i, '.')
    }
    t
}
fn kontext(p: &Profil, k: &str) -> String {
    p.info
        .get(&format!("{}.{k}", p.text("general.architecture")))
        .and_then(|v| v.parse().ok())
        .map(zahl)
        .unwrap_or_else(|| "unbekannt".into())
}
fn gruppe(name: &str) -> &'static str {
    if name.contains("token_embd") {
        "Hier bekommt jeder Textbaustein eine Reihe von Zahlen. Sie ist der Ausgangspunkt für die weiteren Rechenschritte."
    } else if name.contains("norm") {
        "Die Normalisierung hält die Größenordnung der Zahlen bei der Verarbeitung stabil."
    } else if name.contains("attn_q") {
        "Die Suchanfrage der Aufmerksamkeit. Diese Matrix berechnet, welche Informationen für die aktuelle Stelle wichtig sein könnten."
    } else if name.contains("attn_k") {
        "Diese Matrix erzeugt Schlüssel. Das Modell vergleicht sie mit einer Suchanfrage, um passende Textstellen zu gewichten."
    } else if name.contains("attn_v") {
        "Diese Matrix liefert die Inhalte, die je nach Aufmerksamkeit unterschiedlich stark in das Ergebnis einfließen."
    } else if name.contains("attn") {
        "Aufmerksamkeit verbindet Informationen aus verschiedenen Stellen des Textes."
    } else if name.contains("ffn") {
        "Ein Rechenschritt innerhalb einer Schicht. Er kombiniert und verändert Merkmale der aktuellen Textstelle."
    } else if name.contains("output") {
        "Die Ausgabeprojektion berechnet Punktwerte für mögliche nächste Textbausteine."
    } else {
        "Die genaue Aufgabe hängt von der Modellarchitektur ab. Der Name allein reicht hier für eine verlässliche Zuordnung nicht aus."
    }
}
fn titel(ui: &mut Ui, t: &str) {
    ui.label(R::new(t).size(20.).strong());
}
fn zeile(ui: &mut Ui, t: &str, w: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.label(R::new(t).color(LEISE));
        ui.label(w);
    });
}
fn aufbau(ui: &mut Ui, p: &Profil) {
    rubrik(ui, "01    MODELLSTECKBRIEF");
    titel(ui, "Was steckt in dieser Datei?");
    let a = p.text("general.architecture");
    ui.label(format!("Die Datei nennt die Architektur „{a}“. Sie beschreibt, wie die Rechenschritte aufgebaut sind. Ein Parameter ist eine einzelne gespeicherte Zahl. Zusammen bestimmen diese Zahlen, wie das Modell Eingaben verarbeitet."));
    zeile(ui, "Schichten", &kontext(p, "block_count"));
    zeile(
        ui,
        "Kontext laut Datei",
        &format!("{} Token", kontext(p, "context_length")),
    );
    zeile(
        ui,
        "Wortschatz",
        &format!("{} Einträge", p.text("tokenizer.ggml.tokens")),
    );
    zeile(ui, "Lizenz laut Datei", p.text("general.license"));
    ui.separator();
    titel(ui, "Wie stark sind die Zahlen komprimiert?");
    ui.label("Q4 bedeutet ungefähr vier Bit pro Gewicht. Eine Datei kombiniert oft mehrere Formate. Die Balken zeigen den Anteil an den gespeicherten Werten.");
    let palette = [
        MINT,
        BLAU,
        C::from_rgb(174, 151, 248),
        GOLD,
        C::from_rgb(106, 202, 229),
    ];
    let mut gruppen: Vec<_> = p.formate.iter().collect();
    gruppen.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    for (i, (art, &n)) in gruppen.iter().enumerate() {
        let anteil = n as f32 / p.parameter.max(1) as f32;
        ui.horizontal(|ui| {
            ui.add_sized(
                [72., 18.],
                egui::Label::new(R::new(art.as_str()).monospace()),
            );
            let (r, _) = ui.allocate_exact_size(
                vec2((ui.available_width() - 88.).max(40.), 9.),
                egui::Sense::hover(),
            );
            ui.painter().rect_filled(r, 3., C::from_rgb(38, 52, 70));
            ui.painter().rect_filled(
                egui::Rect::from_min_size(r.min, vec2((r.width() * anteil).max(1.), 9.)),
                3.,
                palette[i % 5],
            );
            ui.monospace(format!("{:.2} %", anteil * 100.));
        })
        .response
        .on_hover_text(format!("{} Parameter", zahl(n)));
    }
    ui.label(format!(
        "Für {} von {} Tensoren sind Zahlenwerte lesbar. Ein Tensor ist eine Gruppe von Gewichten.",
        zahl(p.anzahl - p.roh),
        zahl(p.anzahl)
    ));
}
fn verhalten(ui: &mut Ui, p: &Profil) {
    rubrik(ui, "03    VERHALTEN UND HERKUNFT");
    titel(ui, "Ist das Modell „uncensored“?");
    let mut hinweise = vec![];
    for k in [
        "general.name",
        "general.finetune",
        "general.description",
        "Dateiname",
    ] {
        let text = if k == "Dateiname" {
            p.pfad
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
        } else {
            p.text(k).to_string()
        };
        if ["uncensored", "unfiltered", "abliterat", "unzensiert"]
            .iter()
            .any(|w| text.to_lowercase().contains(w))
        {
            hinweise.push(k)
        }
    }
    if hinweise.is_empty() {
        ui.label("In den geprüften Bezeichnungen fehlt ein entsprechender Hinweis.");
    } else {
        ui.colored_label(GOLD, format!("Hinweis gefunden in {}", hinweise.join(", ")));
    }
    ui.label("Der Name ist keine Garantie. Trainingsdaten, Chatvorlage und die verwendete App können Antworten beeinflussen. Auch ein einzelner Test sagt nur etwas über diese konkrete Frage aus.");
    ui.collapsing("Chatvorlage ansehen",|ui|{
        ui.label("Die Vorlage ordnet Rollen wie Nutzer und Assistent an. Hier siehst du den Anfang aus der Datei.");
        ui.monospace(p.text("tokenizer.chat_template"));
    });
}
fn speicher(ui: &mut Ui, p: &Profil, s: &mut AppState) {
    rubrik(ui, "02    SPEICHER");
    titel(ui, "Was braucht mein PC?");
    ui.label("Die Analyse liest das Verzeichnis in Fenstern bis 64 KiB. Große Listen werden übersprungen. Erst bei deiner Auswahl liest Studio einen Gewichtsblock.");
    zeile(
        ui,
        "RAM verfügbar",
        &s.available_ram
            .map(human_bytes)
            .unwrap_or_else(|| "unbekannt".into()),
    );
    zeile(ui, "GPU-Speicher für Gewichte", "0 Byte in der Analyse");
    if let Some(w) = kv(p, s.labor.kontext) {
        zeile(
            ui,
            "Geschätzter Chat-Zwischenspeicher",
            &format!("{} bei {} Token", human_bytes(w), s.labor.kontext),
        );
    }
    if s.available_ram.is_some_and(|r| p.groesse > r) {
        ui.colored_label(GOLD,"Die Datei ist größer als der freie RAM. Du kannst sie abschnittsweise lesen. Der Chat kann sehr langsam sein oder scheitern.");
    } else {
        ui.label("Erst der Chat führt das Modell aus. Er braucht zusätzlich Arbeitsspeicher für Gewichtsseiten und Berechnungen.");
    }
    ui.collapsing("Warum gibt es keine feste 8B-Grenze?",|ui|{
        ui.label("8B bedeutet acht Milliarden Parameter. Mit genau vier Bit je Zahl wären das rund vier GB, mit 16 Bit rund 16 GB. Hinzu kommen Skalen und weitere Daten. Bei der Analyse zählt vor allem, wie viele Werte gleichzeitig gelesen werden.");
    });
}
fn daten(ui: &mut Ui, p: &Profil, e: &mut Einstieg) {
    ui.horizontal_wrapped(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut e.suche)
                .hint_text("Name oder Schicht, z. B. blk.2.")
                .desired_width(255.),
        );
        if ui.button("Suchen").clicked() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            e.filter = e.suche.trim().to_owned();
            e.blatt(e.profil.clone().unwrap(), 0);
        }
        if ui.button("Alle").clicked() {
            e.suche.clear();
            e.filter.clear();
            e.blatt(e.profil.clone().unwrap(), 0);
        }
    });
    let lang = SEITE as u64;
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(e.start > 0, egui::Button::new("Zurück"))
            .clicked()
        {
            e.blatt(e.profil.clone().unwrap(), e.start.saturating_sub(lang));
        }
        ui.label(format!(
            "Seite {} / {}   ·   {} Treffer",
            e.start / lang + 1,
            e.anzahl.div_ceil(lang).max(1),
            e.anzahl
        ));
        if ui
            .add_enabled(e.start + lang < e.anzahl, egui::Button::new("Weiter"))
            .clicked()
        {
            e.blatt(e.profil.clone().unwrap(), e.start + lang);
        }
        if ui.button("Letzte").clicked() {
            e.blatt(
                e.profil.clone().unwrap(),
                e.anzahl.saturating_sub(1) / lang * lang,
            );
        }
    });
    if e.seite.is_empty() {
        ui.label("Keine passenden Einträge. Versuche ein kürzeres Suchwort.");
        return;
    }
    egui::ScrollArea::vertical()
        .id_salt("klein")
        .max_height(155.)
        .show(ui, |ui| {
            for (i, t) in e.seite.iter().enumerate() {
                if ui
                    .selectable_label(
                        i == e.wahl,
                        R::new(format!("{:?}    {}", t.dtype, t.name)).monospace(),
                    )
                    .clicked()
                {
                    e.wahl = i;
                    e.index = 0;
                    e.probe = None;
                }
            }
        });
    let t = &e.seite[e.wahl];
    ui.separator();
    titel(ui, &t.name);
    ui.label(gruppe(&t.name));
    zeile(
        ui,
        "Form",
        &format!("{:?}   ·   {} Werte", t.shape, zahl(t.n_elements())),
    );
    let vorher = e.index;
    let (n, _) = t.dtype.block_layout();
    if t.size_bytes > 0 {
        ui.horizontal_wrapped(|ui| {
            ui.label("Nummer ab 0");
            ui.add(egui::DragValue::new(&mut e.index).range(0..=t.n_elements() - 1));
            if ui.button("− Block").clicked() {
                e.index = e.index.saturating_sub(n as u64)
            }
            if ui.button("+ Block").clicked() {
                e.index = e.index.saturating_add(n as u64).min(t.n_elements() - 1)
            }
            if ui.button("Letzter Wert").clicked() {
                e.index = t.n_elements() - 1
            }
        });
    }
    if vorher != e.index || e.probe.is_none() {
        e.probe = match p.ausschnitt(t, e.index) {
            Ok(v) => Some(v),
            Err(err) => {
                ui.label(err.to_string());
                None
            }
        };
    }
    if let Some((pos, b, v)) = &e.probe {
        let i = e.index as usize % n;
        if !v.is_empty() {
            ui.monospace(format!(
                "Gewicht {:+.7}   ·   {} Byte ab 0x{pos:X}",
                v[i],
                b.len()
            ));
            if let Some(k) = muster(ui, v, i) {
                e.index = (e.index - i as u64 + k as u64).min(t.n_elements() - 1)
            }
            ui.label("Jeder Balken steht für einen Wert. Türkis ist positiv, Blau negativ und Gold markiert deine Auswahl. Eine einzelne Zahl verrät keine gespeicherte Antwort.");
        } else {
            ui.label("Für diesen Typ gibt es keinen Decoder. Sichtbar sind die Originalbytes am Blockanfang.");
        }
        ui.collapsing("Originalbytes", |ui| {
            ui.monospace(format!("{b:02X?}"));
        });
    }
}
fn zwei(ui: &mut Ui, f: impl FnOnce(&mut Ui), g: impl FnOnce(&mut Ui)) {
    if ui.available_width() > 955. {
        ui.columns(2, |c| {
            karte(&mut c[0], f);
            karte(&mut c[1], g)
        });
    } else {
        karte(ui, f);
        karte(ui, g);
    }
}
pub fn zeigen(ui: &mut Ui, s: &mut AppState) {
    egui::ScrollArea::vertical().id_salt("einfach").show(ui,|ui|{
        if s.einstieg.laden{ui.spinner();ui.label("Modellverzeichnis wird gelesen …");return}
        let Some(p)=s.einstieg.profil.clone() else{
            let e=&mut s.einstieg;
            titel(ui,"Datei konnte nicht vollständig gelesen werden");
            ui.colored_label(GOLD,&e.fehler);
            ui.label("Prüfe, ob der Download vollständig ist. Du kannst die Originalbytes trotzdem abschnittsweise ansehen.");
            ui.horizontal_wrapped(|ui|{
                ui.add(egui::DragValue::new(&mut e.roh_pos));
                if ui.button("Lesen").clicked(){e.roh_lesen()}
                if ui.button("Nächste 256 Byte").clicked(){e.roh_pos=e.roh_pos.saturating_add(256);e.roh_lesen();}
            });
            for b in e.roh.chunks(16){ui.monospace(format!("{b:02X?}"));}
            ui.label(&e.info);
            if aktion(ui,"Andere Datei öffnen"){s.open_file_dialog()}
            return
        };
        karte(ui,|ui|{
            rubrik(ui,"DGKN@LABS    /    GGUF STUDIO     +     LOKALE ANALYSE");
            ui.label(R::new(p.pfad.file_name().unwrap_or_default().to_string_lossy()).size(24.).strong()).on_hover_text(p.pfad.display().to_string());
            ui.horizontal_wrapped(|ui|{
                wert(ui,"DATEIGRÖSSE",human_bytes(p.groesse));
                wert(ui,"PARAMETER",zahl(p.parameter));
                wert(ui,"TENSOREN",zahl(p.anzahl));
                wert(ui,"LESEFENSTER","64 KiB".into());
                wert(ui,"FORMAT",format!("GGUF v{}",p.version));
            });
            if p.info.get("split.count").and_then(|s|s.parse::<u64>().ok()).is_some_and(|n|n>1){
                ui.colored_label(GOLD,"Teilmodell · Zahlen gelten nur für diese Datei. Für den Chat alle Teile im selben Ordner ablegen und den ersten öffnen.");
            }
        });
        ui.horizontal_wrapped(|ui|{
            for (i,t) in ["Überblick","Gewichte ansehen","Chat testen"].iter().enumerate(){ui.selectable_value(&mut s.einstieg.tab,i,*t);}
            ui.separator();
            if ui.button("Bericht kopieren").clicked(){ui.ctx().copy_text(p.bericht());s.einstieg.info="Bericht kopiert".into();}
            if ui.button("Gewichtslabor").on_hover_text("Erweitert · lädt alle Metadaten und den Tensorindex in den RAM").clicked(){
                if s.gguf.is_some(){s.einstieg.details=true}else{s.details(p.pfad.clone());}
            }
            if ui.button("Andere Datei").clicked(){s.open_file_dialog();return}
            ui.label(&s.einstieg.info);
        });
        if s.einstieg.profil.is_none(){return}
        match s.einstieg.tab{
            0=>zwei(ui,|ui|aufbau(ui,&p),|ui|{speicher(ui,&p,s);ui.separator();verhalten(ui,&p);}),
            1=>karte(ui,|ui|daten(ui,&p,&mut s.einstieg)),
            _=>zwei(ui,|ui|{
                rubrik(ui,"01    VOR DEM ERSTEN TEST");
                titel(ui,"Was passiert beim Senden?");
                ui.label("Studio startet einen lokalen CPU-Prozess für die geöffnete Datei. Er benötigt Python und llama-cpp-python. Erst beim Senden werden die Gewichte zur Textberechnung verwendet.");
                zeile(ui,"Chatvorlage",if p.vorlage{"vorhanden"}else{"fehlt · Textfortsetzung wählen"});
                ui.label("Der Kontext begrenzt, wie viel Text zugleich verarbeitet wird. Ein Token ist ein Wort oder Wortteil. Starte mit 512 Token. Wenn der Verlauf zu lang wird, wähle „Neuer Test“.");
                ui.label("Die Angabe zum KV-Cache schätzt nur den Speicher für bereits verarbeitete Textbausteine.");
                ui.separator();verhalten(ui,&p);
            },|ui|chat(ui,s,&p.pfad)),
        }
        if s.status.starts_with("Fehler:"){ui.colored_label(GOLD,&s.status);}
    });
}
