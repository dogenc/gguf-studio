//! Direkter Weg von einem Tensor über den Quantblock zum einzelnen Gewicht.
use crate::{direkt::Dialog, panels::human_bytes, state::AppState};
use egui::{pos2, vec2, Color32 as C, RichText as R, Stroke, Ui};
use gguf_core::{dequant, GgufFile, TensorInfo};
const MINT: C = C::from_rgb(89, 232, 198);
const BLAU: C = C::from_rgb(108, 167, 255);
const GOLD: C = C::from_rgb(250, 193, 101);
const LEISE: C = C::from_rgb(145, 164, 188);
const FLAECHE: C = C::from_rgb(17, 26, 39);

pub struct Labor {
    pub dialog: Dialog,
    index: u64,
    kontext: u32,
    limit: u32,
    filter: String,
    zuletzt: Option<usize>,
    scan: Option<crate::scan::Scan>,
}
impl Labor {
    pub fn beschaeftigt(&self) -> bool {
        self.dialog.lauf.is_some() || self.scan.as_ref().is_some_and(|s| s.ende.is_none())
    }
    pub fn aktualisieren(&mut self, ctx: &egui::Context) {
        self.dialog.aktualisieren(ctx);
        if let Some(scan) = &mut self.scan {
            scan.fortschritt();
            if scan.ende.is_none() {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
        }
    }
}
impl Default for Labor {
    fn default() -> Self {
        Self {
            dialog: Dialog::default(),
            index: 0,
            kontext: 512,
            limit: 64,
            filter: String::new(),
            zuletzt: None,
            scan: None,
        }
    }
}
pub fn design(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = C::from_rgb(9, 15, 24);
    v.window_fill = FLAECHE;
    v.extreme_bg_color = C::from_rgb(6, 11, 19);
    v.selection.bg_fill = C::from_rgb(21, 83, 83);
    v.selection.stroke = Stroke::new(1.0_f32, MINT);
    v.widgets.inactive.bg_fill = C::from_rgb(32, 47, 65);
    v.widgets.inactive.weak_bg_fill = v.widgets.inactive.bg_fill;
    v.widgets.hovered.bg_fill = C::from_rgb(28, 78, 87);
    v.widgets.hovered.weak_bg_fill = v.widgets.hovered.bg_fill;
    v.override_text_color = Some(C::from_rgb(215, 228, 242));
    ctx.set_visuals(v);
    ctx.style_mut(|s| {
        s.spacing.button_padding = vec2(10., 6.);
        s.spacing.item_spacing = vec2(8., 7.);
    });
}
fn rubrik(ui: &mut Ui, t: &str) {
    ui.label(R::new(t).monospace().size(12.).color(MINT));
}
fn karte(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    egui::Frame::none()
        .fill(if ui.visuals().dark_mode {
            FLAECHE
        } else {
            C::from_gray(237)
        })
        .rounding(10.)
        .inner_margin(16.)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            f(ui);
        });
}
fn wert(ui: &mut Ui, t: &str, w: String) {
    ui.vertical(|ui| {
        ui.set_min_width(108.);
        ui.label(R::new(t).color(LEISE).monospace());
        ui.label(R::new(w).size(19.).strong());
    });
}
fn aktion(ui: &mut Ui, t: &str) -> bool {
    ui.add(
        egui::Button::new(R::new(t).color(C::from_rgb(8, 27, 34)).strong())
            .fill(MINT)
            .rounding(6.),
    )
    .clicked()
}
mod einstieg;
pub use einstieg::Einstieg;
fn block(g: &GgufFile, t: &TensorInfo, i: u64) -> Option<(u64, usize, Vec<f32>)> {
    if i >= t.n_elements() || matches!(t.dtype, gguf_core::GgmlType::Unknown(_)) {
        return None;
    }
    let (n, b) = t.dtype.block_layout();
    let start = i / (n as u64) * b as u64;
    let roh = g.tensor_bytes(t, start, b).ok()?;
    let v = dequant::dequantize_preview(t.dtype, roh, n);
    (v.len() == n).then_some((g.data_offset + t.offset + start, (i % n as u64) as usize, v))
}
fn muster(ui: &mut Ui, werte: &[f32], wahl: usize) -> Option<usize> {
    let (r, antwort) =
        ui.allocate_exact_size(vec2(ui.available_width(), 136.), egui::Sense::click());
    let p = ui.painter();
    p.rect_filled(r, 6., C::from_rgb(7, 15, 25));
    let mitte = r.center().y;
    let max = werte
        .iter()
        .filter(|v| v.is_finite())
        .fold(1e-12f32, |a, v| a.max(v.abs()));
    let dx = r.width() / werte.len() as f32;
    for i in -2..=2 {
        p.hline(
            r.x_range(),
            mitte + 27. * i as f32,
            Stroke::new(1.0_f32, C::from_rgb(29, 45, 63)),
        );
    }
    let hover = antwort
        .hover_pos()
        .map(|pos| (((pos.x - r.left()) / dx) as usize).min(werte.len() - 1));
    for (i, &v) in werte.iter().enumerate() {
        let x = r.left() + (i as f32 + 0.5) * dx;
        if i == wahl {
            p.vline(
                x,
                r.y_range(),
                Stroke::new(dx.max(2.), C::from_rgb(72, 59, 39)),
            );
        }
        let farbe = if i == wahl || hover == Some(i) {
            GOLD
        } else if v >= 0. {
            MINT
        } else {
            BLAU
        };
        if v.is_finite() {
            p.line_segment(
                [pos2(x, mitte), pos2(x, mitte - 56. * (v / max))],
                Stroke::new((dx * 0.72).clamp(1., 18.), farbe),
            );
        }
        p.circle_filled(pos2(x, mitte), 1., farbe);
    }
    if let Some(i) = hover {
        if antwort.clicked() {
            return Some(i);
        }
        antwort.on_hover_text(format!("Blockposition {i}  ·  {:.7}", werte[i]));
    }
    None
}
fn dateikarte(ui: &mut Ui, g: &GgufFile, s: &mut AppState) {
    let (r, response) = ui.allocate_exact_size(
        vec2(ui.available_width(), 34.),
        egui::Sense::click_and_drag(),
    );
    let p = ui.painter();
    p.rect_filled(r, 4., C::from_rgb(6, 12, 22));
    let breite = g.file_size.saturating_sub(g.data_offset).max(1) as f64;
    let x = |b: u64| r.left() + r.width() * (b as f64 / breite) as f32;
    let maus = response
        .hover_pos()
        .or(response.interact_pointer_pos())
        .map(|pos| (((pos.x - r.left()) / r.width()) as f64 * breite) as u64);
    let mut aktiv = None;
    for (i, t) in g.tensors.iter().enumerate() {
        let a = x(t.offset);
        let b = x(t.offset + t.size_bytes);
        let bereich = egui::Rect::from_min_max(
            pos2(a, r.top() + 3.),
            pos2((b - 0.8).max(a + 0.3), r.bottom() - 3.),
        );
        let farbe = if t.name.contains("attn") {
            BLAU
        } else if t.name.contains("ffn") {
            MINT
        } else {
            C::from_rgb(154, 133, 236)
        };
        let hover = maus.is_some_and(|o| o >= t.offset && o < t.offset + t.size_bytes);
        if hover {
            aktiv = Some(i)
        }
        p.rect_filled(
            bereich,
            1.,
            if hover || s.selected_tensor == Some(i) {
                GOLD
            } else {
                farbe
            },
        );
    }
    if let Some(i) = aktiv {
        let t = &g.tensors[i];
        if response.clicked() || response.dragged() {
            s.labor.filter.clear();
            s.selected_tensor = Some(i);
            let (n, b) = t.dtype.block_layout();
            if s.labor.zuletzt != Some(i) {
                s.labor.scan = None;
            }
            s.labor.zuletzt = Some(i);
            s.labor.index =
                ((maus.unwrap() - t.offset) / b as u64 * n as u64).min(t.n_elements() - 1);
        }
        response.on_hover_text(format!(
            "{} · {:?} · {}",
            t.name,
            t.dtype,
            human_bytes(t.size_bytes)
        ));
    }
    ui.horizontal_wrapped(|ui| {
        for (c, t) in [
            (BLAU, "Attention"),
            (MINT, "Feedforward"),
            (C::from_rgb(154, 133, 236), "Weitere"),
            (GOLD, "Auswahl"),
        ] {
            ui.label(R::new(format!("■ {t}")).color(c).small());
        }
        ui.label(
            R::new("Dateikarte · klicken oder ziehen")
                .small()
                .color(LEISE),
        );
    });
}

fn gewichte(ui: &mut Ui, s: &mut AppState, g: &GgufFile) {
    rubrik(ui, "01    GEWICHTE  /  EINZELZUGRIFF");
    let l = &mut s.labor;
    ui.add(
        egui::TextEdit::singleline(&mut l.filter)
            .hint_text("Tensor suchen, z. B. attn_q")
            .desired_width(f32::INFINITY),
    );
    let filter = l.filter.to_lowercase();
    let ids: Vec<_> = g
        .tensors
        .iter()
        .enumerate()
        .filter(|(_, t)| filter.is_empty() || t.name.to_lowercase().contains(&filter))
        .map(|(i, _)| i)
        .collect();
    let Some(&erst) = ids.first() else {
        ui.label("Keine passenden Tensoren.");
        return;
    };
    let mut wahl = s
        .selected_tensor
        .filter(|i| ids.contains(i))
        .unwrap_or_else(|| {
            *ids.iter()
                .find(|&&i| g.tensors[i].dtype.block_layout().0 > 1)
                .unwrap_or(&erst)
        });
    egui::ScrollArea::vertical()
        .id_salt("tensorliste")
        .max_height(139.)
        .show_rows(ui, 20., ids.len(), |ui, bereich| {
            for &i in &ids[bereich] {
                let t = &g.tensors[i];
                if ui
                    .add(egui::SelectableLabel::new(
                        i == wahl,
                        R::new(format!("{}    ·    {:?}", t.name, t.dtype)).monospace(),
                    ))
                    .clicked()
                {
                    wahl = i
                }
            }
        });
    s.selected_tensor = Some(wahl);
    if l.zuletzt != Some(wahl) {
        l.index = 0;
        l.scan = None;
        l.zuletzt = Some(wahl)
    }
    let t = &g.tensors[wahl];
    ui.separator();
    ui.label(R::new(&t.name).strong().size(17.));
    ui.monospace(format!(
        "{:?}   {:?}   {}   {} Werte",
        t.dtype,
        t.shape,
        human_bytes(t.size_bytes),
        t.n_elements()
    ));
    let max = t.n_elements() - 1;
    let (n, b) = t.dtype.block_layout();
    ui.horizontal_wrapped(|ui| {
        ui.label("Index");
        if ui.button("Anfang").clicked() {
            l.index = 0
        }
        if ui.button("− Block").clicked() {
            l.index = l.index.saturating_sub(n as u64)
        }
        ui.add(egui::DragValue::new(&mut l.index).range(0..=max));
        if ui.button("+ Block").clicked() {
            l.index = l.index.saturating_add(n as u64).min(max)
        }
        if ui.button("Ende").clicked() {
            l.index = max
        }
    });
    let mut offset = g.data_offset + t.offset;
    if let Some((pos, i, v)) = block(g, t, l.index) {
        offset = pos;
        ui.horizontal_wrapped(|ui| {
            wert(ui, "GEWICHT", format!("{:+.7}", v[i]));
            wert(ui, "BLOCKSTART", format!("0x{pos:X}"));
            wert(ui, "GELESEN", format!("{b} Byte"));
        });
        if let Some(k) = muster(ui, &v, i) {
            l.index = (l.index - i as u64 + k as u64).min(max)
        }
        ui.label(
            R::new(format!(
                "Position {i} im Block mit {n} Werten · Balken anklicken"
            ))
            .small()
            .color(LEISE),
        );
    } else {
        ui.label("Kein numerischer Decoder. Der Rohbereich bleibt im Hex-Viewer verfügbar.");
    }
    ui.horizontal_wrapped(|ui| {
        if ui.button("Im Hex-Viewer öffnen").clicked() {
            s.jump_to_panel = Some("hex");
            s.hex_pending_jump = true;
            s.hex_goto = format!("{offset:x}");
        }
        if l.scan.as_ref().is_some_and(|s| s.ende.is_none()) {
            if ui.button("Lauf stoppen").clicked() {
                l.scan = None
            }
        } else if ui.button("Tensor vollständig prüfen").clicked() {
            l.scan = Some(crate::scan::Scan::neu(s.gguf.clone().unwrap(), wahl));
        }
    });
    if let Some(scan) = &mut l.scan {
        let bytes = scan.fortschritt();
        match &scan.ende {
            None => {
                ui.add(
                    egui::ProgressBar::new(bytes as f32 / t.size_bytes as f32).show_percentage(),
                );
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(100));
            }
            Some(Err(e)) => {
                ui.label(e);
            }
            Some(Ok(e)) => {
                if e.anzahl > 0 {
                    ui.monospace(format!(
                        "{} endlich   Min {:.6}   Ø {:.6}   Max {:.6}",
                        e.anzahl, e.min, e.mittel, e.max
                    ));
                    if ui
                        .small_button(format!("Größter Betrag → Index {}", e.spitze))
                        .clicked()
                    {
                        l.index = e.spitze
                    }
                }
                if e.ungueltig > 0 {
                    ui.colored_label(GOLD, format!("{} nicht endliche Werte", e.ungueltig));
                }
                ui.horizontal_wrapped(|ui| {
                    ui.monospace(format!("SHA-256   {}…", &e.hash[..20]))
                        .on_hover_text(&e.hash);
                    if ui.small_button("Hash kopieren").clicked() {
                        ui.ctx().copy_text(e.hash.clone());
                    }
                });
            }
        }
    }
}
fn chat(ui: &mut Ui, s: &mut AppState, pfad: &std::path::Path) {
    rubrik(ui, "02    DIREKTTEST  /  CPU");
    let l = &mut s.labor;
    let d = &mut l.dialog;
    ui.horizontal_wrapped(|ui| {
        ui.label(R::new("mmap").monospace().color(MINT));
        ui.label("0 GPU-Layer   /   Batch 32");
    });
    ui.add_enabled_ui(d.lauf.is_none(), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Kontext");
            for n in [256, 512, 1024, 2048, 4096] {
                ui.selectable_value(&mut l.kontext, n, n.to_string());
            }
        });
        ui.add(egui::Slider::new(&mut l.limit, 1..=l.kontext.min(512) / 2).text("Antworttoken"));
        ui.label(format!(
            "KV-Cache · FP16 geschätzt   {}",
            s.einstieg
                .profil
                .as_ref()
                .and_then(|p| einstieg::kv(p, l.kontext))
                .map(human_bytes)
                .unwrap_or_else(|| "unbekannt".into())
        ))
        .on_hover_text("Zusätzlich zu Gewichtsseiten, Rechenpuffern und Prozessspeicher.");
        ui.add_enabled_ui(d.verlauf.is_empty(), |ui| {
            ui.checkbox(&mut d.roh, "Textfortsetzung ohne Verlauf");
        });
    });
    ui.separator();
    egui::ScrollArea::vertical().id_salt("direktverlauf").stick_to_bottom(true).max_height(245.).show(ui,|ui|{
        if d.verlauf.is_empty(){
            ui.label("Teste die geöffnete Datei direkt mit llama.cpp. Bei wenig RAM können viele SSD-Zugriffe die Ausgabe stark verlangsamen.");
            if ui.small_button("Beispielfrage einsetzen").clicked(){d.frage="Was ist die Hauptstadt von Frankreich?".into()}
        }
        for m in &d.verlauf{
            rubrik(ui,if m["role"]=="user"{"DU"}else{"MODELL"});
            ui.label(m["content"].as_str().unwrap_or_default());
        }
    });
    ui.add_enabled(
        d.lauf.is_none(),
        egui::TextEdit::multiline(&mut d.frage)
            .desired_rows(3)
            .desired_width(f32::INFINITY)
            .hint_text("Nachricht an diese GGUF-Datei …"),
    );
    ui.horizontal_wrapped(|ui| {
        if d.lauf.is_some() {
            if ui.button("Abbrechen").clicked() {
                d.abbrechen("Abgebrochen".into())
            }
        } else {
            if aktion(ui, "Senden") {
                d.senden(pfad, l.kontext, l.limit)
            } else if ui.button("Neuer Test").clicked() {
                *d = Dialog::default()
            }
        }
    });
    ui.label(&d.meldung);
    ui.collapsing("Lokale Einrichtung",|ui|{
        ui.label("Die Analyse funktioniert ohne Python. Nur für den Direktchat brauchst du Python 3.12 und das Paket llama-cpp-python. Starte Studio danach erneut.");
        ui.hyperlink_to("Schritt-für-Schritt-Anleitung öffnen","https://github.com/dogenc/gguf-studio/blob/v0.3.0/README.md#direktchat-einrichten");
        ui.label("Alternativ in der Werkbank den Test mit Ollama und einem dort installierten Modell wählen.");
    });
}
pub fn zeigen(ui: &mut Ui, s: &mut AppState) {
    if !s.einstieg.details && (s.einstieg.pfad.is_some() || s.einstieg.laden) {
        einstieg::zeigen(ui, s);
        return;
    }

    let Some(g) = s.gguf.clone() else {
        ui.add_space(38.);
        egui::ScrollArea::vertical().show(ui,|ui|{ui.vertical_centered(|ui|{
            ui.set_max_width(ui.available_width().min(680.));
            let (r,_)=ui.allocate_exact_size(vec2(ui.available_width(),164.),egui::Sense::hover());
            for i in 0..96 {
                let x=i as f32/95.;
                let h=(x*std::f32::consts::PI).sin()*64.;
                let xx=r.left()+x*r.width();
                for (j,c) in [MINT,BLAU].iter().enumerate(){
                    let v=(x*14.+j as f32*2.15).sin()*h;
                    ui.painter().line_segment([pos2(xx,r.center().y),pos2(xx,r.center().y+v)],Stroke::new(2.0_f32,*c));
                }
            }
            rubrik(ui,"DGKN@LABS    /    GGUF STUDIO");
            ui.label(R::new("Gewichtslabor").strong().size(37.));
            ui.label("Große GGUF-Modelle auch auf kleinen PCs verstehen.");
            ui.label("Die Analyse liest Abschnitte von höchstens 64 KiB. Sie braucht keine KI-Grafikkarte.");
            ui.add_space(14.);
            if aktion(ui,"GGUF-Datei öffnen"){s.open_file_dialog()}
            ui.label("Oder eine Datei hier ablegen · Die Datei bleibt auf deinem Rechner.");
            ui.add_space(12.);
            ui.label("1   Aufbau verstehen      2   Gewichte ansehen      3   Optional chatten");
            if s.status.starts_with("Fehler"){ui.colored_label(GOLD,&s.status);}
            for modell in s.models.clone().iter().take(6){if ui.button(&modell.name).clicked(){s.open_ollama_model(&modell.name)}}
        });});
        return;
    };
    egui::ScrollArea::vertical().id_salt("labor").show(ui,|ui|{
        karte(ui,|ui|{
            if s.einstieg.profil.is_some() && ui.button("Zurück zur einfachen Ansicht").clicked(){s.einstieg.details=false;}
            rubrik(ui,"MODELL  /  LOKALE DATEI");
            ui.label(R::new(g.path.file_name().unwrap_or_default().to_string_lossy()).strong().size(22.)).on_hover_text(g.path.display().to_string());
            ui.horizontal_wrapped(|ui|{
                wert(ui,"ARCHITEKTUR",g.architecture().unwrap_or("unbekannt").into());
                wert(ui,"PARAMETER",format!("{:.3} Mrd.",g.param_count() as f64/1e9));
                wert(ui,"DATEI",human_bytes(g.file_size));
                wert(ui,"TENSOREN",g.tensors.len().to_string());
                wert(ui,"FP32-ÄQUIVALENT",human_bytes(g.param_count().saturating_mul(4)));
            });
            dateikarte(ui,&g,s);
            if g.metadata.get("split.count").and_then(|v|v.as_u64()).unwrap_or(1)>1{ui.label(R::new("Teilmodell · Analyse nur für diesen Teil. Zum Chat ersten Teil mit allen Geschwistern öffnen.").color(GOLD));}
        });
        if ui.available_width()>955.{
            ui.columns(2,|c|{karte(&mut c[0],|ui|gewichte(ui,s,&g));karte(&mut c[1],|ui|chat(ui,s,&g.path));});
        }else{karte(ui,|ui|gewichte(ui,s,&g));karte(ui,|ui|chat(ui,s,&g.path));}
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Benötigt ein Dateisystem mit Sparse-Dateien"]
    fn letztes_gewicht_128_gib() {
        use std::io::{Seek, SeekFrom, Write};
        let pfad = std::env::temp_dir().join(format!("studio-{}.gguf", std::process::id()));
        let mut f = std::fs::File::create_new(&pfad).unwrap();
        let anzahl = 1u64 << 35;
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        for n in [1u64, 0, 1] {
            f.write_all(&n.to_le_bytes()).unwrap()
        }
        f.write_all(b"W").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&anzahl.to_le_bytes()).unwrap();
        f.write_all(&[0; 12]).unwrap();
        f.seek(SeekFrom::Start(64 + anzahl * 4 - 4)).unwrap();
        f.write_all(&(-7.25f32).to_le_bytes()).unwrap();
        drop(f);
        let g = GgufFile::open(&pfad).unwrap();
        let spar = gguf_core::spar::Profil::lesen(&pfad).unwrap();
        assert_eq!(
            spar.ausschnitt(&spar.seite[0], anzahl - 1).unwrap().2,
            vec![-7.25]
        );
        let t = &g.tensors[0];
        let wert = block(&g, t, anzahl - 1).unwrap();
        assert_eq!(wert, (g.file_size - 4, 0, vec![-7.25]));
        assert!(block(&g, t, anzahl).is_none());
        drop(g);
        std::fs::remove_file(pfad).unwrap();
    }
    #[test]
    #[ignore = "Benötigt GGUF_TESTMODELL im Llama-Layout"]
    fn reale_projektion() {
        let g = GgufFile::open(std::env::var("GGUF_TESTMODELL").unwrap()).unwrap();
        let spar = gguf_core::spar::Profil::lesen(&g.path).unwrap();
        assert_eq!(spar.parameter, g.param_count());
        assert_eq!(spar.daten, g.data_offset);
        assert_eq!(spar.anzahl, g.tensors.len() as u64);
        let w = inference::weights::Weights::new(&g);
        let m = w.tensor("blk.0.attn_q.weight").unwrap();
        let mut scan = crate::scan::Scan::neu(
            std::sync::Arc::new(GgufFile::open(&g.path).unwrap()),
            g.tensors.iter().position(|t| t.name == m.name).unwrap(),
        );
        while scan.ende.is_none() {
            scan.fortschritt();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let x = vec![0.5; m.shape[0] as usize];
        let ganz = dequant::dequantize_exact(
            m.dtype,
            g.tensor_bytes(m, 0, m.size_bytes as usize).unwrap(),
            m.n_elements() as usize,
        )
        .unwrap();
        let e = scan.ende.as_ref().unwrap().as_ref().unwrap();
        assert_eq!(e.anzahl, ganz.len() as u64);
        assert_eq!(
            ganz[e.spitze as usize].abs(),
            ganz.iter().copied().map(f32::abs).fold(0., f32::max)
        );
        let n = m.shape[1] as usize;
        assert_eq!(
            w.mat_vec_multi(&m.name, x.len(), n, std::slice::from_ref(&x))
                .unwrap()[0],
            inference::ops::mat_vec(&ganz, x.len(), n, &x)
        );
        let r = inference::run_forward(
            &g,
            &[inference::tokenize::TokenizedPiece {
                id: 1,
                text: "Test".into(),
            }],
            1,
            None,
            |_| {},
        )
        .unwrap();
        assert!(!r.steps.is_empty());
    }
}
