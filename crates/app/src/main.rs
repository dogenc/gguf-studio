//! DGKN@Labs – GGUF Studio
//! Docking-UI (egui_dock) mit modularen Panels: Bibliothek, GGUF Explorer,
//! Tensor-Browser, Quant-Analyzer, Hex-Viewer, Modelfile-Editor, Chat/Test.

// Unter Windows kein zusätzliches Konsolenfenster im Release-Build.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod direkt;
mod scan;

mod labor;
mod backup;
mod memory;
mod panels;
mod plugin;
mod splash;
mod state;

use eframe::egui::{self, Vec2};
use egui_dock::{DockArea, DockState, NodeIndex};
use panels::PanelId;
use plugin::PluginRegistry;
use splash::{Splash, SPLASH_SIZE};
use state::AppState;

const APP_SIZE: (f32, f32) = (1440.0, 900.0);

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt::init();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size(SPLASH_SIZE)
            .with_resizable(false)
            .with_decorations(false)
            .with_title("DGKN@Labs – GGUF Studio"),
        ..Default::default()
    };
    eframe::run_native(
        "GGUF Studio",
        options,
        Box::new(|cc| {
            labor::design(&cc.egui_ctx);
            Ok(Box::new(StudioApp::new()))
        }),
    )
}

struct StudioApp {
    dock: DockState<PanelId>,
    state: AppState,
    registry: PluginRegistry,
    splash: Splash,
    transitioned: bool,
    fokus: bool,
}

impl StudioApp {
    fn new() -> Self {
        let mut dock = DockState::new(vec!["library"]);
        let surface = dock.main_surface_mut();
        let [left, center] = surface.split_right(NodeIndex::root(), 0.22, vec!["explorer", "tensors"]);
        let [center, right] = surface.split_right(center, 0.55, vec!["quant", "tokenizer", "compare", "forward"]);
        surface.split_below(left, 0.6, vec!["hex"]);
        surface.split_below(center, 0.6, vec!["modelfile"]);
        surface.split_below(right, 0.6, vec!["chat", "forward_log"]);
        Self {
            dock,
            state: AppState::new(),
            registry: plugin::builtin_registry(),
            splash: Splash::new(),
            transitioned: false,
            fokus: true,
        }
    }

    /// Öffnet ein Panel: falls es bereits offen ist, wird sein Tab
    /// fokussiert; sonst wird es als neuer Tab im aktiven Bereich eingefügt.
    fn open_panel(&mut self, id: PanelId) {
        if let Some((surface, node, tab)) = self.dock.find_tab(&id) {
            self.dock.set_active_tab((surface, node, tab));
        } else {
            self.dock.push_to_focused_leaf(id);
        }
    }

    fn is_panel_open(&self, id: PanelId) -> bool {
        self.dock.find_tab(&id).is_some()
    }
}

impl eframe::App for StudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.splash.active() {
            self.splash.show(ctx);
            return;
        }
        if !self.transitioned {
            self.transitioned = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::Resizable(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(Vec2::from(APP_SIZE)));
            if let Some(cmd) = egui::ViewportCommand::center_on_screen(ctx) {
                ctx.send_viewport_cmd(cmd);
            }
        }

        self.state.poll_async(ctx);
        self.state.labor.aktualisieren(ctx);
        if let Some(path)=ctx.input(|i| i.raw.dropped_files.first().and_then(|f| f.path.clone())) {
            self.state.open_path(path);
            self.fokus=true;
        }

        egui::TopBottomPanel::top("menu").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                ui.label(egui::RichText::new("GGUF  /  STUDIO").strong().monospace().color(egui::Color32::from_rgb(54,181,164)));
                if ui.selectable_label(self.fokus,"Modell ansehen").clicked(){self.fokus=true;self.state.einstieg.details=false;}
                if ui.selectable_label(!self.fokus,"Werkbank").on_hover_text("Erweiterte Werkzeuge laden die vollständigen Metadaten").clicked(){
                    if self.state.gguf.is_none(){
                        if let Some(p)=self.state.einstieg.profil.clone(){self.state.details(p.pfad.clone());}
                    }
                    self.fokus=false;
                }
                ui.separator();
                ui.menu_button("Datei", |ui| {
                    if ui.button("GGUF öffnen…  (Strg+O)").clicked() {
                        self.state.open_file_dialog(); self.fokus=true;
                        ui.close_menu();
                    }
                    if ui.button("Vergleichsdatei öffnen…").clicked() {
                        self.state.open_compare_dialog();
                        ui.close_menu();
                    }
                });
                ui.menu_button("Ollama", |ui| {
                    if ui.button("Modelle neu laden").clicked() {
                        self.state.refresh_models();
                        ui.close_menu();
                    }
                });
                ui.menu_button("Ansicht", |ui| {
                    if ui.button("Dunkel").clicked() { labor::design(ctx); }
                    if ui.button("Hell").clicked() { ctx.set_visuals(egui::Visuals::light()); }
                });
                ui.menu_button("Fenster", |ui| {
                    for id in self.registry.ids().collect::<Vec<_>>() {
                        let title = self.registry.by_id(id).map(|p| p.title()).unwrap_or(id);
                        let mut open = self.is_panel_open(id);
                        if ui.checkbox(&mut open, title).clicked() {
                            self.fokus=false;
                            if open {
                                self.open_panel(id);
                            } else if let Some(tab) = self.dock.find_tab(&id) {
                                self.dock.remove_tab(tab);
                            }
                            ui.close_menu();
                        }
                    }
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(self.state.status_line()).truncate());
                });
            });
        });

        if ctx.input(|i| i.key_pressed(egui::Key::O) && i.modifiers.ctrl) {
            self.state.open_file_dialog(); self.fokus=true;
        }

        if self.fokus {
            egui::CentralPanel::default().frame(egui::Frame::central_panel(&ctx.style()).inner_margin(18.)).show(ctx,|ui|labor::zeigen(ui,&mut self.state));
        }else{
        DockArea::new(&mut self.dock)
            .show(ctx, &mut panels::PanelViewer { state: &mut self.state, registry: &self.registry });

        }
        if self.state.einstieg.laden && self.state.einstieg.profil.is_none(){self.fokus=true;}
        if let Some(id) = self.state.jump_to_panel.take() {
            self.fokus=false;
            self.open_panel(id);
        }
    }
}
