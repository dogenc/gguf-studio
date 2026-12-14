# GGUF Studio 0.3.0 · Prüfprotokoll vom 14. Dezember 2026

## Was belegt ist

Linux x86_64, Rust-Workspace, Python 3.12 und llama-cpp-python 0.3.38 CPU. 26 reguläre Tests und drei gesonderte Integrationsprüfungen liefen erfolgreich. Die drei neuen README-Bilder stammen aus der gerenderten egui-Oberfläche mit echten Qwen-Daten. Für die Aufnahme wurden die Zeichenbefehle ohne nativen Fenstermanager gerastert. Die älteren Bilder im aufklappbaren Abschnitt zeigen frühere Stände der erweiterten Ansichten.

| Datei | Byte | Tensoren | gespeicherte Werte |
|---|---:|---:|---:|
| [SmolLM2‑135M‑Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | 105.454.432 | 272 | 134.515.008 |
| [Qwen2.5‑0.5B‑Instruct Q4_K_M](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF) | 397.808.192 | 290 | 494.032.768 |
| Synthetische Sparse-Datei mit F32-Datenbereich | 137.438.953.536 | 1 | 34.359.738.368 |

Die beiden echten Modelldateien sind GGUF v3 und werden nicht mitgeliefert. Ihre SHA‑256-Prüfsummen lauten in Tabellenreihenfolge

```text
2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d
6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653
```

Der Textleser konnte alle drei Verzeichnisse unter einem Linux-Limit von **16 MiB virtuellem Prozessadressraum** einlesen. Das ist eine Obergrenze im Test, keine Messung des genauen Verbrauchs. Der Test umfasst weder Betriebssystem und Dateicache noch Desktop-App oder Chat. Die Standardansicht nutzt denselben Leser mit 64 KiB Lesepuffer. Betriebssysteme können Daten vorab einlesen. Der Speicher für die GUI kommt hinzu.

Die künstliche Datei enthält hauptsächlich Lücken. Ein separater Test las das letzte Gewicht am Index 34.359.738.367 als −7,25 im Lesefenster und im Mapping. Das prüft 64-Bit-Adressierung. Es wurde kein trainiertes 128-GiB-Modell ausgeführt.

## Weitere Prüfungen

- Seitenwechsel mit 33 Tensoren, Suche, Überspringen einer Million Metadatenelemente, ungültige Dateikennung, abgeschnittener Datenbereich, unbekannter Typ ohne Ersatzwerte.
- Externer Vergleich mit dem Python-Paket gguf 0.19.0. Je 32 Blöcke mit Zufallsbytes, NumPy-Seed 99 und festen FP16-Skalen bzw. Minima von 0,5. Bei Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL und IQ4_XS stimmten alle 55.296 Werte überein. Q8_K besitzt zusätzlich einen eigenen Rust-Test.
- SmolLM2 mit zeilenweiser Query-Projektion, Vergleich mit kompletter f32-Testmatrix und vollständiger Tensorstatistik sowie einem Lern-Layer. Der RAM-Schutz und die Ablehnung nicht unterstützter Typen wurden mit synthetischen Modellen getestet.
- Beim Direktchat über Rust und den lokalen Python-Prozess antwortete Qwen auf „Was ist die Hauptstadt von Frankreich?“ mit „Die Hauptstadt von Frankreich ist Paris.“ SmolLM2 beantwortete die englische Variante richtig und die deutsche Frage in einem separaten Test falsch. Korrekte Übertragung und inhaltliche Qualität sind getrennt zu bewerten.
- Keine vollständige Prüfung aller GGUF-Versionen, Quantisierungen, geteilten Modelle, Treiber oder Rechner. Kein lokaler Windows-Desktop-Test. Den Windows-Build und den Veröffentlichungsstatus zeigen die [GitHub-Aktionen](https://github.com/dogenc/gguf-studio/actions).

## Tests wiederholen

Für den CPU-Test muss die in der README beschriebene Python-Umgebung eingerichtet sein. Das 128-GiB-Beispiel ausschließlich auf einem Dateisystem ausführen, das dünn belegte Dateien unterstützt.

```bash
cargo test --locked --workspace
export GGUF_TESTMODELL=/pfad/SmolLM2-135M-Instruct-Q4_K_M.gguf
cargo test --locked -p gguf-studio echter_chat -- --ignored --nocapture
cargo test --locked -p gguf-studio reale_projektion -- --ignored
cargo test --locked -p gguf-studio letztes_gewicht_128_gib -- --ignored
cargo build --locked -p gguf-core --bin gguf-lesen
(ulimit -v 16384 && ./target/debug/gguf-lesen "$GGUF_TESTMODELL")
```

Nur Dateien aus vertrauenswürdigen Quellen verwenden. Die Strukturprüfung ist kein Sicherheitszertifikat für die Ausführung eines Modells.
