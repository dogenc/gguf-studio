# GGUF Studio 0.2.0 · 14. Dezember 2026

Linux x86_64, Rust 1.100.1, Python 3.12, llama-cpp-python 0.3.38 CPU. Quellcode mit Cargo im Entwicklungsprofil gebaut. Sieben reguläre Tests und drei separat aktivierte Tests erfolgreich.

- [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) mit 105.454.432 Byte. SHA‑256 `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`. Das Modell ist nicht im Repository enthalten.
- Rust → lokaler Python-Prozess → gestreamte Modellantwort. Bei „What is the capital of France?“ kam „The capital of France is Paris.“ Die deutsche Variante ergab eine sachlich falsche Antwort über Bayern. Der Test prüft die technische Ausgabe. Eine Qualitätsgarantie gibt es nicht.
- Echte Query-Matrix des ersten Blocks zeilenweise projiziert und mit der vollständigen f32-Testberechnung verglichen. Identisches Ergebnis. Die Vollprüfung fand denselben maximalen Betrag wie die Referenz. Ein kompletter Lern-Layer einschließlich Ausgabeprojektion lief durch.
- Separater Decodervergleich mit gguf 0.19.0, NumPy-Zufallsgenerator mit Seed 99. Je 32 Blöcke mit zufälligen Nutzbytes und festen FP16-Skalen bzw. Minima von 0,5. Alle 29.696 Ausgaben der acht unterstützten Quantformate stimmten exakt überein. Regressionstests im Rust-Code decken zusätzlich Nibble-Reihenfolge, Subskalen und fehlende Decoder ab.
- Künstliche dünn belegte GGUF-Datei mit 128 GiB logischem F32-Datenbereich und 64 Byte Header. Letztes Gewicht am Index 34.359.738.367 war wie geschrieben −7,25. Der erste Index außerhalb des Bereichs wurde abgewiesen. Das ist ein Adressierungstest. Weder der vollständige Datenbereich noch ein trainiertes Modell dieser Größe wurden verarbeitet.
- Die Oberfläche wurde mit egui ohne Fenstersystem gerendert. Kein vollständiger Desktop-Test mit nativen Eingabegeräten, Windows-Test, VRAM-Benchmark oder Test unter erzwungenem RAM-Limit.

## Wiederholen

Mit eingerichteter Umgebung laut README im Projektordner unter Linux ausführen. Für den letzten Test ein Dateisystem mit Sparse-Unterstützung verwenden.

```bash
cargo test --locked --workspace
export GGUF_TESTMODELL=/pfad/SmolLM2-135M-Instruct-Q4_K_M.gguf
cargo test --locked -p gguf-studio echter_chat -- --ignored --nocapture
cargo test --locked -p gguf-studio reale_projektion -- --ignored
cargo test --locked -p gguf-studio letztes_gewicht_128_gib -- --ignored
```
