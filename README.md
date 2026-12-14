<div align="center">

![GGUF Studio](docs/screenshots/logo.png)

**Eine native Rust-Desktop-IDE für GGUF-Modelle & Ollama.**
GGUF-Dateien analysieren, Modelle vergleichen, Quantisierung verstehen, echte Forward-Passes durchrechnen — lokal mit speicherabgebildeten Gewichten.

[![Rust](https://img.shields.io/badge/Rust-2021-orange?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#lizenz)
[![egui](https://img.shields.io/badge/UI-egui%20%2B%20egui__dock-8A2BE2)](https://github.com/emilk/egui)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)](#build--start)
[![Ollama](https://img.shields.io/badge/Ollama-kompatibel-black?logo=ollama)](https://ollama.com)

</div>

---

## Gewichtslabor · 0.2.0

![Gewichtslabor mit Dateikarte, Gewichtsverteilung und echtem CPU-Chat](docs/screenshots/gewichtslabor.jpg)

*Die Laboransicht wurde direkt aus egui ohne Fenstermanager gerendert. Das Beispiel zeigt SmolLM2‑135M‑Instruct Q4_K_M und die tatsächlich erzeugte englische Antwort.*

1. **Datei ablegen** oder mit Strg+O öffnen. Die farbige Karte zeigt die Positionen und Größen der Tensoren im Datenbereich. Klicken oder Ziehen wählt den zugehörigen Quantblock.
2. **Gewicht untersuchen.** Tensor filtern und den nullbasierten, linearen Index einstellen. Die Anzeige nennt Wert, Blockposition, absolute Byteadresse des Blockanfangs und Blockgröße. Die Balken springen direkt zum Gewicht. Über den Hex-Viewer lässt sich die Darstellung im Original prüfen.
3. **Tensor vollständig prüfen.** Ein Hintergrundlauf verarbeitet maximal 16.384 Werte pro Abschnitt. Er berechnet SHA‑256 der gespeicherten Tensorbytes, Min, Max, Mittelwert, die Anzahl nicht endlicher Werte und den Index des größten Betrags. Der Lauf ist abbrechbar. Bei unbekanntem Typ bleibt der Rohbereich bis zur nächsten Grenze einschließlich möglicher Ausrichtungslücken prüfbar.
4. **Direkt testen.** Die rechte Seite verwendet den Dateipfad des geöffneten Modells. Die Werkbank mit Ollama und den bisherigen Dock-Panels ist über die obere Leiste erreichbar. Der dortige Ollama-Chat verwendet weiterhin das separat gewählte Ollama-Modell.

### CPU-Chat einrichten

Für die Analyse reicht Rust auf einem 64‑Bit-System. Der zusätzliche Direktchat benötigt [llama-cpp-python](https://llama-cpp-python.readthedocs.io/en/latest/) in einer lokalen Python-Umgebung. Getestet mit Python 3.12 und Version 0.3.38. Die Installation benötigt Internet. Danach läuft der Direktchat lokal über die Standardein- und -ausgabe eines separaten Prozesses. Die Desktop-App fragt wie bisher die lokale Ollama-Bibliothek ab.

Windows PowerShell im Projektordner mit installierter Rust-Toolchain und Python 3.12

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python==0.3.38
$env:GGUF_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
cargo run --release --locked -p gguf-studio
```

Linux mit Python 3.12 und den unten genannten Build-Abhängigkeiten

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python==0.3.38
export GGUF_PYTHON="$PWD/.venv/bin/python"
cargo run --release --locked -p gguf-studio
```

Die Variable gilt in der jeweiligen Shell. Ohne Variable verwendet Studio unter Windows python, sonst python3. Falls das Rad für deine Plattform fehlt, die Build-Anleitung des Anbieters verwenden. Python startet isoliert mit -I. Nur vertrauenswürdige Modelle und Python-Umgebungen verwenden.

### Was bei knappem Speicher funktioniert

| Bereich | Speicher und Grenzen |
| --- | --- |
| Einzelzugriff | Die gesamte Datei liegt im virtuellen Adressraum. Metadaten und Tensorindex benötigen RAM. Für einen Wert wird nur der zugehörige Block dekodiert. Das Betriebssystem kann größere Seiten einlesen. |
| Decoder | F32, F16, BF16, F64, I8/16/32/64, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K. Anzeige als f32 mit entsprechender Rundung. Bei anderen Typen gibt es Rohbytes und keine erfundenen Gewichte. |
| Lern-Forward-Pass | Projektionen entpacken jeweils eine Zeile. Aktivierungen, Normvektoren, Attention und Logits brauchen zusätzlich Platz. Die Engine unterstützt einen Teil der Llama-artigen Architekturen. |
| Direktchat | CPU mit null GPU-Layern, mmap, ohne mlock und Batchgröße 32. Jeder Aufruf startet neu und übergibt den bisherigen Dialog. Mit 256 oder 512 Kontexttoken beginnen. Bei zu langem Verlauf einen neuen Test starten. Textfortsetzung nutzt nur die aktuelle Eingabe. |
| Kompatibilität | Die installierte llama.cpp-Version muss Architektur und Quantisierung unterstützen. Der Chat setzt eine eingebettete Chatvorlage voraus. Weitere Modelle lassen sich gegebenenfalls als Textfortsetzung testen. Embedding-Modelle sind keine Chatmodelle. Bei gesplitteten Dateien zeigt die Analyse nur den offenen Teil. |
| Physische Grenze | Die FP16-KV-Schätzung gilt für ausgewählte Attention-Architekturen und umfasst weder Gewichte noch Rechenpuffer. Große Modelle können pro Token viele GB von der SSD benötigen. Bei zu wenig Speicher kann die Laufzeit abbrechen. |

[Prüfergebnisse und Reproduktion](docs/PRUEFUNG.md)


## Inhaltsverzeichnis

- [Warum GGUF Studio?](#warum-gguf-studio)
- [Features](#features)
- [Screenshots](#screenshots)
- [Build & Start](#build--start)
- [Architektur](#architektur)
- [Performance-Prinzipien](#performance-prinzipien)
- [Module / Panels im Detail](#module--panels-im-detail)
- [Der Forward-Pass-Explorer](#der-forward-pass-explorer)
- [Backups & Versionierung](#backups--versionierung)
- [Plugin-Architektur](#plugin-architektur)
- [Roadmap](#roadmap)
- [Mitwirken](#mitwirken)
- [Lizenz](#lizenz)
- [Über dieses Projekt & KI-Mitentwicklung](#über-dieses-projekt--ki-mitentwicklung)

---

## Warum GGUF Studio?

Wer lokale LLMs über Ollama nutzt, landet früher oder später bei Fragen wie: *Was steckt eigentlich in dieser `.gguf`-Datei? Welche Quantisierung, welche Architektur, wie viele Parameter? Warum ist Modell A doppelt so groß wie Modell B? Und wie "denkt" so ein Modell eigentlich — was passiert zwischen Eingabe-Text und Antwort?*

GGUF Studio verbindet die Modellstruktur mit den zugrunde liegenden Bytes. Die Dateikarte führt direkt zu den gespeicherten Gewichten.

## Features

- 🗂️ **Automatische Ollama-Bibliothek** — erkennt installierte Modelle beim Start, inkl. Größe, Architektur, Quantisierung
- 🔍 **GGUF Explorer** — Header, Version, alle Key-Value-Metadaten, durchsuchbar
- 🧩 **Tensor-Browser** — jeder Tensor mit Name, dtype, Shape, Offset; echte Dequantisierung + Statistik/Histogramm für eine Wertevorschau
- 🎚️ **Quantisierungs-Analyzer** — Kreisdiagramm der Speicherverteilung, Bits pro Gewicht, Kompressionsrate vs. F32, relative Genauigkeit/Geschwindigkeit je Quant-Typ, **plus ein Bit-Layout-Diagramm**, das exakt zeigt, wie die Bytes eines einzelnen Quantisierungs-Blocks aufgeteilt sind (Skala, Sub-Skalen, gepackte Gewichte — nach dem echten ggml-Blocklayout)
- 🔡 **Tokenizer-Explorer** — alle Vokabeltokens mit ID, Byte-Hex-Darstellung, Typ, Special-Tokens (BOS/EOS/…), Suche
- 🆚 **Modellvergleich** — zwei GGUF-Dateien gegenüberstellen: Header-, Metadaten-, Tensor- und Tokenizer-Diff, farblich markiert
- 🧮 **Forward-Pass-Explorer** — rechnet Embedding + echte Transformer-Layer (RMSNorm, RoPE, GQA-Attention, SwiGLU-FFN) **mit den tatsächlichen Gewichten** durch und erklärt jeden Schritt in Klartext
- 📡 **Live-Ausführungslog** — zeigt die logischen Tensorbereiche mit Offset und Länge. Wiederholte Zeilenzugriffe einer Projektion sind zusammengefasst.
- 🔬 **Hex-Viewer mit Editiermodus** — Offset-Navigation, Hex+ASCII, blockweises Laden, Copy-on-Write-Patches mit Auto-Backup vor dem Speichern
- 📝 **Modelfile-Editor mit Lern-Sidebar** — Syntax-Highlighting, Validierung, Versionsverwaltung mit Wiederherstellung, direkter Rebuild über die Ollama-API, **plus eine erklärende Seitenleiste**, die jede Direktive (`FROM`, `SYSTEM`, `TEMPLATE`, …) und jeden `PARAMETER`-Wert (`temperature`, `top_p`, `num_ctx`, …) in Klartext erläutert — inklusive Einsteiger-Vorlage per Klick
- 💬 **Test/Chat-Panel** — Prompts direkt gegen ein Ollama-Modell senden, Streaming-Antworten, tok/s-Benchmark
- 🧱 **Plugin-Architektur** — jedes Panel ist ein austauschbares Trait-Objekt in einer Registry, kein hartcodiertes Enum
- 🌓 **Dark/Light Mode**, dockbare, frei anordenbare Panels, Tastenkürzel

## Screenshots

![GGUF Studio — Modell-Bibliothek, Tensor-Browser und Quantisierungs-Analyzer mit Kreisdiagramm und Bit-Layout-Diagramm](docs/screenshots/main-app.png)

*Modell-Bibliothek (links) mit direktem Öffnen im GGUF Explorer, Tensor-Browser mit allen 434 Tensoren einer geladenen Datei, Quantisierungs-Analyzer mit Kreisdiagramm der Speicherverteilung und Bit-Layout-Diagramm eines Q4_K-Blocks, Hex-Viewer, Modelfile-Editor mit Erklär-Sidebar — alles gleichzeitig als frei anordenbare, dockbare Panels.*

## Build & Start

```bash
git clone https://github.com/dogenc/gguf-studio.git
cd gguf-studio
cargo run --release -p gguf-studio
```

**Voraussetzungen:**
- Rust ≥ 1.75 (Edition 2021)
- Optional, aber empfohlen: eine laufende [Ollama](https://ollama.com)-Instanz unter `http://127.0.0.1:11434` für die Modell-Bibliothek, den Chat-Test und den Modelfile-Rebuild

Zum Öffnen einer GGUF-Datei: **Strg+O**, oder in der Modell-Bibliothek direkt auf **„Im GGUF Explorer öffnen“** bei einem Ollama-Modell klicken (löst den internen Blob-Pfad automatisch auf — Ollama speichert Modelle ohne `.gguf`-Endung).

## Architektur

```
crates/
  gguf-core/      GGUF-Parser: mmap, Zero-Copy, Lazy. Header, KV-Metadaten,
                  Tensortabelle, GGML-Typen inkl. K-/IQ-Quants, Dequantisierung,
                  Quant-Analyzer, Tokenizer-Extraktion, Modell-Diff.
  hexview/        Blockbasierter Hex-Reader (nur sichtbares Fenster wird
                  gelesen), Mustersuche in 4-MiB-Chunks, Copy-on-Write-Edit
                  mit Backup-Commit, für Dateien beliebiger Größe.
  ollama-client/  Async-REST-Client: list/show/generate (Streaming)/create/
                  unload, Benchmarks (tok/s), Modelfile-Validator, Auflösung
                  von Ollama-Modellnamen zu lokalen Blob-Pfaden.
  inference/      Mini-Forward-Pass-Engine: rechnet Embedding + einzelne
                  Transformer-Layer mit den echten (dequantisierten) Gewichten
                  einer geladenen Datei durch — RMSNorm, RoPE, GQA-Attention,
                  SwiGLU-FFN, Softmax — inklusive Klartext-Erklärungen je Schritt.
  app/            egui + egui_dock UI: Plugin-Registry für Panels, animierter
                  Splashscreen, Dark/Light Mode, Tastenkürzel, virtuelles
                  Scrolling überall, Tokio-Bridge (mpsc) für async → UI,
                  Backup-Modul.
```

## Performance-Prinzipien

- Die Analyse benötigt keine vollständige Heap-Kopie der Gewichte. Das Betriebssystem verwaltet die im RAM gehaltenen Dateiseiten.
- `memmap2`: das Betriebssystem lädt Pages on demand; alle Zugriffe sind Zero-Copy-Slices ins Mapping.
- UI-Listen (Metadaten, Tensoren, Hex, Tokens) rendern per `show_rows` ausschließlich sichtbare Zeilen — auch bei Millionen Einträgen bleibt die UI flüssig.
- Parsing, Netzwerk-Calls und der Forward-Pass laufen auf Tokio-Workern (`spawn_blocking` für CPU-lastige Arbeit) — die UI blockiert nie.

## Module / Panels im Detail

| Panel | Funktion |
|---|---|
| **Modell-Bibliothek** | Auto-Erkennung aller Ollama-Modelle inkl. Größe, Familie, Quantisierung; direktes Öffnen im GGUF Explorer |
| **GGUF Explorer** | Header, Version, Architektur, alle KV-Metadaten, Filter |
| **Tensor-Browser** | Name, dtype, Shape, Größe, Offset, Sprung in den Hex-Viewer; echte Wertevorschau (Dequantisierung F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q6_K u. a.) mit Min/Max/Mean/Std und Histogramm |
| **Quantisierung** | Kreisdiagramm der Speicherverteilung, Bits pro Gewicht, Kompressionsrate vs. F32, relative Genauigkeit/Geschwindigkeit je Typ, Bit-Layout-Diagramm eines einzelnen Blocks, Erklärtexte |
| **Tokenizer** | Alle Tokens mit ID, Byte-Hex-Darstellung, Typ (Normal/Control/Byte/…), Score, Special-Token-Übersicht, Suche nach Text oder ID |
| **Modellvergleich** | Zwei GGUF-Dateien gegenüberstellen: Header-, Metadaten-, Tensor- und Tokenizer-Diff, farblich markiert (geändert/nur A/nur B) |
| **Forward-Pass-Explorer** | Echte Berechnung von Embedding + 1–8 Transformer-Layern mit den tatsächlichen Modellgewichten, Schritt-für-Schritt-Erklärungen, Attention-Gewichte, Top-Token-Vorhersage |
| **Live-Ausführungslog** | Echtzeit-Liste der besuchten Tensorbereiche während des letzten Forward-Pass-Laufs (Tensor, Offset, Bytes, Grund), Zusammenfassung nach Tensor, Export als `.txt` |
| **Hex-Viewer** | Offset-Navigation, Hex+ASCII, virtuelles Scrolling, Blockladung, Bearbeitungsmodus mit Copy-on-Write-Patches + Auto-Backup vor dem Speichern |
| **Modelfile-Editor** | Syntax-Highlighting (Direktiven/Parameter/Kommentare/Strings), Validierung, Auto-Backup, Versionsverwaltung mit Wiederherstellung, direkter Rebuild via `POST /api/create` |
| **Test / Chat** | Streaming-Antworten, tok/s-Benchmark in der Statusleiste |

## Der Forward-Pass-Explorer

Das Herzstück für alle, die verstehen wollen, *wie* ein LLM tatsächlich rechnet — Antwort auf Fragen wie „was passiert eigentlich, wenn ich Hallo eingebe?“:

1. **Tokenisierung** — der Prompt wird gegen das echte Vokabular der Datei zerlegt; jedes Token bekommt seine ID, mit einer Erklärung, warum diese Zerlegung der einzige Input ist, den das Modell je sieht (nie den Rohtext selbst).
2. **Embedding-Lookup** — jede Token-ID wird zur Zeilennummer in der Embedding-Matrix; der zugehörige Datei-Ausschnitt lässt sich per Klick direkt im Hex-Viewer öffnen.
3. **RMSNorm → Q/K/V-Projektion + RoPE → Softmax-Attention (inkl. Grouped-Query-Attention) → SwiGLU-Feed-Forward → Output-Projektion** — echte Matrixmultiplikationen mit den **tatsächlichen, dequantisierten Gewichten** der geladenen Datei, keine Simulation.

**Jeder einzelne Schritt zeigt:**
- eine verständliche Klartext-Erklärung, was gerade passiert und warum
- einen echten Zahlen-Ausschnitt des Zwischenergebnisses
- Buttons **„🔎 Im Hex-Viewer zeigen“** zu jedem verwendeten Gewichtstensor — du siehst exakt den Datei-Offset und die rohen Bytes, aus denen dieser Rechenschritt seine Zahlen bezogen hat

Die Projektion des aktuellen Zwischenstands liefert Logits. Die Softmax-Funktion rechnet diese in Wahrscheinlichkeiten um. Nach wenigen Schichten ist das eine Lernansicht. Die echte Generierung im Gewichtslabor führt llama.cpp aus.

**Bewusste Grenzen** (transparent im UI dokumentiert):
- Nur 1–8 Layer werden gerechnet, nicht das komplette Modell (Performance)
- Der Tokenizer ist ein vereinfachter Greedy-Longest-Match, kein vollständiger BPE-Encoder
- Fehlende Gewichtsdecoder brechen die Lernberechnung mit einem Hinweis ab.

## Backups & Versionierung

- Vor jedem Rebuild wird das Modelfile zeitgestempelt + SHA-256-gehasht unter `<Datenverzeichnis>/gguf-studio/backups/<name>/` abgelegt und ist im Modelfile-Editor per Klick wiederherstellbar.
- Vor jedem Speichern im Hex-Editor wird die Originaldatei nach `<Datenverzeichnis>/gguf-studio/backups/files/` kopiert, bevor Copy-on-Write-Patches auf die Platte geschrieben werden.

## Plugin-Architektur

Jedes Panel implementiert das `PanelPlugin`-Trait (`app/src/plugin.rs`) und wird in einer `PluginRegistry` unter einer stabilen String-ID registriert. Das Dock referenziert Panels nur über diese ID — neue Panels (auch künftig dynamisch geladene Erweiterungen) hängen sich per `PluginRegistry::register` ein, ohne dass Kernmodule geändert werden müssen.

## Roadmap

- [ ] Vollständiger BPE/SentencePiece-Tokenizer statt Greedy-Match
- [ ] Exakte Dequantisierungs-Dekoder für alle IQ-/K-Quant-Typen
- [ ] Forward-Pass über das komplette Modell (alle Layer) mit Fortschrittsanzeige
- [ ] Export von Modellvergleichen als Markdown/HTML-Report
- [ ] Dynamisch ladbare Plugins (externe `.dll`/`.so`) über die bestehende Registry

Beiträge zu jedem dieser Punkte sind willkommen — siehe [Mitwirken](#mitwirken).

## Mitwirken

Issues und Pull Requests sind willkommen. Bevor du eine größere Änderung startest, leg gerne kurz ein Issue an, um die Richtung abzustimmen. Bitte:

1. Fork erstellen, Feature-Branch anlegen
2. `cargo fmt` und `cargo clippy --workspace` sauber halten
3. PR mit kurzer Beschreibung, was und warum

## Lizenz

Dieses Projekt steht unter **MIT OR Apache-2.0** — wähle die für dich passende Lizenz:
[LICENSE-MIT](LICENSE-MIT) · [LICENSE-APACHE](LICENSE-APACHE)

## Über dieses Projekt & KI-Mitentwicklung

GGUF Studio ist mit Unterstützung von KI (Claude, Anthropic + KIMI) entstanden — vom ersten Grundgerüst bis zu den Panels, der Inferenz-Engine und diesem README. Das ist hier kein Kleingedrucktes, sondern offen so gedacht: Idee, Architekturentscheidungen und Richtung kommen vom menschlichen Maintainer, die KI hilft beim Umsetzen, Erklären und Verbessern.

Wenn dir beim Lesen des Codes etwas komisch vorkommt, eine Erklärung nicht stimmt oder eine Idee für ein neues Panel/Feature im Kopf herumspukt: das ist genau der Punkt dieses Projekts. Kein Ansatz ist zu unausgereift, um ihn zu notieren — ob per Issue, PR oder einfach als Nachricht an die KI beim Weiterentwickeln. Lieber ausprobieren, anpassen, wieder verwerfen, als aus Scheu vor "falschen" Ideen gar nichts zu versuchen.

---

<div align="center">

Gebaut mit 🦀 Rust, [egui](https://github.com/emilk/egui) und [egui_dock](https://github.com/Adanos020/egui_dock) — für alle, die lokale LLMs nicht nur benutzen, sondern verstehen wollen.

</div>
