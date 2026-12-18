<div align="center">

<h1 align="center">
  <img src="docs/readme/banner.png" width="100%" alt="GGUF Studio · DGKN@Labs">
</h1>

**Große KI-Modelle auch auf kleinen PCs verstehen.**

<p align="center">
  <a href="Cargo.toml"><img src="docs/readme/version.svg" alt="VERSION 0.3.0"></a>
  <a href="https://www.rust-lang.org/"><img src="docs/readme/language.svg" alt="Rust 1.95+"></a>
  <a href="https://github.com/dogenc/gguf-studio/releases/tag/v0.3.0"><img src="docs/readme/download.svg" alt="WIN x64 Download"></a>
  <a href="#lizenz"><img src="docs/readme/license.svg" alt="MIT / Apache-2.0"></a>
</p>

[![CI](https://github.com/dogenc/gguf-studio/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/dogenc/gguf-studio/actions/workflows/ci.yml)

[Erste Schritte](#erste-schritte) · [Speicher](#wie-große-modelle-auf-kleine-rechner-passen) · [Direktchat](#direktchat-einrichten) · [Prüfprotokoll](docs/PRUEFUNG.md)

</div>

Das Ziel von DGKN@Labs ist, **jede GGUF-Datei auf möglichst einfacher Hardware untersuchen zu können**. Du kannst herausfinden, wie ein Modell aufgebaut ist, welche Zahlen es speichert und wie viel Platz sie brauchen. Die Standardanalyse liest die Datei abschnittsweise. Für die Gewichte braucht sie keinen Grafikspeicher. Es gibt keine feste Grenze bei 7B, 8B oder Q4.

![Modellsteckbrief von Qwen2.5 mit Speicherangaben und tatsächlich vorhandenen Gewichtsformaten](docs/screenshots/ansicht-0.jpg)

## Erste Schritte

1. [Windows-ZIP für Version 0.3.0 herunterladen](https://github.com/dogenc/gguf-studio/releases/download/v0.3.0/gguf-studio-0.3.0-windows-x86_64.zip), entpacken und **gguf-studio.exe** starten. Die enthaltene SHA256SUMS.txt lässt sich mit `Get-FileHash .\gguf-studio.exe -Algorithm SHA256` vergleichen.
2. Deine lokale Datei auf das Fenster ziehen oder **Strg+O** drücken. Die Datei bleibt auf deinem Computer. Für die Analyse brauchst du weder Python noch Ollama, einen API-Schlüssel oder ein Konto.
3. Im **Überblick** siehst du die gespeicherten Werte, den Aufbau und die Speicheranforderungen. **Bericht kopieren** legt die Zusammenfassung in der Zwischenablage ab. Prüfe Dateiname und enthaltene Metadaten vor der Weitergabe.
4. Unter **Gewichte ansehen** einen Eintrag wählen. Probier als Suche `attn_q` oder `blk.2.` aus. Einzelne Balken lassen sich anklicken. **Originalbytes** zeigt den zugehörigen Dateiausschnitt.
5. **Chat testen** ist optional. Erst beim Senden wird für den Direktchat ein lokaler Modellprozess gestartet. Dafür ist die [einmalige Einrichtung](#direktchat-einrichten) erforderlich.

## Wie große Modelle auf kleine Rechner passen

Stell dir ein Buch mit einem Inhaltsverzeichnis vor. Um eine bestimmte Tabelle anzusehen, brauchst du die Seitenzahl und die betreffende Seite. GGUF speichert die Positionen der Gewichtstabellen im Dateikopf. Studio nutzt diese Adressen.

| Schritt | Was der Leser tut |
| --- | --- |
| Öffnen | Liest mit einem 64-KiB-Puffer, überspringt große Listen und behält ausgewählte, gekürzte Metadaten. |
| Zählen | Geht die Tensorbeschreibungen nacheinander durch und summiert ihre Größen. Die Gewichte werden dafür nicht entpackt. |
| Blättern | Zeigt bis zu 32 Tensoren pro Seite. Eine Suche liest das Verzeichnis erneut. Das spart RAM und kann mehr Zeit kosten. |
| Untersuchen | Springt zur ausgewählten Adresse und entpackt bei unterstützten Formaten einen einzelnen Block. |
| Chatten | Führt das Modell aus. Dabei werden zusätzlich Gewichtsseiten, Rechenpuffer und der Zwischenspeicher des Gesprächs benötigt. |

**64 KiB ist die Größe des Lesepuffers.** Fenster, Schriftarten und Betriebssystem brauchen zusätzlich Speicher. Der separate Textleser konnte unter Linux mit einem Prozesslimit von 16 MiB zwei echte Modelle und eine künstliche 128-GiB-Testdatei untersuchen. Die grafische Anwendung und der Chat wurden ohne dieses Limit getestet. [Messungen und Grenzen](docs/PRUEFUNG.md)

### 8B, Q4, RAM und VRAM in einfachen Worten

- **8B** steht für ungefähr acht Milliarden Parameter. Ein Parameter ist eine Zahl. Ein Tensor fasst viele Zahlen zusammen.
- **Q4** bedeutet, dass viele Werte mit ungefähr vier Bit gespeichert sind. Acht Milliarden Werte mit genau vier Bit ergeben vier GB. Skalen, Metadaten und höher aufgelöste Gewichte kommen dazu.
- **RAM** ist der Arbeitsspeicher deines PCs. **VRAM** ist der Speicher der Grafikkarte. Für die Analyse bleiben die Gewichte auf dem Datenträger. Die grafische Oberfläche braucht eine funktionierende Grafikausgabe.
- **Token** sind Textbausteine. Der Kontext bestimmt, wie viele davon gemeinsam verarbeitet werden. Die KV-Schätzung bezieht sich nur auf den Zwischenspeicher für Aufmerksamkeit bei unterstützten Architekturen.

![Einzelne Gewichte und Erklärung der gewählten Tabelle](docs/screenshots/ansicht-1.jpg)

Im Beispiel enthält die Datei mit dem Namen Q4_K_M unter anderem Q5_0, Q6_K und Q8_0. Die Anzeige berechnet die Anteile aus den tatsächlichen Tensoren. Eine einzelne Zahl verrät weder eine konkrete Antwort noch ein bestimmtes Trainingsbeispiel.

### Was bedeutet „uncensored“?

Auch so bezeichnete Dateien lassen sich öffnen. Die App prüft Dateiname, Modellname, Feinabstimmung und Beschreibung auf Hinweise. Diese Bezeichnungen stammen vom Herausgeber. Eine Chatvorlage kann zusätzliche Anweisungen enthalten. Ein Modell kann je nach Frage und Laufzeit unterschiedlich reagieren. Eine eindeutige Einstufung allein aus Gewichten wäre unzuverlässig.

Für einen fairen Vergleich dieselbe Frage mit gleichem Kontext und Antwortlimit stellen. Vor jeder neuen Versuchsrunde **Neuer Test** wählen. Prüfe die Antworten anhand bekannter Fakten.

## Direktchat einrichten

![Echte deutsche Modellantwort aus Qwen2.5 im CPU-Test](docs/screenshots/ansicht-2.jpg)

Der Direktchat verwendet [llama-cpp-python](https://llama-cpp-python.readthedocs.io/en/latest/) mit null GPU-Layern, 32 Token pro Rechenpaket und dateigestütztem Speicherzugriff. Pro Frage startet ein eigener lokaler Prozess. Studio übergibt den Gesprächsverlauf per Standardeingabe. Es gibt keinen externen Chatdienst. Die Installation benötigt Internet. Verwende vertrauenswürdige Modelle und aktuelle Laufzeiten.

**Windows** · Installiere [Python 3.12 für 64 Bit](https://www.python.org/downloads/windows/) mit dem Python-Launcher. Öffne PowerShell als normaler Benutzer und führe diese Zeilen aus.

```powershell
$ziel = Join-Path $env:LOCALAPPDATA 'GGUF-Studio\chat'
py -3.12 -m venv $ziel
& "$ziel\Scripts\python.exe" -m pip install --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python==0.3.38
```

Studio erkennt diesen Ordner automatisch. Bei einer anderen Installation kannst du vor dem Start `GGUF_PYTHON` auf die vollständige python.exe setzen. Wenn kein passendes Binärpaket verfügbar ist, nutze die Installationsanleitung des Anbieters.

**Linux** · Im Projektverzeichnis ausführen.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python==0.3.38
export GGUF_PYTHON="$PWD/.venv/bin/python"
cargo run --release --locked -p gguf-studio
```

**Startwerte** · Probiere 512 Token Kontext und 64 Antworttoken. Bei knappem Speicher den Kontext verkleinern. Bei zu langem Gespräch neu beginnen. Ohne eingebettete Chatvorlage vor der ersten Frage **Textfortsetzung** wählen. Dabei zählt nur der aktuelle Text.

Auch mit diesen Einstellungen muss die Laufzeit Architektur und Quantisierung unterstützen. Bei großen Modellen können pro ausgegebenem Token viele GB von der SSD gelesen werden. Der Chat kann langsam werden oder wegen Speichermangel abbrechen. Ein reines Embedding-Modell ist kein Chatmodell.

## Kompatibilität und Werkbank

- Der einfache Leser verarbeitet die Struktur von Little-Endian-GGUF. Geprüft wurde Version 3. Unbekannte Architekturen lassen sich auf Dateiebene untersuchen. Bei unbekannter Kodierung bleiben die Typnummer und Rohbytes sichtbar. Bei unlesbarem Header steht eine Rohansicht in Schritten von 256 Byte bereit.
- Unterstützte Werteformate sind F32, F16, BF16, F64, I8/16/32/64, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, Q8_K, IQ4_NL und IQ4_XS. Zahlen werden als f32 angezeigt. Unbekannte Formate erhalten keine Ersatzwerte.
- Bei aufgeteilten GGUF-Modellen gilt der Steckbrief für den gewählten Teil. Für den Chat alle Teile im selben Ordner ablegen und den ersten Teil öffnen. Die installierte Laufzeit muss das Teilformat unterstützen.
- **Gewichtslabor** und **Werkbank** sind erweiterte Ansichten. Sie laden die vollständigen Metadaten und den Tensorindex und verwenden Memory-Mapping. Auf sehr kleinen PCs bei der einfachen Ansicht bleiben.
- Im Gewichtslabor führt die Dateikarte zu einem Block. **Tensor vollständig prüfen** verarbeitet höchstens 16.384 Werte pro Abschnitt. Der Lauf zeigt Extremwerte, Mittelwert, nicht endliche Werte und den SHA‑256-Hash des Tensorbereichs. Der größte Betrag ist direkt anwählbar.
- Die Werkbank bietet Metadaten, Tokenizer, Quantisierung, Vergleich, Hex-Editor, Modelfile-Versionen, Ollama-Bibliothek und einen Lern-Forward-Pass. Der berechnet Projektionen zeilenweise und prüft vorab den geschätzten Arbeitsspeicher. Vereinfachte Tokenisierung und wenige Schichten begrenzen die Aussagekraft. Das Protokoll zeigt logische Bereiche, keine physischen SSD-Zugriffe.
- Die optionale Ollama-Anbindung fragt den lokalen Dienst auf Port 11434 ab. Der Ollama-Chat verwendet das dort gewählte Modell. Der Direktchat verwendet die geöffnete Datei.
- Vor Hex-Änderungen genug freien Speicher für die vollständige Sicherung einplanen. Modelle niemals parallel in anderen Programmen verändern. Der Standardleser schreibt nichts in die Modelldatei.

<details>
<summary>Erweiterte Ansichten anzeigen</summary>

![Gewichtslabor mit SmolLM2](docs/screenshots/gewichtslabor.jpg)

![Dockbare Werkbank](docs/screenshots/main-app.png)

![Forward-Pass mit RAM-Prüfung](docs/screenshots/forward-pass.png)

</details>

## Selbst bauen

Rust 1.95 oder neuer und eine 64-Bit-Umgebung verwenden. Die [CI-Konfiguration](.github/workflows/ci.yml) zeigt die benötigten Linux-Pakete.

```bash
git clone --branch v0.3.0 https://github.com/dogenc/gguf-studio.git
cd gguf-studio
cargo test --locked --workspace
cargo run --release --locked -p gguf-studio
```

**Ohne grafische Oberfläche** genügt der separate Textleser. Er ist im Quellcode enthalten und lässt sich unabhängig von der Desktop-App bauen.

```bash
cargo run --release --locked -p gguf-core --bin gguf-lesen -- modell.gguf
```

## Lizenz

DGKN@Labs · [MIT](LICENSE-MIT) oder [Apache 2.0](LICENSE-APACHE). Modelle und externe Laufzeiten haben eigene Bedingungen. Die Angaben aus einer Modelldatei sind ungeprüfte Herstellerangaben.

Die Entwicklung wurde durch KI-Werkzeuge unterstützt. Fehlerberichte bitte mit Studio-Version, Betriebssystem, GGUF-Version, Gewichtsformat und der genauen Fehlermeldung einreichen. Private Modelle und Gesprächsverläufe sind dafür nicht erforderlich.
