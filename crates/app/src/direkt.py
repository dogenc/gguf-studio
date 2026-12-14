"""Ein einzelner lokaler Inferenzlauf. Ein- und Ausgabe als UTF-8-JSON."""
import json
import sys


def sende(**daten):
    print(json.dumps(daten, ensure_ascii=True), flush=True)


def lauf():
    from llama_cpp import Llama

    auftrag = json.loads(sys.stdin.buffer.readline())
    modell = Llama(
        model_path=auftrag["datei"],
        n_ctx=auftrag["kontext"],
        n_batch=32,
        n_ubatch=32,
        n_gpu_layers=0,
        offload_kqv=False,
        use_mmap=True,
        use_mlock=False,
        verbose=False,
    )
    sende(bereit=True)
    optionen = dict(max_tokens=auftrag["limit"], temperature=0.0, stream=True)
    if auftrag["roh"]:
        antwort = modell.create_completion(prompt=auftrag["verlauf"][-1]["content"], **optionen)
    else:
        if not modell.metadata.get("tokenizer.chat_template"):
            raise ValueError("Keine Chatvorlage im Modell. Modus Textfortsetzung wählen.")
        antwort = modell.create_chat_completion(messages=auftrag["verlauf"], **optionen)
    ende = None
    for paket in antwort:
        wahl = paket["choices"][0]
        text = wahl.get("text") or wahl.get("delta", {}).get("content")
        if text:
            sende(text=text)
        ende = wahl.get("finish_reason") or ende
    sende(ende=ende or "stop")


if __name__ == "__main__":
    try:
        lauf()
    except ModuleNotFoundError as e:
        sende(fehler=f"Python-Paket fehlt: {e.name}. Einrichtung siehe README.")
        sys.exit(1)
    except Exception as e:
        sende(fehler=str(e)[:800])
        sys.exit(1)
