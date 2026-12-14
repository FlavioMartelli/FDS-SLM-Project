from __future__ import annotations
 
import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
 
 
# --------------------------------------------------
# CONFIGURAZIONE
# --------------------------------------------------
 
SPLITS = ("train", "dev", "test")

# Campi di provenienza copiati, se presenti, da ogni record della fonte.
# In FineWeb-2 servono a ricostruire URL/dump di origine e a controllare
# a posteriori eventuali contaminazioni con i benchmark.
CAMPI_PROVENIENZA = ("url", "dump", "date", "minhash_cluster_size")

# Colonne lette dai file Parquet della fonte (oltre al campo testo).
COLONNE_EXTRA = ("id", *CAMPI_PROVENIENZA)

# Campionamento: row group Parquet scelti in modo uniforme e senza reinserimento
# su TUTTI i file della fonte, letti un file alla volta, poi mescolati con un
# buffer. Sostituisce lo shuffle in streaming di datasets, che interlacciando
# 10 file aperti cresceva oltre 10 GB di RAM (ucciso dall'OOM killer in WSL) e
# avrebbe preso tutti i documenti dall'inizio di pochi file.
MARGINE_CAMPIONE = 1.05  # righe campionate = max_docs x margine
 
SPAZI = re.compile(r"\s+")
 
RIGHE_DA_RIMUOVERE = re.compile(
    r"^(home|homepage|menu|navigation|"
    r"privacy policy|cookie policy|"
    r"accept all cookies|subscribe now|"
    r"sign in|log in|advertisement|"
    r"pubblicità|accetta tutti i cookie|"
    r"accedi|registrati|iscriviti alla newsletter)$",
    re.IGNORECASE,
)
 
# Soglie del filtro linguistico: usate dalla funzione E scritte nei metadati,
# così i numeri nel report coincidono sempre con quelli applicati.
LUNGHEZZA_MIN_PARAGRAFO = 40     # caratteri; i paragrafi più corti non vengono classificati da soli
SOGLIA_ITALIANO = 0.80           # quota minima di testo in italiano per tenere il documento
SOGLIA_INGLESE_MASSIMA = 0.10    # quota massima di testo in inglese ammessa
SOGLIA_MULTILINGUA = 0.50        # sopra questa quota di italiano (ma sotto 0.80) -> "multilingua"
SOGLIA_ALTRA_LINGUA = 0.80       # quota minima per etichettare "inglese" o "altra_lingua"
 
 
def crea_detector(veloce: bool):
    """
    Importa lingua solo qui: senza --filtro-lingua la libreria non serve
    e non va nemmeno installata.
 
    Riconosce tutte le lingue supportate da lingua (75), non solo IT ed EN:
    con due sole lingue un testo spagnolo o francese verrebbe etichettato
    per forza come italiano o inglese.
    """
    global Language
    from lingua import Language as _Language, LanguageDetectorBuilder
    Language = _Language
 
    builder = LanguageDetectorBuilder.from_all_languages()
    if veloce:
        builder = builder.with_low_accuracy_mode()
    return builder.build()
 
 
detector = None  # creato in main() solo con --filtro-lingua
Language = None  # importato da crea_detector()
 
 
# --------------------------------------------------
# NORMALIZZAZIONE
# --------------------------------------------------
 
def normalizza(testo: str) -> str:
    """Normalizza gli spazi senza modificare il contenuto."""
    return SPAZI.sub(" ", testo).strip()
 
 
# --------------------------------------------------
# PULIZIA PUBBLICITÀ E NAVIGAZIONE
# --------------------------------------------------
 
def pulisci_contenuto(testo: str):
    """
    Rimuove righe che corrispondono esattamente a elementi
    comuni di navigazione e pubblicità.
 
    Non elimina parole isolate all'interno di frasi.
    """
    righe = testo.splitlines()
    mantenute = []
    rimosse = 0
 
    for riga in righe:
        pulita = riga.strip()
 
        if not pulita:
            mantenute.append("")
            continue
 
        if RIGHE_DA_RIMUOVERE.fullmatch(pulita):
            rimosse += 1
            continue
 
        mantenute.append(riga)
 
    return "\n".join(mantenute), rimosse
 
 
# --------------------------------------------------
# RICONOSCIMENTO LINGUISTICO
# --------------------------------------------------
 
def controlla_lingua(testo: str):
    """
    Classifica il documento in base alla lingua dei paragrafi.
 
    Le proporzioni sono calcolate sulla lunghezza dei paragrafi.
    Le soglie sono le costanti in cima al file.
    """
    paragrafi = [
        p.strip()
        for p in testo.splitlines()
        if len(p.strip()) >= LUNGHEZZA_MIN_PARAGRAFO
    ]
 
    # Documento fatto solo di righe corte (elenchi, ricette, poesie...):
    # invece di scartarlo, si classifica il testo intero in un colpo solo.
    if not paragrafi:
        intero = normalizza(testo)
        paragrafi = [intero] if intero else []
 
    italiano = 0
    inglese = 0
    altre_lingue = 0
    non_classificato = 0
 
    for paragrafo in paragrafi:
        lingua = detector.detect_language_of(paragrafo)
        lunghezza = len(paragrafo)
 
        if lingua == Language.ITALIAN:
            italiano += lunghezza
        elif lingua == Language.ENGLISH:
            inglese += lunghezza
        elif lingua is not None:
            altre_lingue += lunghezza
        else:
            non_classificato += lunghezza
 
    totale = italiano + inglese + altre_lingue + non_classificato
 
    if totale == 0:
        return "non_classificato"
 
    quota_italiano = italiano / totale
    quota_inglese = inglese / totale
    quota_altre = altre_lingue / totale
 
    if quota_italiano >= SOGLIA_ITALIANO and quota_inglese <= SOGLIA_INGLESE_MASSIMA:
        return "italiano"
 
    if quota_italiano >= SOGLIA_MULTILINGUA:
        return "multilingua"
 
    if quota_inglese >= SOGLIA_ALTRA_LINGUA:
        return "inglese"
 
    if quota_altre >= SOGLIA_ALTRA_LINGUA:
        return "altra_lingua"
 
    return "altro"
 
 
# --------------------------------------------------
# ASSEGNAZIONE TRAIN / DEV / TEST
# --------------------------------------------------
 
def scegli_split(
    testo_norm: str,
    dev_percent: float,
    test_percent: float,
    salt: str,
) -> str:
    """Assegna deterministicamente il documento a uno split."""
 
    digest = hashlib.sha256(
        (salt + testo_norm).encode("utf-8")
    ).digest()
 
    valore = int.from_bytes(digest[:8], "big") / 2**64 * 100
 
    if valore < test_percent:
        return "test"
 
    if valore < test_percent + dev_percent:
        return "dev"
 
    return "train"
 
 
# --------------------------------------------------
# ARGOMENTI
# --------------------------------------------------
 
def parse_args():
    p = argparse.ArgumentParser(
        description="Prepara il corpus italiano MiniPLE Track F."
    )
 
    p.add_argument("--out-dir", type=Path, required=True)
 
    p.add_argument("--dev-percent", type=float, default=5.0)
    p.add_argument("--test-percent", type=float, default=5.0)
 
    p.add_argument(
        "--max-docs",
        type=int,
        required=True,
        help="Numero massimo di documenti letti dalla fonte.",
    )
 
    p.add_argument("--min-chars", type=int, default=200)
 
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--shuffle-buffer", type=int, default=100000,
                   help="Documenti nel buffer di mescolamento dopo la lettura dei row group.")
    p.add_argument("--salt", default="miniple-trackF-v1")
 
    p.add_argument(
        "--filtro-lingua",
        action="store_true",
        help="Riattiva il controllo della lingua con lingua. FineWeb-2 ita_Latn "
             "è già filtrato sull'italiano, quindi di default è spento.",
    )
 
    p.add_argument(
        "--lingua-veloce",
        action="store_true",
        help="Modalità a bassa precisione di lingua: molto più veloce, "
             "meno affidabile sui testi corti. Annotatelo nel report.",
    )
 
    p.add_argument(
        "--dataset",
        default="HuggingFaceFW/fineweb-2",
    )
 
    p.add_argument("--config", default="ita_Latn")
    p.add_argument("--split", default="train")
    p.add_argument("--revision", default="main")
    p.add_argument("--text-field", default="text")
 
    p.add_argument(
        "--input-jsonl",
        type=Path,
        default=None,
        help="File JSONL locale per prove.",
    )
 
    args = p.parse_args()
 
    if args.dev_percent <= 0 or args.test_percent <= 0:
        p.error("Dev e test devono essere maggiori di zero.")
 
    if args.dev_percent + args.test_percent >= 100:
        p.error("La somma delle percentuali deve essere inferiore a 100.")
 
    if args.max_docs <= 0:
        p.error("--max-docs deve essere positivo.")
 
    if args.min_chars < 0:
        p.error("--min-chars non può essere negativo.")
 
    if args.shuffle_buffer <= 0:
        p.error("--shuffle-buffer deve essere positivo.")
 
    if args.lingua_veloce and not args.filtro_lingua:
        p.error("--lingua-veloce si usa solo insieme a --filtro-lingua.")
 
    return args
 
 
# --------------------------------------------------
# LETTURA DATASET
# --------------------------------------------------
 
def risolvi_commit(dataset: str, revision: str) -> str:
    from huggingface_hub import HfApi
 
    info = HfApi().dataset_info(dataset, revision=revision)
 
    if not info.sha:
        raise RuntimeError("Impossibile identificare il commit del dataset.")
 
    return info.sha
 
 
def estrai_provenienza(record: dict) -> dict:
    return {
        k: record[k]
        for k in CAMPI_PROVENIENZA
        if k in record and record[k] is not None
    }


def versioni_librerie() -> dict:
    """Versioni delle librerie che leggono la fonte, registrate nei metadati."""
    from importlib import metadata as md

    versioni = {"python": platform.python_version()}
    for nome in ("datasets", "huggingface_hub", "pyarrow", "lingua-language-detector"):
        try:
            versioni[nome] = md.version(nome)
        except md.PackageNotFoundError:
            versioni[nome] = None
    return versioni


def leggi_documenti(args, commit: str | None, registro: dict):
 
    if args.input_jsonl is not None:
 
        with args.input_jsonl.open(encoding="utf-8") as f:
            for riga in f:
 
                if riga.strip():
                    record = json.loads(riga)
                    testo = record.get(args.text_field)
 
                    if isinstance(testo, str):
                        yield record.get("id"), testo, estrai_provenienza(record)
 
        return
 
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    file_parquet = elenca_file_parquet(args.dataset, args.config, args.split, commit)
    percorsi = [f"datasets/{args.dataset}@{commit}/{f}" for f in file_parquet]

    print(f"Lettura dei footer di {len(percorsi)} file Parquet...", flush=True)
    righe_per_file = []
    for percorso in percorsi:
        with fs.open(percorso, "rb") as h:
            meta = pq.ParquetFile(h).metadata
            righe_per_file.append([meta.row_group(g).num_rows for g in range(meta.num_row_groups)])

    piano = campiona_gruppi(righe_per_file, args.max_docs, args.seed)
    registro.update({
        "metodo": "row group Parquet uniformi senza reinserimento su tutti i file; "
                  "un file alla volta; buffer di mescolamento",
        "file_parquet": file_parquet,
        "row_group_totali": sum(len(r) for r in righe_per_file),
        "righe_totali_fonte": sum(sum(r) for r in righe_per_file),
        "row_group_pianificati": sum(len(g) for _, g in piano),
        "piano": [[f, g] for f, gruppi in piano for g in gruppi],
        "shuffle_buffer": args.shuffle_buffer,
    })
    print(f"Campionati {registro['row_group_pianificati']:,} row group su "
          f"{registro['row_group_totali']:,} ({registro['righe_totali_fonte']:,} documenti nella fonte)",
          flush=True)

    colonne = [args.text_field, *COLONNE_EXTRA]
    record_letti = leggi_gruppi_parquet(fs, percorsi, piano, colonne)
    for record in mescola_con_buffer(record_letti, args.shuffle_buffer, random.Random(args.seed)):
        testo = record.get(args.text_field)

        if isinstance(testo, str):
            yield record.get("id"), testo, estrai_provenienza(record)


def elenca_file_parquet(dataset: str, config: str, split: str, commit: str) -> list[str]:
    """File Parquet della configurazione/split, nell'ordine stabile del repository (layout FineWeb-2)."""
    from huggingface_hub import HfApi

    prefisso = f"data/{config}/{split}/"
    file = sorted(
        f for f in HfApi().list_repo_files(dataset, repo_type="dataset", revision=commit)
        if f.startswith(prefisso) and f.endswith(".parquet")
    )
    if not file:
        raise RuntimeError(f"Nessun file Parquet in {dataset}@{commit}/{prefisso}")
    return file


def campiona_gruppi(righe_per_file, max_docs: int, seed: int, margine: float = MARGINE_CAMPIONE):
    """
    Sceglie row group uniformemente e senza reinserimento finché le righe coprono
    max_docs x margine. Restituisce [(indice_file, [row_group, ...]), ...] con i
    file in ordine casuale e i row group in ordine casuale dentro ogni file.
    """
    rng = random.Random(seed)
    coppie = [(f, g) for f, righe in enumerate(righe_per_file) for g in range(len(righe))]
    rng.shuffle(coppie)

    per_file: dict[int, list[int]] = {}
    totale = 0
    for f, g in coppie:
        if totale >= max_docs * margine:
            break
        per_file.setdefault(f, []).append(g)
        totale += righe_per_file[f][g]

    ordine_file = sorted(per_file)
    rng.shuffle(ordine_file)
    return [(f, per_file[f]) for f in ordine_file]


def leggi_gruppi_parquet(fs, percorsi, piano, colonne):
    """Legge i row group del piano aprendo un solo file alla volta (memoria limitata)."""
    import pyarrow.parquet as pq

    for f, gruppi in piano:
        with fs.open(percorsi[f], "rb") as h:
            pf = pq.ParquetFile(h)
            for g in gruppi:
                yield from pf.read_row_group(g, columns=colonne).to_pylist()


def mescola_con_buffer(elementi, dimensione: int, rng: random.Random):
    """Mescolamento deterministico con buffer di dimensione fissa."""
    buffer = []
    for elemento in elementi:
        if len(buffer) < dimensione:
            buffer.append(elemento)
            continue
        i = rng.randrange(dimensione)
        yield buffer[i]
        buffer[i] = elemento
    rng.shuffle(buffer)
    yield from buffer
 
 
# --------------------------------------------------
# HASH FILE
# --------------------------------------------------
 
def sha256_file(path: Path) -> str:
 
    h = hashlib.sha256()
 
    with path.open("rb") as f:
        for blocco in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blocco)
 
    return h.hexdigest()
 
 
# --------------------------------------------------
# PROGRAMMA PRINCIPALE
# --------------------------------------------------
 
def main():
    global detector
 
    args = parse_args()
 
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(
            f"La cartella {args.out_dir} non è vuota. "
            "Scegli una nuova cartella."
        )
 
    args.out_dir.mkdir(parents=True, exist_ok=True)
 
    if args.filtro_lingua:
        detector = crea_detector(args.lingua_veloce)
 
    commit = (
        None
        if args.input_jsonl
        else risolvi_commit(args.dataset, args.revision)
    )
 
    print("Preparazione corpus italiano MiniPLE Track F", flush=True)
    print(f"Dataset: {args.dataset}", flush=True)
    print(f"Configurazione: {args.config}", flush=True)
    print(f"Commit: {commit}", flush=True)
    print(f"Seed: {args.seed}", flush=True)
    print(f"Documenti massimi: {args.max_docs:,}", flush=True)
    print(f"Filtro lingua: {'attivo' if args.filtro_lingua else 'spento'}", flush=True)
 
    temporanei = {
        s: args.out_dir / f"{s}.jsonl.gz.tmp"
        for s in SPLITS
    }
 
    definitivi = {
        s: args.out_dir / f"{s}.jsonl.gz"
        for s in SPLITS
    }
 
    raw_files = {}
    text_files = {}
 
    conteggi = {
        s: {
            "documenti": 0,
            "caratteri": 0,
            "byte_utf8": 0,
        }
        for s in SPLITS
    }
 
    scartati_lingua = Counter()
    registro_campionamento = {}
 
    visti = set()
 
    letti = 0
    corti = 0
    vuoti = 0
    duplicati = 0
    righe_rimosse = 0
 
    inizio = time.time()
 
    try:
 
        for s in SPLITS:
 
            raw = temporanei[s].open("wb")
            raw_files[s] = raw
 
            gz = gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw,
                mtime=0,
            )
 
            text_files[s] = io.TextIOWrapper(
                gz,
                encoding="utf-8",
            )
 
        documenti = leggi_documenti(args, commit, registro_campionamento)
        for doc_id, testo_originale, provenienza in documenti:
 
            # Limite e avanzamento PRIMA dei filtri: i "continue" qui sotto
            # non devono saltarli, altrimenti --max-docs non viene rispettato.
            if letti >= args.max_docs:
                break
 
            letti += 1
 
            if letti % 10000 == 0:
 
                print(
                    f"Letti: {letti:,} | "
                    f"Train: {conteggi['train']['documenti']:,} | "
                    f"Dev: {conteggi['dev']['documenti']:,} | "
                    f"Test: {conteggi['test']['documenti']:,} | "
                    f"{time.time() - inizio:,.0f} s",
                    flush=True,
                )
 
            # 1. Pulizia pubblicità e navigazione.
            testo, righe = pulisci_contenuto(testo_originale)
            righe_rimosse += righe
 
            # 2. Normalizzazione.
            testo_norm = normalizza(testo)
 
            if not testo_norm:
                vuoti += 1
                continue
 
            if len(testo_norm) < args.min_chars:
                corti += 1
                continue
 
            # 3. Deduplicazione esatta (prima della lingua: costa pochissimo
            #    e risparmia il riconoscimento linguistico sui duplicati).
            chiave = hashlib.sha256(
                testo_norm.encode("utf-8")
            ).digest()
 
            if chiave in visti:
                duplicati += 1
                continue
 
            visti.add(chiave)
 
            # 4. Filtraggio linguistico (solo con --filtro-lingua).
            if args.filtro_lingua:
                lingua = controlla_lingua(testo)
 
                if lingua != "italiano":
                    scartati_lingua[lingua] += 1
                    continue
 
            # 5. Assegnazione dello split.
            split = scegli_split(
                testo_norm,
                args.dev_percent,
                args.test_percent,
                args.salt,
            )
 
            # 6. Scrittura documento.
            record = {
                "id": doc_id,
                "text": testo,
                **provenienza,
            }
 
            text_files[split].write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
 
            c = conteggi[split]
 
            c["documenti"] += 1
            c["caratteri"] += len(testo)
            c["byte_utf8"] += len(testo.encode("utf-8"))
 
        # Chiude lo stream: con --max-docs il lettore in streaming resta aperto
        # (thread di download attivi) e farebbe crashare l'interprete in uscita.
        documenti.close()

        # Chiusura dei file.
        for s in SPLITS:
            text_files[s].close()
            raw_files[s].close()
 
        # Rinomina solo dopo la corretta chiusura.
        for s in SPLITS:
            os.replace(temporanei[s], definitivi[s])
 
    except BaseException:
 
        for f in text_files.values():
            if not f.closed:
                f.close()
 
        for f in raw_files.values():
            if not f.closed:
                f.close()
 
        for path in temporanei.values():
            if path.exists():
                path.unlink()
 
        raise
 
    # --------------------------------------------------
    # METADATI
    # --------------------------------------------------
 
    metadata = {
 
        "esperimento": "MiniPLE Track F - Italian corpus",
        "comando": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "versioni": versioni_librerie(),
 
        "fonte": {
            "dataset": None if args.input_jsonl else args.dataset,
            "config": args.config,
            "split_sorgente": args.split,
            "commit": commit,
            "input_jsonl": (
                str(args.input_jsonl)
                if args.input_jsonl
                else None
            ),
            "campo_testo": args.text_field,
            "licenza": None if args.input_jsonl else "ODC-By 1.0 (FineWeb-2; rispettare anche i termini di Common Crawl)",
            "campi_provenienza": list(CAMPI_PROVENIENZA),
            "deduplicazione_fonte": (
                None if args.input_jsonl else
                "FineWeb-2 applica deduplicazione MinHash per lingua: i quasi-duplicati "
                "sono già in gran parte rimossi prima dello split"
            ),
        },
 
        "campionamento": {
            "max_documenti_letti": args.max_docs,
            "seed": args.seed,
            "colonne_lette": None if args.input_jsonl else [args.text_field, *COLONNE_EXTRA],
            **registro_campionamento,
        },
 
        "filtri": {
            "min_caratteri": args.min_chars,
            "filtro_lingua_attivo": args.filtro_lingua,
            "lingua_gia_filtrata_dalla_fonte": "FineWeb-2 ita_Latn (identificazione lingua della fonte)",
            "lingue_ammesse": ["italiano"],
            "rilevatore_lingua": "lingua, tutte le lingue supportate" if args.filtro_lingua else None,
            "lingua_bassa_precisione": args.lingua_veloce,
            "lunghezza_min_paragrafo": LUNGHEZZA_MIN_PARAGRAFO,
            "soglia_italiano": SOGLIA_ITALIANO,
            "soglia_inglese_massima": SOGLIA_INGLESE_MASSIMA,
            "soglia_multilingua": SOGLIA_MULTILINGUA,
            "soglia_altra_lingua": SOGLIA_ALTRA_LINGUA,
            "documenti_senza_paragrafi_lunghi": "classificati sul testo intero",
            "rimozione_righe_navigazione_pubblicita": True,
        },
 
        "regole_split": {
            "normalizzazione": "spazi multipli -> uno spazio, strip",
            "deduplicazione": "SHA256 completo del testo normalizzato",
            "assegnazione": "SHA256(salt + testo normalizzato)",
            "salt": args.salt,
            "percentuale_dev": args.dev_percent,
            "percentuale_test": args.test_percent,
        },
 
        "documenti_letti": letti,
        "documenti_vuoti": vuoti,
        "scartati_corti": corti,
        "scartati_duplicati": duplicati,
        "righe_navigazione_rimosse": righe_rimosse,
 
        "scartati_lingua": dict(scartati_lingua),
 
        "split": {
            s: {
                **conteggi[s],
                "file": definitivi[s].name,
                "sha256": sha256_file(definitivi[s]),
            }
            for s in SPLITS
        },
 
        "secondi": round(time.time() - inizio, 1),
    }
 
    metadata_path = args.out_dir / "split_metadata.json"
 
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
 
    # --------------------------------------------------
    # RIEPILOGO
    # --------------------------------------------------
 
    print("\nPREPARAZIONE COMPLETATA", flush=True)
 
    print(f"Documenti letti: {letti:,}")
    print(f"Documenti vuoti: {vuoti:,}")
    print(f"Documenti corti: {corti:,}")
    print(f"Duplicati: {duplicati:,}")
    print(f"Righe pubblicitarie/navigazione rimosse: {righe_rimosse:,}")
 
    if args.filtro_lingua:
        print("\nDocumenti scartati per lingua:")
 
        for lingua, numero in sorted(scartati_lingua.items()):
            print(f"  {lingua}: {numero:,}")
 
    print("\nDocumenti conservati:")
 
    for s in SPLITS:
 
        c = conteggi[s]
 
        print(
            f"{s}: {c['documenti']:,} documenti, "
            f"{c['byte_utf8'] / 1e6:,.1f} MB"
        )
 
    print(f"\nMetadati: {metadata_path}")
 
 
if __name__ == "__main__":
    main()
 