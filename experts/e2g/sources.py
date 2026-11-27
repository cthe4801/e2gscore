"""Every public file the expert models' feature tables are built from, pinned to a commit and a SHA-256 checksum.

`fetch(name)` downloads a file into experts/sources/ (once) and refuses to continue if its checksum does not match,
so the feature tables are always rebuilt from exactly the same bytes.
"""
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_RE2G = "https://raw.githubusercontent.com/karbalayghareh/ENCODE-E2G/7b4a65357c78bb8f9464b1e3fd91b7bc579e6d78"
_GREEN = ("https://raw.githubusercontent.com/Voineagulab/astrocyte_crispri/"
          "ec6e4e08f64b322935bc0dca2f5392ec1779b1a8/6_PredictiveModels")

#: name -> (URL, SHA-256)
SOURCES = {
    # ENCODE-rE2G's feature tables for the K562 CRISPRi pairs of Gschwind et al. (Nature 2026), and its TSS annotation
    "re2g_dnase_features": (
        f"{_RE2G}/data/crispri/EPCrisprBenchmark_ensemble_data_GRCh38.K562_ENCDO000AAD_ENCFF325RTP_DNaseOnly_features_NAfilled.tsv",
        "2c9f4b24122379248cd922bec621aaa062e054403e05c89b77d4c4056c3abde9"),
    "re2g_extended_features": (
        f"{_RE2G}/data/crispri/EPCrisprBenchmark_ensemble_data_GRCh38.K562_AllFeatures_NAfilled.FullModel.tsv",
        "3c11bfb9daf6baf5966cde320cd3ce4f634707e175fe9dc89c5379207e0afc92"),
    "re2g_tss": (
        f"{_RE2G}/tss/RefSeqCurated.170308.bed.CollapsedGeneBounds.hg38.TSS500bp.bed",
        "dba884af2303ce0d25b4cffff22bfe73a0f190a93187dfdf0f310aaacea71e1e"),
    # Green et al. (AstroREG): EGrf's K562 and astrocyte tables (features + their published predictions),
    # ENCODE's astrocyte rE2G predictions overlapped with the screen's peaks, and the ENCODE-rE2G K562
    # predictions of Gschwind et al.'s preprint
    "green_k562": (
        f"{_GREEN}/3.Predictions/RF_Results/K562/K562_trainingData_pluspredictions.csv",
        "407c81702a5dd26e5f6b2016b443d83d3cec88ea1b83c873c4de38f55fb77c7b"),
    "green_nha": (
        f"{_GREEN}/3.Predictions/RF_Results/Astrocytes/Astrocyte_trainingData_pluspredictions.csv",
        "364adde08068166dd28a264f326bb0e091d93c3828d0c85ed3fd7b84e9ae9f51"),
    "encode_astrocyte_re2g": (
        f"{_GREEN}/1.Data/InputData/Astrocytes/ENCFF440FMQ.bed",
        "0a8b37f76ffa261d98b2df658eea7e4b9e3cb920e57e9a78ad5ced6732e3cc6a"),
    "gschwind_predictions_dnase": (
        f"{_GREEN}/1.Data/InputData/K562/ENCODE-E2G_Predictions.tsv",
        "ea87706a0181cbffb8620c947c1fe84de21613335071afc9b0c7cc3218aad8a5"),
    "gschwind_predictions_extended": (
        f"{_GREEN}/1.Data/InputData/K562/ENCODE-E2G_Extended_Predictions.tsv",
        "4a63f6ea621d5c40876defb1b916946efd10f47a6bfc86d06fa939e4ad20c293"),
}


def fetch(name):
    """Local path of a source file, downloading it first if needed; the checksum is always verified."""
    url, sha256 = SOURCES[name]
    path = ROOT / "sources" / url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        print(f"downloading {path.name}")
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(path)                     # an interrupted download never takes the final name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise SystemExit(f"{path} has SHA-256 {digest}, expected {sha256}; delete it to download it again")
    return path
