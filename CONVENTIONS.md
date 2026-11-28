# Convenzioni di packaging — MIMOSA

`mimosa` è un meta-pacchetto che dichiara come dipendenze `ruletree` e i pacchetti dei singoli
metodi. Ogni metodo resta nel repo del proprio autore ed è un pacchetto pip indipendente.

## Regole
1. `pyproject.toml` con layout `src/`; niente `setup.py`, nessuna installazione via `requirements.txt`.
2. Nome distribuzione `mimosa-<metodo>`; nome import breve (es. `trevis`, `illume`).
3. `requires-python` allineato a ruletree (>=3.10).
4. Dipendenze con limite inferiore, mai `==`. Dipendenze pesanti (torch, jax, bioinformatica) negli extras.
5. API pubblica esportata in `__init__.py`; interfaccia stile scikit-learn quando possibile.
6. Nessun path hardcoded, nessun `sys.path.append`; dati piccoli come package data, pesi grandi scaricati al primo uso.
7. Notebook ed esperimenti in `examples/`, fuori dal pacchetto.
8. Licenza presente nel repo.
9. Versionamento semantico, tag git `vX.Y.Z` a ogni release.
10. Release pubblicata su PyPI: PyPI rifiuta pacchetti con dipendenze da URL git, quindi
    `mimosa` può dipendere solo da pacchetti pubblicati su PyPI.

## Solo per metodi che producono o consumano alberi
11. Il bridge vive nel pacchetto del metodo (`ruletree_io.py`), con due funzioni:
    `to_ruletree_dict(model) -> dict` e `from_ruletree_dict(d) -> modello`.
12. Non reimplementare `to_dict` / `from_dict` di RuleTree: il bridge converte solo tra la
    rappresentazione del metodo e il dizionario RuleTree. Per alberi a split assiali si passa
    dagli array stile sklearn `tree_` con gli helper `arrays_to_ruletree_dict` e
    `ruletree_dict_to_arrays` del template.
13. Dichiarare quali tipi di split sono supportati; per gli altri sollevare `NotImplementedError`.
14. `ruletree` come extra opzionale (`pip install "mimosa-<metodo>[ruletree]"`), non come dipendenza obbligatoria.
15. Test di round-trip in CI: modello -> dict -> `RuleTreeClassifier.from_dict` -> stesse predizioni,
    e dict di RuleTree -> modello -> stesse predizioni.

## Criterio di accettazione
In un ambiente pulito devono funzionare:
```bash
python -m venv /tmp/env && source /tmp/env/bin/activate
pip install "git+https://github.com/<utente>/<repo>"
python -c "import <pkg>; print(<pkg>.__version__)"
pip install ".[dev,ruletree]" && pytest   # dal clone del repo
python examples/quickstart.py
```
e la CI (GitHub Actions, `.github/workflows/ci.yml`) deve essere verde.
