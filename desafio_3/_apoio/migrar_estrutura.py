"""Migração única da estrutura antiga; registro de caminhos e hashes em validacoes/."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
from urllib.parse import urlsplit, unquote, quote

D3 = Path(__file__).resolve().parent.parent
SUPPORT = D3 / "_apoio"
OLD = D3 / "desafio3"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def destination(rel):
    s = rel.as_posix()
    exact = {
        "README.md": "_apoio/historico/documentacao/README_organizacao_anterior.md",
        "guia_desafio3.html": "01_estudo/guia_desafio3.html",
        "apresentacao_desafio3.html": "02_apresentacao/apresentacao_desafio3.html",
        "desafio3-gbc073.pdf": "01_estudo/enunciado.pdf",
        "entrega/slide.pdf": "02_apresentacao/slide.pdf",
        "entrega/painel.pdf": "04_resultados/painel.pdf",
        "entrega/entrega_desafio3.zip": "_apoio/historico/pacotes/03_pacote_com_material_de_aulas.zip",
        "historico/entrega_desafio3.zip": "_apoio/historico/pacotes/01_entrega_inicial.zip",
        "historico/entrega_desafio3_atualizada.zip": "_apoio/historico/pacotes/02_entrega_tratamento.zip",
        "historico/README.md": "_apoio/historico/documentacao/README_pacotes_anteriores.md",
        "desafio3/README.md": "_apoio/historico/documentacao/README_codigo_anterior.md",
        "desafio3/organizar_materiais.py": "_apoio/gerar_materiais.py",
    }
    if s in exact: return exact[s]
    if s.startswith("materiais/"): return s.replace("materiais/", "_apoio/recursos/", 1)
    if s.startswith("entrega/"): return s.replace("entrega/", "_apoio/validacoes/anteriores/entrega/", 1)
    if s.startswith("historico/"): return s.replace("historico/", "_apoio/validacoes/anteriores/historico/", 1)
    assert s.startswith("desafio3/"), s
    r = s[len("desafio3/"):]
    if r.startswith("templates/"): return "_apoio/" + r
    if r.startswith("__pycache__/"): return "_apoio/cache_anterior/" + r.split("/", 1)[1]
    if "/" not in r and r in ["treino.py", "protocolo.py", "melhorar_dados.py", "avaliar_2026.py", "requirements.txt"]:
        return "03_codigo/" + r
    if "/" not in r and r.startswith("verificar"): return "_apoio/" + r
    if "/" not in r and r.endswith(".py"): return "_apoio/historico/geradores/" + r
    if r.startswith("melhoria_dados/"):
        stage, part = "rodada_tratada", r[len("melhoria_dados/"):]
    else:
        stage, part = "rodada_inicial", r
    if "/" not in part and part.endswith((".html", ".pdf")):
        return "_apoio/historico/documentos/" + stage + "/" + part
    if "/" not in part and part.startswith("validacao_") and part.endswith(".json"):
        return "_apoio/validacoes/anteriores/" + stage + "/" + part
    return "04_resultados/" + stage + "/" + part

def migrate():
    if not OLD.exists(): raise SystemExit("Estrutura antiga ausente; migração já realizada ou local incorreto.")
    files = [p for p in D3.rglob("*") if p.is_file() and not p.is_relative_to(SUPPORT)]
    mapping = {p.resolve(): (D3 / destination(p.relative_to(D3))).resolve() for p in files}
    assert len(set(mapping.values())) == len(mapping)
    for a, b in mapping.items():
        assert a.is_relative_to(D3) and b.is_relative_to(D3)
        assert not b.exists(), b
    originals = SUPPORT / "historico/codigo_original"
    originals.mkdir(parents=True, exist_ok=True)
    for p in OLD.glob("*.py"):
        shutil.copy2(p, originals / p.name)
    # Snapshot exato dos HTMLs antes de corrigir links.
    for p in files:
        if p.suffix == ".html":
            saved = SUPPORT / "historico/fontes_html" / p.relative_to(D3)
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, saved)
    records = []
    for old, new in mapping.items():
        records.append({"antes": old.relative_to(D3).as_posix(), "depois": new.relative_to(D3).as_posix(),
                        "sha256_antes": sha(old), "bytes": old.stat().st_size})
    dest = SUPPORT / "validacoes/migracao.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"arquivos": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    for old, new in mapping.items():
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)
        assert sha(new) == next(r["sha256_antes"] for r in records if r["depois"] == new.relative_to(D3).as_posix())
    # Ajusta apenas referências de navegação; números e registros permanecem intactos.
    external = D3.parent / "historico_projeto_tmdb.html"
    documents = [(a,b) for a,b in mapping.items() if a.suffix == ".html"] + [(external, external)]
    for old, new in documents:
        def replace(m):
            prefix, value, suffix = m.groups()
            url = urlsplit(value)
            if url.scheme or url.netloc or not url.path: return m.group(0)
            target = (old.parent / unquote(url.path)).resolve()
            target = mapping.get(target, target)
            relative = Path(os.path.relpath(target, new.parent)).as_posix()
            relative = quote(relative, safe="/._-")
            return prefix + relative + ("?" + url.query if url.query else "") + ("#" + url.fragment if url.fragment else "") + suffix
        text = new.read_text(encoding="utf-8")
        text = re.sub(r'((?:href|src)=["\'])([^"\']+)(["\'])', replace, text)
        new.write_text(text, encoding="utf-8")
    for folder in sorted([p for p in D3.rglob("*") if p.is_dir()], key=lambda p: len(p.parts), reverse=True):
        if folder.is_relative_to(SUPPORT): continue
        if not any(folder.iterdir()): folder.rmdir()
    (D3 / "05_entrega").mkdir(exist_ok=True)
    print(json.dumps({"arquivos_movidos": len(mapping), "registro": str(dest)}, ensure_ascii=True))

if __name__ == "__main__": migrate()

