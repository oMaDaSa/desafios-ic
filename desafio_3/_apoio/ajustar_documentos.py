"""Atualização única dos templates e referências após a migração."""
from pathlib import Path
import json
import os
import re
from urllib.parse import urlsplit, unquote, quote
D3 = Path(__file__).resolve().parent.parent
S = D3 / "_apoio"
records = json.loads((S / "validacoes/migracao.json").read_text(encoding="utf-8"))["arquivos"]
mapping = {(D3/r["antes"]).resolve(): (D3/r["depois"]).resolve() for r in records}

for name, target in [("guia.html", D3/"01_estudo/guia_desafio3.html"), ("apresentacao.html", D3/"02_apresentacao/apresentacao_desafio3.html")]:
    text = (S/"historico/fontes_html/desafio3/templates"/name).read_text(encoding="utf-8")
    def replace(m):
        a, value, b = m.groups()
        u = urlsplit(value)
        if u.scheme or u.netloc or not u.path: return m.group(0)
        old = (D3/unquote(u.path)).resolve()
        new = mapping.get(old, old)
        return a + quote(Path(os.path.relpath(new, target.parent)).as_posix(), safe="/._-") + ("#" + u.fragment if u.fragment else "") + b
    text = re.sub(r'((?:href|src)=["\'])([^"\']+)(["\'])', replace, text)
    if name == "guia.html":
        start = text.index('<p>Na pasta <code>desafio3/</code>')
        end = text.index('<p><b>Pendência:</b>', start)
        text = text[:start] + """<p>A organização separa o que você estuda do que executa: <b>01_estudo</b> reúne este guia e o enunciado; <b>02_apresentacao</b>, a fala e o slide; <b>03_codigo</b>, a implementação; <b>04_resultados</b>, o painel e as duas rodadas; <b>05_entrega</b>, um único ZIP atual. Em <b>_apoio</b> ficam os geradores, verificações e versões antigas. Não há outra pasta de trabalho chamada desafio3 dentro desta.</p>
<p>O <a href="../04_resultados/experimentos.csv">índice completo das 126 execuções</a> tem os caminhos atuais e um comando por linha. Os CSVs e JSONs de cada rodada conservam os registros históricos, inclusive comandos da organização anterior. Use o índice completo para reproduzir na estrutura atual.</p>
<h3>Reproduzir uma configuração</h3><p>Partindo de <code>ic/desafio_3/</code>, no PowerShell:</p>
<pre><code>python -m pip install -r 03_codigo/requirements.txt
python 03_codigo/reproduzir.py</code></pre>
<p>O segundo comando reproduz a receita final da semente 17 em uma pasta nova dentro de <code>_apoio/reproducoes/</code>. Ele confere os hashes, executa o código original preservado em <code>logs/codigo/</code> e compara as curvas e métricas. Os resultados salvos e o teste ficam intactos. Para outra linha, copie a coluna <code>command</code> do índice. Mais detalhes no <a href="../03_codigo/README.md">mapa do código</a>.</p>
<p>As 126 execuções usaram o mesmo código de treino. A cópia de trabalho teve seus caminhos adaptados à organização atual; as versões que geraram os resultados foram preservadas byte a byte. As estatísticas e transformações podem ser auditadas com <code>python _apoio/verificar_melhoria.py</code>, que também precisa dos CSVs originais em <code>ic/tmdb/</code>.</p>
<details><summary>Lista das 75 novas execuções, com acesso à configuração</summary>@@RUN_TABLE@@</details>
<p><b>Gerar estes materiais:</b> na raiz de <code>desafio_3/</code>, execute <code>python _apoio/gerar_materiais.py</code>. <code>--pdf</code> também exporta o slide; <code>python _apoio/empacotar.py</code> atualiza o índice e o ZIP. Templates e recursos visuais ficam em <code>_apoio/</code>. O gerador lê resultados salvos e não inicia treinos.</p>
<p><b>Entrega:</b> <a href="../05_entrega/desafio3.zip">desafio3.zip</a> contém só os arquivos do D3, com código, índice, logs, dados preparados e os PDFs exigidos. A pasta <code>desafio3/</code> aparece apenas ao extrair esse pacote para o repositório do grupo, conforme o enunciado. Aulas, histórico e outros ZIPs não são incluídos.</p>
""" + text[end:]
    (S/"templates"/name).write_text(text, encoding="utf-8")

# O gerador atual tem uma única responsabilidade; empacotamento fica em módulo próprio.
p = S/"gerar_materiais.py"
text = p.read_text(encoding="utf-8")
a = text.index("def add_current_links():")
b = text.index("def generate():", a)
text = text[:a] + text[b:]
a = text.index("def package():")
b = text.index('if __name__ == "__main__":', a)
text = text[:a] + "def package():\n    from empacotar import package as build\n    build()\n\n\n" + text[b:]
p.write_text(text, encoding="utf-8")
print("Templates e gerador atualizados.")

