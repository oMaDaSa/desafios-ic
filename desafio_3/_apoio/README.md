# Apoio técnico e histórico

Esta pasta reúne arquivos que não precisam fazer parte da leitura ou apresentação.

| Item | Finalidade |
| --- | --- |
| `gerar_materiais.py`, `templates/`, `recursos/` | Gerar e dar estilo aos HTMLs atuais e ao slide. Os HTMLs usam esses recursos ao abrir. |
| `empacotar.py` | Construir o índice das 126 execuções e o ZIP atual, com uma lista explícita de conteúdo. |
| `verificar.py`, `verificar_melhoria.py`, `verificar_organizacao.py` | Auditar dados, registros, links, apresentação e reprodução do ZIP. |
| `validacoes/` | Comprovantes das verificações atuais, manifesto da migração e verificações anteriores. |
| `historico/` | Código anterior, geradores antigos, documentos e pacotes preservados. |
| `reproducoes/`, quando criada | Réplicas feitas pelo usuário; não entram na contagem das 126 execuções nem no ZIP. |
| `migrar_estrutura.py`, `ajustar_documentos.py` | Registro dos scripts usados uma vez na reorganização; não fazem parte da regeneração cotidiana. |
| `cache_anterior/` | Cache Python preservado da organização anterior. |

Para atualizar materiais, execute a partir da raiz do D3: `python _apoio/gerar_materiais.py --pdf`, depois `python _apoio/empacotar.py`. Não execute os scripts de migração novamente.

As antigas pastas “revisão visual” eram capturas e verificações de diagramação. Não eram dados do experimento nem conteúdo para estudar. Capturas temporárias de revisão ficam fora do projeto; os comprovantes ficam em `validacoes/`. Os recursos visuais atuais estão separados em `recursos/` e são utilizados pelos HTMLs.

