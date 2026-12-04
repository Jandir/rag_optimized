# RAG Processor

Ferramentas para transformar transcrições brutas de vídeos (`.txt`, `.srt`, `.vtt`) em documentos **Markdown (`.md`)** estruturados e otimizados para sistemas de **RAG (Retrieval-Augmented Generation)** e **NotebookLM**, com exportação opcional em **`.jsonl`** para bancos vetoriais.

Existem duas versões do processador disponíveis:
1. **Versão LLM (`rag_processor.py`)**: Utiliza a **Gemini Interactions API** (`google-genai >= 3.5.0`) com **Structured Outputs (Pydantic)**, modelo padrão **`gemini-4-hydrogen`** (ou **`gemini-3.5-flash-lite`** para lotes de alto volume via `--model`).
2. **Versão Local (`rag_processor_local.py`)**: Utiliza NLP heurístico local (spaCy, YAKE, chunking semântico TF-IDF em NumPy + fallback TextTiling PT-BR) sem custo de API.

---

## Arquitetura Modular

- `subtitle_parser.py`: Parsing unificado de `.srt`, `.vtt` e `.txt` com deduplicação *rollup*, decodificação HTML, remoção de BOM e preservação de timestamps (`TimedSegment` e deep links do YouTube).
- `rules_engine.py`: Carregamento de `rules.txt`, aplicação de terminologia (`enforce_terminology`) e extração de metadados do nome do arquivo.
- `text_cleaner.py`: Limpeza calibrada de vícios orais, padronização canônica de referências bíblicas (66 livros) e aplicação antecipada das regras de terminologia.
- `rag_schema.py`: Schemas Pydantic (`RagDocument`, `RagSection`, `RagWindowSections`) e renderizadores determinísticos para `_rag.md` e `_rag.jsonl`.
- `file_resolver.py`: Resolução de arquivos, pastas e máscaras glob ignorando saídas já processadas (`_rag.*`, `_raw.*`).

---

## Principais Melhorias de RAG Implementadas

- **Saída Markdown (`.md`)**: Permite *Markdown-aware chunking* em mecanismos como Google Vertex AI RAG Engine, NotebookLM, OpenAI File Search, AWS Bedrock e LangChain.
- **Contextual Retrieval**: Cada seção (`### [MM:SS] Título`) recebe um bloco `> **Contexto:** ...` situando o trecho no vídeo, data e tema global, além de deep link com timestamp (`https://youtu.be/<ID>?t=<seg>`) quando há `video_id` e legenda temporizada.
- **Terminologia Aplicada Antes e Depois**: Regras de `rules.txt` e normalização teológica/bíblica rodam **antes** do Gemini e do NLP local (evitando extração de termos errados) e também após a geração.
- **Transcrição Completa Preservada ao Final**: Por segurança futura, o arquivo `_rag.md` mantém por padrão a seção separada `## Transcrição Completa Original` ao final (use `--no-append-raw` para omiti-la, e `--export-jsonl` para gerar chunks puros sem o apêndice bruto para bancos vetoriais).
- **Janelamento para Vídeos Longos (`rag_processor.py`)**: Transcrições extensas são divididas automaticamente em janelas com sobreposição (`--max-window-words`, padrão `3500`), evitando truncamento ou resumo excessivo.

---

## Como Usar

### Instalação

1. Crie e ative o ambiente virtual:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Instale as dependências e o modelo de português do spaCy:
   ```powershell
   pip install -r requirements.txt
   python -m spacy download pt_core_news_sm
   ```

### Comandos Nativos no PowerShell / Terminal

Os comandos globais `rag-processor` e `rag-gemini` são instalados via shims em `C:\Users\Jandir\.local\bin` (com UTF-8 garantido e autocompletar nativo por `Tab` via `rag-processor-completion.ps1`):

```powershell
# Processa arquivos da pasta atual (motor local heurístico)
rag-processor

# Pasta recursiva + diretório de saída + JSONL
rag-processor ./transcricoes -r -o ./processados --export-jsonl

# Usa o motor Gemini diretamente via flag --ai (ou usando `rag-gemini`)
rag-processor --ai ./transcricoes -r --model gemini-3.5-flash-lite --export-jsonl
rag-gemini *.vtt --force --thinking-level high
```

### Execução Direta — Versão Gemini (`rag_processor.py`)

Configure `GEMINI_API_KEY` (e opcionalmente `GEMINI_MODEL`) no `.env`:

```bash
# Processa arquivos da pasta atual com gemini-4-hydrogen
python rag_processor.py

# Usa modelo econômico para grandes lotes e exporta JSONL para banco vetorial
python rag_processor.py ./transcricoes -r -o ./saida --model gemini-3.5-flash-lite --export-jsonl

# Reprocessa arquivos já existentes e ajusta nível de raciocínio
python rag_processor.py *.vtt --force --thinking-level high
```

### Execução Direta — Versão Local (`rag_processor_local.py`)

```bash
# Processa todos os arquivos (.txt, .srt, .vtt) da pasta atual
python rag_processor_local.py

# Pasta recursiva + diretório de saída + JSONL
python rag_processor_local.py ./transcricoes -r -o ./processados --export-jsonl

# Reprocessar arquivos existentes omitindo o apêndice de transcrição completa
python rag_processor_local.py **/*.vtt --force --no-append-raw
```

> As flags legadas `--dir` e `--files` continuam funcionando para compatibilidade.

---

## Testes Unitários

```bash
python -m unittest discover -s tests -v
```

---

## Configuração de Regras (`rules.txt`)

```text
# Formato: Termo Errado -> Termo Correto
Sete Montanhas -> Sete Montes
Ecclesia -> Ekklezia

# Regex (inicie com REGEX:)
REGEX: (?i)\bpiter\s+uagner\b -> Peter Wagner
```
