# RAG Processor 🚀

Este repositório contém ferramentas para transformar transcrições brutas de vídeos em documentos estruturados e semanticamente ricos, otimizados para sistemas de RAG (Retrieval-Augmented Generation).

Existem duas versões do processador disponíveis:
1.  **Versão LLM (`rag_processor.py`)**: Utiliza a API do Google Gemini para estruturação avançada.
2.  **Versão Local (`rag_processor_local.py`)**: Utiliza Processamento de Linguagem Natural (NLP) heurístico local, sem custos de API.

---

## ❓ Por que usar este script?

Transcrições diretas de áudio (`.txt`, `.srt` ou `.vtt`) geralmente apresentam problemas para IA:
- **Ruído**: Vícios de linguagem e repetições.
- **Terminologia Inconsistente**: Termos específicos (ex: "Ekklezia", "Sete Montes") podem ser mal interpretados.
- **Falta de Estrutura**: Dificulta a recuperação precisa de informações.

---

## ✨ Funcionalidades (Versão Local Heurística)

A versão local foi recentemente refatorada para seguir padrões de **alta qualidade de código** e **pedagogia**:

- **🧠 Inteligência Local**:
    - **spaCy**: Identifica entidades (Pessoas, Lugares, Organizações).
    - **YAKE**: Extrai automaticamente as palavras-chave mais importantes.
    - **TextTiling**: Segmenta o texto em seções baseadas em mudanças de tópico.
- **🧹 Limpeza e Sanitização Avançada**:
    - Algoritmo especializado para legendas "rollup" (remove repetições e timestamps).
    - **Filtro de Vícios Orais**: Limpa ruídos repetitivos (`"tipo assim"`, `"olha só"`, `"entende?"`, `"amém? amém?"`) e ajusta cacoetes (`"né?"` -> `"não é mesmo?"`).
    - **Padronização Canônica de Citações Bíblicas**: Transforma falas como *"Mateus capítulo 6 versículo 33"* ou *"Mateus 6 33"* em notação canônica `Mateus 6:33` (cobrindo os 66 livros).
    - **Mapeamento Fonético & Teológico**: Normalização de nomes e termos teológicos mal transcritos por Whisper/YouTube (`Peter Wagner`, `Kris Vallotton`, `Débora Guillen`, `Rhema`, `Shamar`).
- **📚 Padrão Ekklezia**: Código escrito com nomenclatura tipada (ex: `video_id_str`, `rules_list`) para máxima clareza.
- **📖 Comentários Educativos**: O código contém explicações detalhadas para programadores iniciantes.
- **🧪 Suíte de Testes**: Inclui testes unitários automatizados com `unittest` para garantir a integridade das funções de limpeza, sanitização e metadados.

---

## 🚀 Como Usar

### Instalação

1. Clone o repositório.
2. Crie e ative o ambiente virtual:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   # Instale o modelo de português do spaCy
   python3 -m spacy download pt_core_news_sm
   ```

### Execução da Versão Local (ou `rag_processor.py`)

Ambos os scripts aceitam parâmetros posicionais intuitivos — arquivos diretos, pastas ou máscaras (globs) para arquivos e subpastas — sem precisar de `--dir` ou `--files`:

```bash
# Processa todos os arquivos (.txt, .srt, .vtt) da pasta atual
python rag_processor_local.py

# Máscara de arquivos
python rag_processor_local.py *.vtt

# Máscara de pastas e arquivos
python rag_processor_local.py pasta*/*.vtt

# Pasta inteira (com -r / --recursive para incluir subpastas) e saída customizada (-o / --output)
python rag_processor_local.py ./transcricoes -r -o ./processados

# Máscara recursiva em subpastas
python rag_processor_local.py **/*.vtt
```

> As flags legadas `--dir` e `--files` continuam funcionando para compatibilidade.

---

## 🧪 Testes Unitários

Para garantir que a lógica de limpeza de SRT, sanitização e extração de metadados esteja funcionando:

```bash
python3 -m unittest discover tests
```

---

## ⚙️ Configuração de Regras (rules.txt)

O arquivo `rules.txt` permite definir substituições de termos. Suporta Regex:

```text
# Formato: Termo Errado -> Termo Correto
Sete Montanhas -> Sete Montes
Ecclesia -> Ekklezia

# Regex (inicie com REGEX:)
REGEX: (?i)vixe\s+maria -> caramba
```

---

## 📄 Estrutura do Arquivo Gerado (`_rag.txt`)

O output é um Markdown contendo:
1.  **Metadados**: Título, Data, ID do Vídeo, Assunto Principal.
2.  **Seções Temáticas**: Texto dividido por tópicos com Tags sugeridas.
3.  **Transcrição Original**: O texto bruto completo ao final para referência.
