# Native Tab-completion for `rag-processor` and `rag-gemini` (PowerShell 5.1 & 7+)
Register-ArgumentCompleter -Native -CommandName @('rag-processor', 'rag-gemini') -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)

    $elements = $commandAst.CommandElements
    $prevToken = ''
    if ([string]::IsNullOrEmpty($wordToComplete)) {
        if ($elements.Count -ge 2) {
            $prevToken = $elements[$elements.Count - 1].Extent.Text
        }
    } elseif ($elements.Count -ge 3) {
        $prevToken = $elements[$elements.Count - 2].Extent.Text
    }

    if ($prevToken -eq '--model') {
        $models = @(
            @{ Name = 'gemini-4-hydrogen'; Desc = 'Modelo padrao Gemini 4 equilibrado (1M contexto)' },
            @{ Name = 'gemini-3.5-flash-lite'; Desc = 'Modelo rapido e economico para grandes lotes' }
        )
        return $models | Where-Object { $_.Name -like "$wordToComplete*" } | ForEach-Object {
            [System.Management.Automation.CompletionResult]::new($_.Name, $_.Name, 'ParameterValue', $_.Desc)
        }
    }

    if ($prevToken -eq '--thinking-level') {
        $levels = @('low', 'medium', 'high', 'xhigh')
        return $levels | Where-Object { $_ -like "$wordToComplete*" } | ForEach-Object {
            [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', "Nivel de raciocinio: $_")
        }
    }

    if ($wordToComplete -like '-*') {
        $flags = @(
            @{ Flag = '-o'; Desc = 'Diretorio de saida' },
            @{ Flag = '--output'; Desc = 'Diretorio de saida' },
            @{ Flag = '-r'; Desc = 'Busca subpastas recursivamente' },
            @{ Flag = '--recursive'; Desc = 'Busca subpastas recursivamente' },
            @{ Flag = '--rules'; Desc = 'Arquivo de regras de terminologia' },
            @{ Flag = '--force'; Desc = 'Reprocessa arquivos ja existentes' },
            @{ Flag = '--export-jsonl'; Desc = 'Exporta chunks limpos em .jsonl' },
            @{ Flag = '--no-append-raw'; Desc = 'Omite transcricao original ao final do .md' },
            @{ Flag = '--ai'; Desc = 'Usa o motor Gemini AI (rag-processor)' },
            @{ Flag = '--gemini'; Desc = 'Usa o motor Gemini AI (rag-processor)' },
            @{ Flag = '--model'; Desc = 'Modelo Gemini (ex: gemini-4-hydrogen)' },
            @{ Flag = '--thinking-level'; Desc = 'Nivel de raciocinio Gemini (low/medium/high/xhigh)' },
            @{ Flag = '-w'; Desc = 'Numero de threads simultaneas (Gemini)' },
            @{ Flag = '--workers'; Desc = 'Numero de threads simultaneas (Gemini)' },
            @{ Flag = '--max-window-words'; Desc = 'Maximo de palavras por janela (Gemini)' },
            @{ Flag = '-h'; Desc = 'Mostra ajuda' },
            @{ Flag = '--help'; Desc = 'Mostra ajuda' }
        )
        return $flags | Where-Object { $_.Flag -like "$wordToComplete*" } | ForEach-Object {
            [System.Management.Automation.CompletionResult]::new($_.Flag, $_.Flag, 'ParameterName', $_.Desc)
        }
    }

    $searchPattern = if ([string]::IsNullOrEmpty($wordToComplete)) { '*' } else { "$wordToComplete*" }
    $items = Get-ChildItem -Path $searchPattern -ErrorAction SilentlyContinue | Where-Object {
        $_.PSIsContainer -or ($_.Extension -in @('.vtt', '.srt', '.txt') -and $_.Name -notlike '*_rag*' -and $_.BaseName -notlike '*_raw')
    }
    return $items | ForEach-Object {
        $display = if ($_.PSIsContainer) { "$($_.Name)\" } else { $_.Name }
        $completion = if ($display -match '\s') { "`"$display`"" } else { $display }
        [System.Management.Automation.CompletionResult]::new($completion, $display, 'ProviderItem', $_.FullName)
    }
}
