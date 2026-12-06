param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PytestArgs
)

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repoRoot

if (-not $PytestArgs -or $PytestArgs.Count -eq 0) {
    $PytestArgs = @("tests")
}

$normalizedArgs = @(foreach ($arg in $PytestArgs) {
    if ($arg -and -not $arg.StartsWith("-") -and $arg.Contains("\")) {
        $candidate = $arg -replace '^(?:\.\\)+', ''
        if (
            $arg.StartsWith(".\") -or
            $arg.StartsWith("tests\") -or
            $arg.StartsWith("src\") -or
            (Test-Path (Join-Path $repoRoot $candidate))
        ) {
            $candidate -replace "\\", "/"
            continue
        }
    }
    $arg
})

& docker compose -f docker-compose.yml -f docker-compose.dev.yml run --rm --build app python -m pytest @normalizedArgs
exit $LASTEXITCODE
