# Start the local Surya OCR server (llama.cpp). Keep it running while you OCR.
# Surya's own auto-start is Unix-only, so on Windows we start it here and Surya
# attaches through SURYA_INFERENCE_URL=http://127.0.0.1:8090/v1 in local.env.
#   .\ocr_server.ps1                      # uses llama-server on PATH, else Ollama's bundled copy
#   .\ocr_server.ps1 -Bin C:\path\llama-server.exe
param(
    [string]$Bin = "",
    [int]$Port = 8090,
    [int]$Parallel = 4   # each slot holds a 12k-token context; 4 leaves VRAM for the extraction VLM
)
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$paths = & $py -c "from huggingface_hub import hf_hub_download as d; r='datalab-to/surya-ocr-2.5-gguf'; print(d(r,'surya-2.5.gguf')); print(d(r,'surya-2.5-mmproj.gguf'))"
if (-not $Bin) {
    $cmd = Get-Command llama-server -ErrorAction SilentlyContinue
    $Bin = if ($cmd) { $cmd.Source } else { Join-Path $env:LOCALAPPDATA "Programs\Ollama\lib\ollama\llama-server.exe" }
}
# Ollama's copy keeps its GPU backends in subfolders and won't find them alone (it falls back to CPU).
$ollamaLib = Split-Path $Bin
foreach ($v in "cuda_v13", "cuda_v12") {
    $dll = Join-Path $ollamaLib "$v\ggml-cuda.dll"
    if (Test-Path $dll) { $env:PATH = "$ollamaLib\$v;$env:PATH"; $env:GGML_BACKEND_PATH = $dll; break }
}
& $Bin -m $paths[0] --mmproj $paths[1] -ngl 99 --host 127.0.0.1 --port $Port `
    --parallel $Parallel --ctx-size ($Parallel * 12288) --alias datalab-to/surya-ocr-2.5 --jinja --special
