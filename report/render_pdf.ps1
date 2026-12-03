param(
    [string]$PdfPath = "$PSScriptRoot\main.pdf",
    [string]$OutputDir = "$PSScriptRoot\preview",
    [int[]]$Pages = @(1, 2, 3, 6, 11, 16, 21, 26, 31, 36, 41, 46)
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime] | Out-Null
[Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
[Windows.Data.Pdf.PdfPageRenderOptions, Windows.Data.Pdf, ContentType=WindowsRuntime] | Out-Null
$genericTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 } | Select-Object -First 1
function Await-Result($Operation, [Type]$ResultType) {
    $task = $genericTask.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    $task.Wait()
    return $task.Result
}
$file = Await-Result ([Windows.Storage.StorageFile]::GetFileFromPathAsync([IO.Path]::GetFullPath($PdfPath))) ([Windows.Storage.StorageFile])
$document = Await-Result ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($file)) ([Windows.Data.Pdf.PdfDocument])
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$actionTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and -not $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' } | Select-Object -First 1
$selected = @($Pages + [int]$document.PageCount) | Sort-Object -Unique | Where-Object { $_ -ge 1 -and $_ -le $document.PageCount } | ForEach-Object { $_ - 1 }
foreach ($index in $selected) {
    $page = $document.GetPage([uint32]$index)
    $stream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
    $options = [Windows.Data.Pdf.PdfPageRenderOptions]::new()
    $options.DestinationWidth = 1100
    $task = $actionTask.Invoke($null, @($page.RenderToStreamAsync($stream, $options)))
    $task.Wait()
    $stream.Seek(0)
    $reader = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
    $destination = [IO.File]::Create((Join-Path $OutputDir ('page-{0:D3}.png' -f ($index + 1))))
    try { $reader.CopyTo($destination) } finally { $destination.Dispose(); $reader.Dispose(); $page.Dispose() }
}
Write-Output ('PDF_PAGE_COUNT=' + $document.PageCount)
Write-Output ('Rendered pages: ' + (($selected | ForEach-Object { $_ + 1 }) -join ', '))
