param([string]$Python = 'D:\anaconda\python.exe')

$ErrorActionPreference = 'Stop'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$archive = Join-Path $PSScriptRoot 'workbench.pyz'
$entry = Join-Path $PSScriptRoot 'Launcher.cs'
$launcher = Join-Path $PSScriptRoot '启动工业异常检测.exe'

& $Python -B -m zipapp (Join-Path $PSScriptRoot 'core') -c -o $archive
if ($LASTEXITCODE -ne 0) { throw 'Python code packaging failed.' }

& $compiler /nologo /target:winexe /optimize+ /codepage:65001 /r:System.Windows.Forms.dll `
    "/resource:$archive,Workbench" "/out:$launcher" $entry
if ($LASTEXITCODE -ne 0) { throw 'Launcher compilation failed.' }
