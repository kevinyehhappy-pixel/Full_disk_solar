# Download verified open-access reference PDFs into reference/pdfs/
# Compatible with Windows PowerShell 5.1.
# Verifies every downloaded file is > 10 KB and starts with %PDF-; deletes any non-PDF/HTML error page.

$ErrorActionPreference = "Stop"
$pdfDir = Join-Path $PSScriptRoot "pdfs"
New-Item -ItemType Directory -Force -Path $pdfDir | Out-Null

$papers = @(
    @{ File = "Hao_2013_SoPh_286_385.pdf";               Url = "https://arxiv.org/pdf/1303.6367.pdf" },
    @{ File = "Hao_2015_ApJS_221_33.pdf";                Url = "https://arxiv.org/pdf/1511.04692.pdf" },
    @{ File = "de_la_Cruz_Rodriguez_2011_AA_527_L8.pdf"; Url = "https://arxiv.org/pdf/1101.3551.pdf" },
    @{ File = "Schad_2013_ApJ_768_111.pdf";              Url = "https://arxiv.org/pdf/1303.4463.pdf" },
    @{ File = "Asensio_Ramos_2017_AA_599_A133.pdf";      Url = "https://arxiv.org/pdf/1612.06088.pdf" },
    @{ File = "Chatzistergos_2018_AA_609_A92.pdf";       Url = "https://arxiv.org/pdf/1710.04949.pdf" },
    @{ File = "Chatzistergos_2019_AA_625_A69.pdf";       Url = "https://arxiv.org/pdf/1902.07122.pdf" },
    @{ File = "Chatzistergos_2020_AA_639_A88.pdf";       Url = "https://arxiv.org/pdf/2005.01435.pdf" },
    @{ File = "Chatzistergos_2022_FrASS_9_1038949.pdf";  Url = "https://arxiv.org/pdf/2210.13285.pdf" },
    @{ File = "Zhu_2019_SoPh_294_117.pdf";               Url = "https://arxiv.org/pdf/1909.06580.pdf" },
    @{ File = "Diercke_2024_AA_686_A213.pdf";            Url = "https://arxiv.org/pdf/2402.15407.pdf" },
    @{ File = "Hale_1925_PASP_37_268.pdf";               Url = "https://articles.adsabs.harvard.edu/pdf/1925PASP...37..268H" },
    @{ File = "Richardson_1941_ApJ_93_24.pdf";           Url = "https://articles.adsabs.harvard.edu/pdf/1941ApJ....93...24R" },
    @{ File = "Pevtsov_1995_ApJL_440_L109.pdf";          Url = "https://articles.adsabs.harvard.edu/pdf/1995ApJ...440L.109P" }
)

$ok = 0
$failed = 0

foreach ($p in $papers) {
    $dest = Join-Path $pdfDir $p.File
    Write-Host ("Downloading " + $p.File + " ...")
    & curl.exe -sSL --max-time 60 -A "Mozilla/5.0" -o $dest $p.Url
    $isValid = $false
    if (Test-Path $dest) {
        $info = Get-Item $dest
        if ($info.Length -gt 10240) {
            $fs = [System.IO.File]::OpenRead($dest)
            try {
                $buf = New-Object byte[] 5
                [void]$fs.Read($buf, 0, 5)
                $magic = [System.Text.Encoding]::ASCII.GetString($buf)
                if ($magic -eq "%PDF-") {
                    $isValid = $true
                }
            } finally {
                $fs.Close()
            }
        }
        if (-not $isValid) {
            Remove-Item -Force $dest
        }
    }
    if ($isValid) {
        $kb = [math]::Round((Get-Item $dest).Length / 1024, 1)
        Write-Host ("  [OK] " + $p.File + " (" + $kb + " KB)") -ForegroundColor Green
        $ok++
    } else {
        Write-Warning ("  [SKIPPED] " + $p.File + " failed PDF header/size check; deleted invalid file. URL: " + $p.Url)
        $failed++
    }
}

Write-Host ("Finished: " + $ok + " valid PDFs downloaded, " + $failed + " failed.")
