# Build all VOSviewer maps and PNG images from the saved data (no download needed).
#   powershell -ExecutionPolicy Bypass -File run_vosviewer.ps1
# Steps: build_vos.py -> VOSviewer term maps -> mark_study.py -> overlay and density images.
param([string]$Vos = "VOSviewer.exe")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$v = "$PSScriptRoot\vosviewer"; $img = "$PSScriptRoot\results\images"
New-Item -ItemType Directory -Force $img | Out-Null

function Run-Vos([string[]]$a, [string[]]$expect) {
    # VOSviewer keeps its window open after saving a screenshot; wait for the outputs, then close it.
    # The export occasionally hangs without an error, so a run that produces nothing in 150 s is repeated.
    foreach ($try in 1..4) {
        foreach ($f in $expect) { if (Test-Path $f) { Remove-Item $f } }
        # VOSviewer stops at an overwrite prompt if any output it saves already exists, so every -save_* target is removed first.
        for ($i = 0; $i -lt $a.Count - 1; $i++) { if ($a[$i] -like "-save_*" -and (Test-Path $a[$i + 1])) { Remove-Item $a[$i + 1] } }
        $p = Start-Process $Vos -ArgumentList $a -PassThru
        $t = 0
        while (($expect | Where-Object { -not (Test-Path $_) }) -and $t -lt 150) { Start-Sleep 3; $t += 3 }
        Start-Sleep 3
        # Close only the processes started here (the launcher and its Java child), not other Java applications.
        Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        Start-Sleep 2
        if (-not ($expect | Where-Object { -not (Test-Path $_) })) { break }
        "  retry after attempt $try"
    }
    foreach ($f in $expect) { if (-not (Test-Path $f)) { throw "VOSviewer did not produce $f" } }
    "  ok ($t s): " + (($expect | ForEach-Object { Split-Path $_ -Leaf }) -join ", ")
}

python build_vos.py
if ($LASTEXITCODE -ne 0) { throw "build_vos.py failed" }

# 1. Term co-occurrence maps from titles and abstracts (VOSviewer text mining, binary counting)
foreach ($c in @(@("crypto", 5), @("all", 8))) {
    $n = $c[0]; $min = $c[1]
    "Term map: $n (min. occurrences $min)"
    Run-Vos @("-corpus", "$v\$($n)_corpus.txt", "-scores", "$v\$($n)_scores.txt", "-thesaurus", "$v\thesaurus_terms.txt",
              "-min_n_occurrences", "$min", "-save_map", "$v\terms_$($n)_map.txt", "-save_network", "$v\terms_$($n)_network.txt",
              "-save_screenshot_png", "$img\terms_$($n)_network.png") @("$v\terms_$($n)_map.txt", "$img\terms_$($n)_network.png")
}

python mark_study.py
if ($LASTEXITCODE -ne 0) { throw "mark_study.py failed" }

# 2. Overlays: publication year, this study coverage, and density
foreach ($n in "crypto", "all") {
    "Overlays: $n"
    Run-Vos @("-map", "$v\terms_$($n)_year_map.txt", "-network", "$v\terms_$($n)_network.txt", "-overlay_visualization",
              "-save_screenshot_png", "$img\terms_$($n)_overlay_year.png") @("$img\terms_$($n)_overlay_year.png")
    Run-Vos @("-map", "$v\terms_$($n)_study_map.txt", "-network", "$v\terms_$($n)_network.txt", "-overlay_visualization",
              "-overlay_colors", "$v\overlay_colors_study.txt", "-min_score", "0", "-max_score", "1",
              "-save_screenshot_png", "$img\terms_$($n)_overlay_study.png") @("$img\terms_$($n)_overlay_study.png")
    Run-Vos @("-map", "$v\terms_$($n)_map.txt", "-network", "$v\terms_$($n)_network.txt", "-density_visualization",
              "-save_screenshot_png", "$img\terms_$($n)_density.png") @("$img\terms_$($n)_density.png")
}

# 3. Curated concept map with the this study study as an item
"Concept map"
Run-Vos @("-map", "$v\concept_map.txt", "-network", "$v\concept_network.txt", "-save_map", "$v\concept_layout_map.txt",
          "-save_screenshot_png", "$img\concepts_network.png") @("$v\concept_layout_map.txt", "$img\concepts_network.png")
Run-Vos @("-map", "$v\concept_study_map.txt", "-network", "$v\concept_network.txt", "-overlay_visualization",
          "-overlay_colors", "$v\overlay_colors_study.txt", "-min_score", "0", "-max_score", "2",
          "-save_screenshot_png", "$img\concepts_overlay_study.png") @("$img\concepts_overlay_study.png")
Run-Vos @("-map", "$v\concept_year_map.txt", "-network", "$v\concept_network.txt", "-overlay_visualization",
          "-save_screenshot_png", "$img\concepts_overlay_year.png") @("$img\concepts_overlay_year.png")
"Done. Images in results\images"
