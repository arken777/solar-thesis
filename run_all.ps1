#(windows) trenuje wszystkie modele dla danych horyzontów i porównuje je na zbiorze 2016
$models = @("sunset", "resnet18", "mobilenet_v3_small", "cnn_lstm")
$horizons = @(15)
foreach ($h in $horizons) {
  foreach ($m in $models) {
    Write-Host "=== $m, horyzont $h min ==="
    python train.py --model $m --horizon $h
    if ($LASTEXITCODE -ne 0) { Write-Host "Błąd przy $m h=$h"; exit 1 }
  }
}
python evaluate.py
