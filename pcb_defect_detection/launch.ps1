# PCB Defect Detection - Milestone 3 Launch Script
# This script verifies the installation and launches the web application

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   PCB DEFECT DETECTION SYSTEM - MILESTONE 3" -ForegroundColor Cyan
Write-Host "   Web Application Launcher" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# Change to project directory
$projectDir = "D:\PCB_DEFECT_DETECTION\pcb_defect_detection"
Set-Location $projectDir

Write-Host "[1/5] Verifying project directory..." -ForegroundColor Yellow
if (Test-Path "app.py") {
    Write-Host "  ✓ Found app.py" -ForegroundColor Green
} else {
    Write-Host "  ✗ app.py not found!" -ForegroundColor Red
    Write-Host "  Please ensure you are in the correct directory" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "[2/5] Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "  ✓ $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "  ✗ Python not found!" -ForegroundColor Red
    Write-Host "  Please install Python 3.7 or higher" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "[3/5] Checking required packages..." -ForegroundColor Yellow

$requiredPackages = @(
    "streamlit",
    "opencv-python",
    "numpy",
    "pillow",
    "psutil"
)

$missingPackages = @()

foreach ($package in $requiredPackages) {
    $installed = python -c "import $($package.Replace('-python', '').Replace('-', '_'))" 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  ✓ $package" -ForegroundColor Green
    } else {
        Write-Host "  ✗ $package - NOT INSTALLED" -ForegroundColor Red
        $missingPackages += $package
    }
}

if ($missingPackages.Count -gt 0) {
    Write-Host ""
    Write-Host "Missing packages detected. Would you like to install them? (Y/N)" -ForegroundColor Yellow
    $response = Read-Host
    
    if ($response -eq "Y" -or $response -eq "y") {
        Write-Host ""
        Write-Host "Installing missing packages..." -ForegroundColor Yellow
        pip install $missingPackages
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "  ✓ Packages installed successfully" -ForegroundColor Green
        } else {
            Write-Host "  ✗ Package installation failed" -ForegroundColor Red
            exit 1
        }
    } else {
        Write-Host "Cannot proceed without required packages" -ForegroundColor Red
        exit 1
    }
}

Write-Host ""
Write-Host "[4/5] Checking for trained models..." -ForegroundColor Yellow
$modelsDir = "output\models"
if (Test-Path $modelsDir) {
    $modelFiles = Get-ChildItem -Path $modelsDir -Filter "*.h5","*.keras" -ErrorAction SilentlyContinue
    if ($modelFiles) {
        Write-Host "  ✓ Found $($modelFiles.Count) trained model(s)" -ForegroundColor Green
        foreach ($model in $modelFiles) {
            Write-Host "    - $($model.Name)" -ForegroundColor Gray
        }
    } else {
        Write-Host "  ⚠ No trained models found" -ForegroundColor Yellow
        Write-Host "    App will run in detection-only mode" -ForegroundColor Yellow
    }
} else {
    Write-Host "  ⚠ Models directory not found" -ForegroundColor Yellow
    New-Item -ItemType Directory -Path $modelsDir -Force | Out-Null
}

Write-Host ""
Write-Host "[5/5] Verifying Milestone 3 modules..." -ForegroundColor Yellow
if (Test-Path "Milestone_3\backend_inference.py") {
    Write-Host "  ✓ Backend inference module found" -ForegroundColor Green
} else {
    Write-Host "  ✗ Backend module not found!" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   VERIFICATION COMPLETE" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "🚀 Launching PCB Defect Detection Web Application..." -ForegroundColor Cyan
Write-Host ""
Write-Host "The application will open in your default browser." -ForegroundColor Gray
Write-Host "If it doesn't open automatically, navigate to:" -ForegroundColor Gray
Write-Host "  http://localhost:8501" -ForegroundColor White
Write-Host ""
Write-Host "Press Ctrl+C to stop the server when done." -ForegroundColor Gray
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan

Start-Sleep -Seconds 2

# Launch Streamlit
streamlit run app.py
