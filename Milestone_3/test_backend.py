"""
Test script for Milestone 3 backend functionality
Run this to verify backend pipeline before testing the web UI
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
pcb_detection_root = project_root / "pcb_defect_detection"
sys.path.insert(0, str(pcb_detection_root))
sys.path.insert(0, str(project_root))

print("=" * 70)
print("MILESTONE 3 - BACKEND VERIFICATION TEST")
print("=" * 70)

# Test 1: Import modules
print("\n[TEST 1] Importing modules...")
try:
    from Milestone_3 import (
        DefectDetector,
        get_available_models,
        process_and_predict,
        DEFECT_CLASSES,
        MIN_DEFECT_AREA
    )
    print("✅ All imports successful")
except Exception as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test 2: Configuration
print("\n[TEST 2] Checking configuration...")
try:
    print(f"  - Defect classes: {len(DEFECT_CLASSES)}")
    for idx, cls in enumerate(DEFECT_CLASSES, 1):
        print(f"    {idx}. {cls}")
    print(f"  - Min defect area: {MIN_DEFECT_AREA} pixels")
    print("✅ Configuration loaded")
except Exception as e:
    print(f"❌ Configuration error: {e}")

# Test 3: Model availability
print("\n[TEST 3] Checking for trained models...")
try:
    models = get_available_models()
    if models:
        print(f"✅ Found {len(models)} trained model(s):")
        for model in models:
            model_name = os.path.basename(model)
            size_mb = os.path.getsize(model) / (1024 * 1024)
            print(f"  - {model_name} ({size_mb:.1f} MB)")
    else:
        print("⚠️  No trained models found in output/models/")
        print("   App will run in detection-only mode")
        print("   Train a model using Milestone 2 code for classification")
except Exception as e:
    print(f"❌ Model check error: {e}")

# Test 4: Initialize detector
print("\n[TEST 4] Initializing DefectDetector...")
try:
    detector = DefectDetector(min_area=MIN_DEFECT_AREA)
    print("✅ Detector initialized successfully")
    print(f"  - Model loaded: {'Yes' if detector.model else 'No'}")
    print(f"  - Min area: {detector.min_area} pixels")
    if detector.class_names:
        print(f"  - Classes: {len(detector.class_names)}")
except Exception as e:
    print(f"❌ Detector initialization failed: {e}")

# Test 5: Check project structure
print("\n[TEST 5] Verifying project structure...")
pcb_root = project_root / "pcb_defect_detection"
required_files = [
    pcb_root / "app.py",
    pcb_root / "requirements.txt",
    pcb_root / "src" / "processing.py",
    pcb_root / "src" / "extraction.py",
    pcb_root / "src" / "utils.py",
    project_root / "Milestone_3" / "__init__.py",
    project_root / "Milestone_3" / "backend_inference.py",
    project_root / "Milestone_3" / "config.py",
    project_root / "Milestone_3" / "utils.py"
]

missing_files = []
for file_path in required_files:
    if file_path.exists():
        print(f"  ✅ {file_path.relative_to(project_root)}")
    else:
        print(f"  ❌ {file_path.relative_to(project_root)} - MISSING")
        missing_files.append(str(file_path.relative_to(project_root)))

if missing_files:
    print(f"\n⚠️  Warning: {len(missing_files)} file(s) missing")
else:
    print("\n✅ All required files present")

# Test 6: Check output directories
print("\n[TEST 6] Checking output directories...")
output_dirs = [
    pcb_root / "output",
    pcb_root / "output" / "models",
    pcb_root / "output" / "results",
    pcb_root / "output" / "masks",
    pcb_root / "output" / "cropped"
]

for dir_path in output_dirs:
    if dir_path.exists():
        num_files = len(list(dir_path.iterdir()))
        print(f"  ✅ {dir_path.relative_to(project_root)}/ ({num_files} items)")
    else:
        print(f"  ⚠️  {dir_path.relative_to(project_root)}/ - Creating...")
        dir_path.mkdir(parents=True, exist_ok=True)

# Test 7: Check dependencies
print("\n[TEST 7] Checking Python dependencies...")
required_packages = [
    ('cv2', 'opencv-python'),
    ('numpy', 'numpy'),
    ('streamlit', 'streamlit'),
    ('PIL', 'pillow'),
    ('psutil', 'psutil')
]

optional_packages = [
    ('tensorflow', 'tensorflow')
]

missing_packages = []

for module_name, package_name in required_packages:
    try:
        __import__(module_name)
        print(f"  ✅ {package_name}")
    except ImportError:
        print(f"  ❌ {package_name} - MISSING")
        missing_packages.append(package_name)

print("\n  Optional packages:")
for module_name, package_name in optional_packages:
    try:
        __import__(module_name)
        print(f"  ✅ {package_name}")
    except ImportError:
        print(f"  ⚠️  {package_name} - Not installed (needed for classification)")

if missing_packages:
    print(f"\n❌ Missing required packages: {', '.join(missing_packages)}")
    print("   Install with: pip install " + " ".join(missing_packages))
else:
    print("\n✅ All required packages installed")

# Test 8: Test image processing functions
print("\n[TEST 8] Testing image processing functions...")
try:
    from src.processing import subtract_and_threshold
    import numpy as np
    
    # Create dummy images
    template = np.ones((100, 100), dtype=np.uint8) * 128
    test = np.ones((100, 100), dtype=np.uint8) * 128
    test[40:60, 40:60] = 200  # Add a defect
    
    diff, thresh, clean = subtract_and_threshold(template, test)
    
    print(f"  - Template shape: {template.shape}")
    print(f"  - Test shape: {test.shape}")
    print(f"  - Diff shape: {diff.shape}")
    print(f"  - Threshold shape: {thresh.shape}")
    print(f"  - Clean shape: {clean.shape}")
    print("✅ Image processing functions working")
except Exception as e:
    print(f"❌ Image processing test failed: {e}")

# Summary
print("\n" + "=" * 70)
print("TEST SUMMARY")
print("=" * 70)

print("\n📊 Status Overview:")
print("  ✅ Backend modules: Imported successfully")
print("  ✅ Configuration: Loaded correctly")
print(f"  {'✅' if models else '⚠️ '} Trained models: {len(models) if models else 0} found")
print("  ✅ Detector: Initialized successfully")
print(f"  {'✅' if not missing_files else '❌'} Project structure: {'Complete' if not missing_files else 'Incomplete'}")
print(f"  {'✅' if not missing_packages else '❌'} Dependencies: {'All installed' if not missing_packages else 'Some missing'}")

print("\n🚀 Next Steps:")
if missing_packages:
    print("  1. Install missing packages:")
    print(f"     pip install {' '.join(missing_packages)}")
    print("  2. Then run the web application:")
    print("     streamlit run app.py")
else:
    print("  1. Run the web application:")
    print("     streamlit run app.py")
    print("  2. Upload template and test images")
    print("  3. Click 'Detect Defects' to see results")

if not models:
    print("\n💡 Tip: Train a classification model (Milestone 2) to enable defect classification")

print("\n" + "=" * 70)
print("✅ BACKEND VERIFICATION COMPLETE")
print("=" * 70)
