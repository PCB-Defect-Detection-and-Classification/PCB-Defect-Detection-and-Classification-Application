# 🚀 Quick Launch Instructions

## Run the PCB Defect Detection Web App

### Option 1: Using PowerShell Script (Easiest)
```powershell
.\launch.ps1
```

### Option 2: Direct Command
```powershell
streamlit run app.py
```

### Option 3: Step by Step
```powershell
# 1. Install dependencies (first time only)
pip install streamlit psutil watchdog

# 2. Run the app
streamlit run app.py
```

## First Time Setup

1. **Install Python packages:**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Verify installation:**
   ```powershell
   cd Milestone_3
   python test_backend.py
   ```

3. **Launch app:**
   ```powershell
   streamlit run app.py
   ```

## Using the Application

1. **Upload Images:**
   - Left side: Upload template (reference) PCB image
   - Right side: Upload test PCB image with potential defects

2. **Configure Settings:**
   - Use sidebar to adjust detection sensitivity
   - Select trained model if available

3. **Detect Defects:**
   - Click "🚀 Detect Defects" button
   - View results in multiple tabs

4. **Download Results:**
   - Navigate to Results tab
   - Click download button to save annotated image

## Troubleshooting

**App won't start?**
```powershell
pip install --upgrade streamlit
```

**Missing dependencies?**
```powershell
pip install -r requirements.txt
```

**Need help?**
- Check `Milestone_3/QUICKSTART.md` for detailed guide
- Check `Milestone_3/README.md` for full documentation

## Documentation

- **Quick Start:** `Milestone_3/QUICKSTART.md`
- **Full Documentation:** `Milestone_3/README.md`
- **Implementation Details:** `Milestone_3/IMPLEMENTATION.md`

---

**Ready to go!** Just run: `streamlit run app.py`
