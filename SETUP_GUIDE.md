# Setup Guide

This guide will walk you through setting up and running both the frontend and backend of the Car Sales Prediction project.

## Prerequisites

- **Node.js** (v16 or higher) and **npm** installed
- **Python** (v3.8 or higher) and **pip** installed
- Two terminal windows/tabs

---

###### Windows PowerShell Execution Policy Setup

If you encounter errors when trying to run npm scripts or other commands on Windows, you may need to enable script execution in PowerShell.

### Check Current Execution Policy

Open PowerShell and run:
```powershell
Get-ExecutionPolicy
```

This will show your current policy (likely `Restricted` if scripts aren't working).

### Enable Script Execution (Recommended Method)

**For Current User Only** (Recommended - No Admin Required):
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Type `Y` when prompted to confirm.

**For Current Session Only** (Temporary):
```powershell
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
```
This only works for the current PowerShell session.

**System-Wide** (Requires Administrator):
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope LocalMachine
```

### Execution Policy Options Explained

- **Restricted**: No scripts can run (default on some systems)
- **RemoteSigned**: Local scripts run; downloaded scripts must be signed (Recommended)
- **Unrestricted**: All scripts run (less secure)
- **Bypass**: No restrictions (temporary, for current session)

---

## Frontend Setup

1. **Open a terminal** and navigate to the frontend directory:
   ```bash
   cd frontend
   ```
   
   **Important**: Make sure you're in the `frontend` directory. The `package.json` file is located here, not in the root directory.

2. **Install dependencies**:
   ```bash
   npm i
   ```
   
   **Troubleshooting npm install issues:**
   - If `npm i` doesn't work from the root directory, make sure you're in the `frontend` folder
   - If you get permission errors, try running PowerShell as Administrator
   - If installation fails, try clearing npm cache: `npm cache clean --force`
   - Delete `node_modules` and `package-lock.json` (if exists) and reinstall

3. **Start the development server**:
   ```bash
   npm run dev
   ```

   The frontend will be available at `http://localhost:3000` (or the port shown in the terminal).

---

## Backend Setup

1. **Open a new terminal** (keep the frontend terminal running) and navigate to the backend directory:
   ```bash
   cd backend
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   
   **On Windows (PowerShell):**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   
   **On Windows (Command Prompt):**
   ```bash
   venv\Scripts\activate
   ```
   
   **On macOS/Linux:**
   ```bash
   source venv/bin/activate
   ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the Flask application**:
   ```bash
   python app.py
   ```

   The backend API will be available at `http://localhost:5000` (or the port shown in the terminal).

---

## Running the Application

- **Frontend**: Running in the first terminal (via `npm run dev`)
- **Backend**: Running in the second terminal (via `python app.py`)

Both servers need to be running simultaneously for the application to work properly.

---

## Troubleshooting

### npm Installation Issues

**Problem**: `npm i` doesn't work from root directory
- **Solution**: Navigate to the `frontend` directory first, then run `npm i`

**Problem**: PowerShell execution policy errors
- **Solution**: Follow the "Windows PowerShell Execution Policy Setup" section above

**Problem**: npm scripts won't run
- **Solution**: 
  1. Check execution policy: `Get-ExecutionPolicy`
  2. Set to RemoteSigned: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
  3. Make sure you're in the `frontend` directory

### Backend Virtual Environment Issues

**Problem**: Can't activate virtual environment on Windows PowerShell
- **Solution**: Enable execution policy (see above) or use Command Prompt instead

---

## Notes

- Keep both terminals open while developing
- The virtual environment should be activated whenever you work on the backend
- To deactivate the virtual environment later, simply type `deactivate` in the backend terminal
- Always run `npm` commands from the `frontend` directory, not the root directory

