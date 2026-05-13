import os
import sys
import subprocess
import winreg
import platform

def install_to_startup():
    """Install the auto-image-organizer to Windows startup"""
    try:
        # Get the path to the Python script
        script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "auto_image_organizer_no_console.py")
        
        # Get the path to pythonw.exe (runs Python without console window)
        # Try different possible Python paths
        pythonw_path = None
        possible_paths = [
            os.path.join(sys.exec_prefix, "pythonw.exe"),
            os.path.join(sys.exec_prefix, "Scripts", "pythonw.exe"),
            "pythonw.exe"  # If pythonw is in PATH
        ]
        
        for path in possible_paths:
            if os.path.exists(path) or path == "pythonw.exe":
                pythonw_path = path
                break
        
        if not pythonw_path:
            print("Error: Could not find pythonw.exe. Please ensure Python is installed and in PATH.")
            return False
        
        # Create the command to run the script
        command = f'"{pythonw_path}" "{script_path}"'
        
        # Add to Windows startup using registry
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0,
            winreg.KEY_SET_VALUE
        )
        
        winreg.SetValueEx(key, "AutoImageOrganizer", 0, winreg.REG_SZ, command)
        winreg.CloseKey(key)
        
        print("Auto-image-organizer successfully added to Windows startup!")
        print(f"Script will run automatically when you log in: {command}")
        
        return True
    except Exception as e:
        print(f"Error adding to startup: {e}")
        return False

def install_requirements():
    """Install required packages"""
    try:
        # Use the same Python executable that is running this script
        result = subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                                capture_output=True, text=True)
        if result.returncode == 0:
            print("Required packages installed successfully!")
            return True
        else:
            print(f"Error installing packages: {result.stderr}")
            return False
    except Exception as e:
        print(f"Error installing packages: {e}")
        return False

def check_python_version():
    """Check if Python version meets requirements"""
    major, minor, patch = platform.python_version_tuple()
    if int(major) < 3 or (int(major) == 3 and int(minor) < 7):
        print(f"Error: Python 3.7 or higher is required. Current version: {platform.python_version()}")
        return False
    return True

if __name__ == "__main__":
    print("Setting up Auto Image Organizer...")
    
    # Check Python version
    if not check_python_version():
        print("Python version check failed. Please install Python 3.7 or higher.")
    else:
        # Install required packages
        if install_requirements():
            print("Package installation completed")
        else:
            print("Package installation failed. Make sure you have internet connection and proper permissions.")
    
        # Add to startup
        if install_to_startup():
            print("Startup installation completed")
        else:
            print("Startup installation failed")
    
    print("\nSetup completed! The image organizer will now run automatically at startup.")
    print("Check the image_organizer.log file in your Downloads folder for logs.")
    print("\nNote: If Python is not installed, please install Python 3.7+ from python.org first.")
    input("Press Enter to exit...")