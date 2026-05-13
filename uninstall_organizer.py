import winreg

def uninstall_from_startup():
    """Remove the auto-image-organizer from Windows startup"""
    try:
        # Open the registry key
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            0,
            winreg.KEY_SET_VALUE
        )
        
        # Delete the startup entry
        winreg.DeleteValue(key, "AutoImageOrganizer")
        winreg.CloseKey(key)
        
        print("Auto-image-organizer successfully removed from Windows startup!")
        return True
    except FileNotFoundError:
        print("Auto-image-organizer was not found in startup entries")
        return True
    except Exception as e:
        print(f"Error removing from startup: {e}")
        return False

if __name__ == "__main__":
    print("Uninstalling Auto Image Organizer from startup...")
    
    if uninstall_from_startup():
        print("Uninstallation completed successfully!")
    else:
        print("Uninstallation failed")
    
    input("Press Enter to exit...")