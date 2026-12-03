Option Explicit
Dim shell, folder, pythonExe, scriptPath, command
Set shell = CreateObject("WScript.Shell")
folder = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)
pythonExe = "D:\Anaconda\envs\py310\pythonw.exe"
scriptPath = folder & "\inference_ui.py"
command = Chr(34) & pythonExe & Chr(34) & " " & Chr(34) & scriptPath & Chr(34)
shell.Run command, 0, False
