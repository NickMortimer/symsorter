; SymSorter Review installer. scripts/build_windows.ps1 runs iscc when it is on PATH.
#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

[Setup]
AppId={{8F3A1C2E-6B47-4D19-9E05-2A7C4B8D1F60}
AppName=SymSorter Review
AppVersion={#AppVersion}
AppPublisher=CSIRO
DefaultDirName={autopf}\SymSorter Review
DefaultGroupName=SymSorter Review
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=SymSorter-Review-{#AppVersion}-win64-setup
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
UninstallDisplayIcon={app}\SymSorter Review.exe

[Files]
Source: "..\dist\SymSorter Review\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\SymSorter Review"; Filename: "{app}\SymSorter Review.exe"
Name: "{autodesktop}\SymSorter Review"; Filename: "{app}\SymSorter Review.exe"
